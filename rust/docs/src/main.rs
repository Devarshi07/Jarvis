//! Document service for the private LLM (127.0.0.1:8003). Rust port of services/docs/app.py.
//!
//!   POST /render                 (internal; DOCS_API_KEY) build documents for the Open WebUI "Documents" tool:
//!                                Markdown -> PDF / DOCX, LaTeX -> PDF (+ DOCX). Returns the files base64-encoded.
//!   GET  /docview/preview/<id>   (public via Funnel) the user's Open WebUI file as a PDF for the side panel.
//!                                Office/ODF/RTF files are converted with LibreOffice (cached); PDFs pass through.
//!                                The user's own session cookie is forwarded to Open WebUI, which checks access.
//!   GET  /docview/panel.js       the right-hand file panel, loaded into Open WebUI by /static/loader.js
//!   GET  /health
//!
//! All conversions run in a bubblewrap sandbox (see sandbox.rs). Routing, error bodies and file responses follow
//! FastAPI/Starlette exactly (405 + Allow, 307 slash redirects, Range requests, ETag/Last-Modified).

mod difflib;
mod latex;
mod md5;
mod pyx;
mod sandbox;
mod tables;

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::Response;
use base64::Engine as _;
use futures::StreamExt;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::Digest;
use subtle::ConstantTimeEq;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::sync::Semaphore;

const CACHE_MAX_BYTES: u64 = 500_000_000;
const MAX_SOURCE: usize = 400_000; // characters of Markdown/LaTeX per request
const MAX_FILE: usize = 30_000_000; // bytes of an uploaded file to preview
const OFFICE: [&str; 10] = [".docx", ".doc", ".odt", ".rtf", ".pptx", ".ppt", ".odp", ".xlsx", ".xls", ".ods"];
const LATEX_BUDGET: f64 = 150.0; // seconds for all engine attempts of one compile_latex call
const DOCX_MIME: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
const PREVIEW_HEADERS: [(&str, &str); 4] = [
    ("cache-control", "private, no-store"),
    ("x-content-type-options", "nosniff"),
    ("content-security-policy", "frame-ancestors 'self' http://localhost:8080 http://127.0.0.1:8080"),
    ("cross-origin-resource-policy", "same-origin"),
];

static FILE_ID: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[0-9a-fA-F-]{8,64}$").unwrap());

pub struct App {
    api_key: String,
    webui_base: String,
    webui: reqwest::Client,
    cache: PathBuf,
    log: PathBuf,
    static_dir: PathBuf,
    tex_slots: Semaphore, // TeX / Pandoc runs at once
    lo_slot: Semaphore,   // LibreOffice shares one profile directory
    installed: OnceLock<HashSet<String>>,
}

impl App {
    fn new(api_key: String, log: PathBuf) -> anyhow::Result<App> {
        let root = llm_common::root();
        let webui = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(App {
            api_key,
            webui_base: llm_common::env_or("OPENWEBUI_URL", "http://127.0.0.1:8080"),
            webui,
            cache: sandbox::ENVS.join("preview-cache"),
            log,
            static_dir: root.join("services").join("docs").join("static"),
            tex_slots: Semaphore::new(2),
            lo_slot: Semaphore::new(1),
            installed: OnceLock::new(),
        })
    }

    fn log(&self, mut event: Map<String, Value>) {
        use std::io::Write;
        event.insert("ts".into(), Value::String(llm_common::local_ts()));
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(&self.log) {
            let _ = f.write_all(format!("{}\n", pyx::json_dumps(&Value::Object(event))).as_bytes());
        }
    }

    /// Names of the installed .sty/.cls files (from TeX Live's ls-R), for "did you mean" hints.
    fn installed_tex_files(&self) -> &HashSet<String> {
        self.installed.get_or_init(|| {
            let mut names = HashSet::new();
            if let Some(year) = sandbox::texlive_year() {
                if let Ok(b) = std::fs::read(sandbox::TEXLIVE.join(&year).join("texmf-dist").join("ls-R")) {
                    let text = String::from_utf8_lossy(&b);
                    let re = pyx::rx(r"^([\w.+-]+\.(?:sty|cls))$", "m");
                    names = re.captures_iter(&text).map(|c| c[1].to_string()).collect();
                }
            }
            names
        })
    }
}

// ------------------------------------------------------------------ responses
fn resp(status: StatusCode, ctype: Option<&str>, body: Vec<u8>) -> Response {
    let len = body.len();
    let mut r = Response::new(Body::from(body));
    *r.status_mut() = status;
    let h = r.headers_mut();
    h.insert("content-length", HeaderValue::from(len));
    if let Some(ct) = ctype {
        h.insert("content-type", HeaderValue::from_str(ct).unwrap());
    }
    r
}

fn json_resp(status: StatusCode, v: &Value) -> Response {
    resp(status, Some("application/json"), serde_json::to_vec(v).unwrap())
}

/// FastAPI's HTTPException body.
fn detail(status: u16, msg: &str) -> Response {
    json_resp(StatusCode::from_u16(status).unwrap(), &json!({ "detail": msg }))
}

/// Starlette's ServerErrorMiddleware response for an unhandled exception.
fn internal() -> Response {
    resp(StatusCode::INTERNAL_SERVER_ERROR, Some("text/plain; charset=utf-8"), b"Internal Server Error".to_vec())
}

fn ise<E: std::fmt::Debug>(e: E) -> Response {
    tracing::error!("internal error: {e:?}");
    internal()
}

type R = Result<Response, Response>;

fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

fn first_header(h: &HeaderMap, name: &str) -> Option<String> {
    h.get(name).map(|v| latin1(v.as_bytes()))
}

// ------------------------------------------------------------------ helpers
static NAME_EXT: Lazy<Regex> = Lazy::new(|| pyx::rx(r"\.(pdf|docx|tex|md|markdown)$", "i"));
static NAME_BAD: Lazy<Regex> = Lazy::new(|| pyx::rx(r"[^\w\-. ]+", ""));

pub fn safe_name(name: &str, default: &str) -> String {
    let stem = NAME_EXT.replace_all(pyx::strip(name), "");
    let stem = NAME_BAD.replace_all(&stem, "");
    let stem = stem.trim_matches(|c| c == ' ' || c == '.');
    let stem = pyx::head_chars(stem, 80);
    if stem.is_empty() {
        default.to_string()
    } else {
        stem.to_string()
    }
}

/// The useful part of a TeX log: error lines with a little context, for the model to fix its source.
pub fn tex_errors(log_text: &str, limit: usize) -> String {
    let lines = pyx::splitlines(log_text);
    let mut keep: Vec<&str> = Vec::new();
    for (i, ln) in lines.iter().enumerate() {
        if ln.starts_with('!') || ln.to_lowercase().contains("error:") || ln.contains("Undefined control sequence") || ln.starts_with("l.") {
            let lo = i.saturating_sub(1);
            let hi = (i + 3).min(lines.len());
            keep.extend(&lines[lo..hi]);
        }
    }
    let mut seen = HashSet::new();
    let uniq: Vec<&str> = keep.into_iter().filter(|l| seen.insert(*l)).collect();
    let mut text = uniq.join("\n");
    if text.is_empty() {
        text = lines[lines.len().saturating_sub(40)..].join("\n");
    }
    pyx::tail_chars(&text, limit).to_string()
}

fn b64(path: &Path) -> std::io::Result<String> {
    Ok(base64::engine::general_purpose::STANDARD.encode(std::fs::read(path)?))
}

fn read_lossy(path: &Path) -> std::io::Result<String> {
    if path.exists() {
        Ok(String::from_utf8_lossy(&std::fs::read(path)?).into_owned())
    } else {
        Ok(String::new())
    }
}

fn output(name: String, mime: &str, b64: String, b64_before_mime: bool) -> Value {
    let mut m = Map::new();
    m.insert("name".into(), Value::String(name));
    if b64_before_mime {
        m.insert("b64".into(), Value::String(b64));
        m.insert("mime".into(), Value::String(mime.into()));
    } else {
        m.insert("mime".into(), Value::String(mime.into()));
        m.insert("b64".into(), Value::String(b64));
    }
    Value::Object(m)
}

/// Compile work/main.tex with TeX Live. Returns (ok, engine, messages): on failure the messages hold the explained
/// error for the model, on success any warnings worth passing on (e.g. characters the font lacks).
async fn build_latex(app: &App, work: &Path, source: &str) -> std::io::Result<(bool, String, Vec<String>)> {
    let mut engine = latex::pick_engine(source);
    let mut tried: Vec<String> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs_f64(LATEX_BUDGET);
    let left = |d: Instant| {
        let now = Instant::now();
        if d >= now {
            (d - now).as_secs_f64()
        } else {
            -(now - d).as_secs_f64()
        }
    };
    loop {
        tried.push(engine.clone());
        for f in std::fs::read_dir(work)? {
            // a retry must not see the other engine's aux files
            let f = f?;
            if f.file_name() != "main.tex" {
                let p = f.path();
                if p.is_dir() {
                    if std::fs::symlink_metadata(&p)?.file_type().is_symlink() {
                        return Err(std::io::Error::other("Cannot call rmtree on a symbolic link"));
                    }
                    std::fs::remove_dir_all(&p)?;
                } else {
                    std::fs::remove_file(&p)?;
                }
            }
        }
        let timeout = left(deadline).min(90.0).max(10.0);
        let r = sandbox::latexmk(work, "main.tex", &engine, timeout).await?;
        let logtxt = read_lossy(&work.join("main.log"))?;
        if r.code == 0 && work.join("main.pdf").exists() {
            let mut warn = Vec::new();
            let missing = latex::missing_chars(&logtxt);
            if !missing.is_empty() {
                warn.push(format!(
                    "The font has no glyph for {}; those characters are missing from the PDF. Use LaTeX commands for symbols (e.g. \\checkmark from amssymb, \\faStar from fontawesome5) or a font that has them.",
                    missing.join(" ")
                ));
            }
            return Ok((true, engine, warn));
        }
        if r.timed_out {
            return Ok((
                false,
                engine.clone(),
                vec![format!(
                    "LaTeX did not compile with {}: it timed out (an endless loop or a very large document).",
                    latex::engine_name(&engine).unwrap_or(&engine)
                )],
            ));
        }
        let nxt = latex::fallback_engine(&engine, &format!("{logtxt}\n{}", r.out));
        if let Some(n) = nxt {
            if !tried.contains(&n) && left(deadline) > 15.0 {
                engine = n;
                continue;
            }
        }
        let logsrc = if logtxt.is_empty() { &r.out } else { &logtxt };
        let msg = latex::explain(logsrc, source, &engine, Some(app.installed_tex_files()), Some(&tried), 2200);
        return Ok((false, engine, vec![msg]));
    }
}

// ------------------------------------------------------------------ /render (internal)
/// The request after auth and JSON parsing (a JSON object) -> the response. Errors are already responses.
async fn render_body(app: &App, body: &Map<String, Value>) -> R {
    let kind = body.get("kind");
    let src_v = body.get("source").filter(|v| pyx::truthy(v)).cloned().unwrap_or(Value::String(String::new()));
    let fmt_v = body.get("formats").filter(|v| pyx::truthy(v)).cloned().unwrap_or(json!(["pdf"]));
    let candidates: Vec<Value> = match &fmt_v {
        Value::Array(a) => a.clone(),
        Value::String(s) => s.chars().map(|c| Value::String(c.to_string())).collect(),
        Value::Object(m) => m.keys().map(|k| Value::String(k.clone())).collect(),
        _ => return Err(ise("formats is not iterable")),
    };
    let formats: Vec<String> = candidates
        .into_iter()
        .filter_map(|v| match v {
            Value::String(s) if ["pdf", "docx", "tex", "md"].contains(&s.as_str()) => Some(s),
            _ => None,
        })
        .collect();
    let name = match body.get("filename") {
        None => safe_name("", "document"),
        Some(v) if !pyx::truthy(v) => safe_name("", "document"),
        Some(Value::String(s)) => safe_name(s, "document"),
        Some(_) => return Err(ise("filename has no strip()")),
    };
    let kind = match kind {
        Some(Value::String(k)) if k == "markdown" || k == "latex" => k.clone(),
        _ => return Err(detail(400, "need kind=markdown|latex, source and formats")),
    };
    let Value::String(source) = src_v else { return Err(ise("source has no strip()")) };
    if pyx::strip(&source).is_empty() || formats.is_empty() {
        return Err(detail(400, "need kind=markdown|latex, source and formats"));
    }
    let nchars = pyx::char_len(&source);
    if nchars > MAX_SOURCE {
        return Ok(json_resp(
            StatusCode::OK,
            &json!({"ok": false, "error": format!("source is too long ({nchars} chars, max {MAX_SOURCE})")}),
        ));
    }

    let work = sandbox::work_dir().map_err(ise)?;
    let t0 = Instant::now();
    let r = render_in(app, &work, &kind, &source, &formats, &name, body.get("title")).await;
    sandbox::cleanup(&work);
    let (outputs, errors, warnings, engine) = r.map_err(ise)?;
    let mut ev = Map::new();
    ev.insert("event".into(), json!("render"));
    ev.insert("kind".into(), json!(kind));
    ev.insert("formats".into(), json!(formats));
    ev.insert("ok".into(), json!(errors.is_empty()));
    ev.insert("outputs".into(), json!(outputs.len()));
    ev.insert("chars".into(), json!(nchars));
    ev.insert("engine".into(), engine.clone().map(Value::String).unwrap_or(Value::Null));
    ev.insert("ms".into(), json!(t0.elapsed().as_millis() as u64));
    app.log(ev);
    let mut out = Map::new();
    out.insert("ok".into(), json!(errors.is_empty()));
    out.insert("outputs".into(), Value::Array(outputs));
    out.insert("error".into(), if errors.is_empty() { Value::Null } else { Value::String(errors.join("\n\n")) });
    out.insert(
        "engine".into(),
        match &engine {
            None => Value::Null,
            Some(e) => Value::String(latex::engine_name(e).unwrap_or(e).to_string()),
        },
    );
    out.insert("warning".into(), if warnings.is_empty() { Value::Null } else { Value::String(warnings.join("\n")) });
    Ok(json_resp(StatusCode::OK, &Value::Object(out)))
}

type Built = (Vec<Value>, Vec<String>, Vec<String>, Option<String>);

async fn render_in(
    app: &App,
    work: &Path,
    kind: &str,
    source: &str,
    formats: &[String],
    name: &str,
    title: Option<&Value>,
) -> std::io::Result<Built> {
    let has = |f: &str| formats.iter().any(|x| x == f);
    let mut outputs: Vec<Value> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut engine: Option<String> = None;
    let _slot = app.tex_slots.acquire().await.map_err(std::io::Error::other)?;
    if kind == "latex" {
        std::fs::write(work.join("main.tex"), source)?;
        if has("pdf") && sandbox::texlive_year().is_some() {
            let (ok, eng, msgs) = build_latex(app, work, source).await?;
            engine = Some(eng);
            if ok {
                outputs.push(output(format!("{name}.pdf"), "application/pdf", b64(&work.join("main.pdf"))?, false));
                warnings.extend(msgs);
            } else {
                errors.extend(msgs);
            }
        } else if has("pdf") {
            engine = Some("tectonic".into());
            let r = sandbox::tectonic(work, "main.tex").await?;
            if work.join("main.pdf").exists() && r.code == 0 {
                outputs.push(output(format!("{name}.pdf"), "application/pdf", b64(&work.join("main.pdf"))?, false));
            } else {
                let logtxt = read_lossy(&work.join("main.log"))?;
                errors.push(format!(
                    "LaTeX did not compile{}:\n{}",
                    if r.timed_out { " (timed out after 90 s)" } else { "" },
                    tex_errors(&format!("{logtxt}\n{}", r.out), 3500)
                ));
            }
        }
        if has("docx") {
            let args: Vec<String> = ["main.tex", "-f", "latex", "-o", "main.docx"].iter().map(|s| s.to_string()).collect();
            let r = sandbox::pandoc(work, &args, false).await?;
            if work.join("main.docx").exists() {
                outputs.push(output(format!("{name}.docx"), DOCX_MIME, b64(&work.join("main.docx"))?, true));
            } else {
                errors.push(format!("Word conversion failed: {}", pyx::tail_chars(&r.out, 1500)));
            }
        }
        if has("tex") {
            outputs.push(output(format!("{name}.tex"), "text/x-tex", b64(&work.join("main.tex"))?, false));
        }
    } else {
        std::fs::write(work.join("main.md"), source)?;
        let mut md_in: Vec<String> =
            ["main.md", "-f", "markdown+tex_math_dollars+pipe_tables+raw_tex", "--standalone"].iter().map(|s| s.to_string()).collect();
        if let Some(t) = title.filter(|t| pyx::truthy(t)) {
            md_in.push("-M".into());
            md_in.push(format!("title={}", pyx::py_str(t)));
        }
        let with = |extra: &[&str]| -> Vec<String> {
            let mut v = md_in.clone();
            v.extend(extra.iter().map(|s| s.to_string()));
            v
        };
        if has("pdf") {
            let eng = format!("--pdf-engine={}", sandbox::pdf_engine());
            let args = with(&[
                "-o", "main.pdf", &eng, "-V", "geometry:margin=1in", "-V", "colorlinks=true", "-V", "mainfont=DejaVu Serif",
                "-V", "sansfont=DejaVu Sans", "-V", "monofont=DejaVu Sans Mono", "-V", "fontsize=11pt",
            ]);
            let r = sandbox::pandoc(work, &args, true).await?;
            if work.join("main.pdf").exists() {
                outputs.push(output(format!("{name}.pdf"), "application/pdf", b64(&work.join("main.pdf"))?, false));
            } else {
                errors.push(format!(
                    "PDF build failed{}:\n{}",
                    if r.timed_out { " (timed out)" } else { "" },
                    tex_errors(&r.out, 3500)
                ));
            }
        }
        if has("docx") {
            let r = sandbox::pandoc(work, &with(&["-o", "main.docx"]), false).await?;
            if work.join("main.docx").exists() {
                outputs.push(output(format!("{name}.docx"), DOCX_MIME, b64(&work.join("main.docx"))?, true));
            } else {
                errors.push(format!("Word build failed: {}", pyx::tail_chars(&r.out, 1500)));
            }
        }
        if has("tex") {
            sandbox::pandoc(work, &with(&["-t", "latex", "-o", "main.tex"]), false).await?;
            if work.join("main.tex").exists() {
                outputs.push(output(format!("{name}.tex"), "text/x-tex", b64(&work.join("main.tex"))?, false));
            }
        }
        if has("md") {
            outputs.push(output(format!("{name}.md"), "text/markdown", b64(&work.join("main.md"))?, false));
        }
    }
    Ok((outputs, errors, warnings, engine))
}

async fn render(app: Arc<App>, headers: HeaderMap, body: Body) -> R {
    let auth = headers.get("authorization").map(|v| v.as_bytes().to_vec()).unwrap_or_default();
    if !auth.is_ascii() || !app.api_key.is_ascii() {
        return Err(ise("hmac.compare_digest: non-ASCII str"));
    }
    let want = format!("Bearer {}", app.api_key);
    if !bool::from(auth.as_slice().ct_eq(want.as_bytes())) {
        return Err(detail(401, "bad key"));
    }
    let bytes = axum::body::to_bytes(body, usize::MAX).await.map_err(ise)?;
    let text = pyx::decode_json_bytes(&bytes).ok_or_else(|| ise("body is not text"))?;
    let v: Value = serde_json::from_str(&text).map_err(ise)?;
    let Value::Object(m) = v else { return Err(ise("body is not a JSON object")) };
    render_body(&app, &m).await
}

// ------------------------------------------------------------------ /docview (public)
/// Starlette's cookie_parser + http.cookies._unquote, then the "token" cookie.
fn cookie_token(headers: &HeaderMap) -> String {
    let mut token: Option<String> = None;
    for raw in headers.get_all("cookie").iter().map(|v| latin1(v.as_bytes())) {
      for chunk in raw.split(';') {
        let (k, v) = match chunk.split_once('=') {
            Some((k, v)) => (k, v),
            None => ("", chunk),
        };
        let (k, v) = (pyx::strip(k), pyx::strip(v));
        if !k.is_empty() || !v.is_empty() {
            if k == "token" {
                token = Some(cookie_unquote(v));
            }
        }
      }
    }
    token.unwrap_or_default()
}

fn cookie_unquote(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    if cs.len() < 2 || cs[0] != '"' || cs[cs.len() - 1] != '"' {
        return s.to_string();
    }
    let inner = &cs[1..cs.len() - 1];
    let mut out = String::new();
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == '\\' && i + 1 < inner.len() {
            let oct = i + 3 < inner.len()
                && ('0'..='3').contains(&inner[i + 1])
                && ('0'..='7').contains(&inner[i + 2])
                && ('0'..='7').contains(&inner[i + 3]);
            if oct {
                let v = inner[i + 1..i + 4].iter().fold(0u32, |a, c| a * 8 + c.to_digit(8).unwrap());
                out.push(char::from_u32(v).unwrap());
                i += 4;
                continue;
            }
            if inner[i + 1] != '\n' {
                out.push(inner[i + 1]);
                i += 2;
                continue;
            }
        }
        out.push(inner[i]);
        i += 1;
    }
    out
}

fn session_token(headers: &HeaderMap) -> Result<String, Response> {
    let token = cookie_token(headers);
    if token.is_empty() || token.starts_with("sk-") || token.starts_with("llm_") {
        return Err(detail(401, "sign in to Open WebUI first"));
    }
    Ok(token)
}

fn trim_cache(cache: &Path) -> std::io::Result<()> {
    let mut files: Vec<(PathBuf, f64)> = Vec::new();
    for e in std::fs::read_dir(cache)? {
        let p = e?.path();
        if p.file_name().is_some_and(|n| n.as_encoded_bytes().ends_with(b".pdf")) {
            let m = std::fs::metadata(&p)?;
            files.push((p, mtime_f64(&m)));
        }
    }
    files.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let mut total: u64 = 0;
    for (p, _) in &files {
        total += std::fs::metadata(p)?.len();
    }
    let mut it = files.into_iter();
    while total > CACHE_MAX_BYTES {
        let Some((p, _)) = it.next() else { break };
        total -= std::fs::metadata(&p)?.len();
        match std::fs::remove_file(&p) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// os.stat().st_mtime as Python computes it (sec + nsec * 1e-9).
fn mtime_f64(m: &std::fs::Metadata) -> f64 {
    use std::os::unix::fs::MetadataExt;
    m.mtime() as f64 + m.mtime_nsec() as f64 * 1e-9
}

/// PurePosixPath(name).suffix
fn path_suffix(name: &str) -> String {
    let last = name.split('/').filter(|p| !p.is_empty() && *p != ".").last().unwrap_or("");
    match last.rfind('.') {
        Some(i) if i > 0 && i < last.len() - 1 => last[i..].to_string(),
        _ => String::new(),
    }
}

async fn fetch(app: &App, path: &str, auth: &HeaderValue) -> Result<reqwest::Response, Response> {
    let url = format!("{}{}", app.webui_base.trim_end_matches('/'), path);
    app.webui.get(url).header("authorization", auth.clone()).send().await.map_err(ise)
}

async fn preview(app: Arc<App>, file_id: String, headers: HeaderMap) -> R {
    let core = file_id.strip_suffix('\n').unwrap_or(&file_id); // Python's "$" also matches before a final \n
    if !FILE_ID.is_match(core) {
        return Err(detail(400, "bad file id"));
    }
    let token = session_token(&headers)?;
    if file_id.contains('\n') {
        return Err(ise("httpx.InvalidURL: non-printable character in URL"));
    }
    if !token.is_ascii() {
        return Err(ise("UnicodeEncodeError: token header"));
    }
    let auth = HeaderValue::from_str(&format!("Bearer {token}")).map_err(ise)?;
    let meta = fetch(&app, &format!("/api/v1/files/{file_id}"), &auth).await?;
    let st = meta.status().as_u16();
    let meta_body = meta.bytes().await.map_err(ise)?;
    if st != 200 {
        return Err(detail(if [401, 403, 404].contains(&st) { 404 } else { 502 }, "file not found"));
    }
    let info: Value = pyx::decode_json_bytes(&meta_body)
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| ise("bad metadata JSON"))?;
    let Value::Object(info) = info else { return Err(ise("metadata is not an object")) };
    let filename: String = match info.get("filename") {
        Some(v) if pyx::truthy(v) => match v {
            Value::String(s) => s.clone(),
            _ => return Err(ise("filename is not a str")),
        },
        _ => match info.get("meta") {
            None => "file".to_string(),
            Some(Value::Object(m)) => match m.get("name") {
                Some(v) if pyx::truthy(v) => match v {
                    Value::String(s) => s.clone(),
                    _ => return Err(ise("meta.name is not a str")),
                },
                _ => "file".to_string(),
            },
            Some(_) => return Err(ise("meta has no get()")),
        },
    };
    let ext = path_suffix(&filename).to_lowercase();
    if ext != ".pdf" && !OFFICE.contains(&ext.as_str()) {
        return Err(detail(415, "no PDF preview for this file type"));
    }

    let r = fetch(&app, &format!("/api/v1/files/{file_id}/content"), &auth).await?;
    let ok = r.status().as_u16() == 200;
    let mut data: Vec<u8> = Vec::new();
    let mut stream = r.bytes_stream();
    let mut too_big = false;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(ise)?;
        if ok && data.len() + chunk.len() > MAX_FILE {
            too_big = true;
            break;
        }
        if ok {
            data.extend_from_slice(&chunk);
        }
    }
    if !ok {
        return Err(detail(404, "file not found"));
    }
    if too_big {
        return Err(detail(413, "file too large to preview"));
    }
    if ext == ".pdf" {
        let mut resp = resp(StatusCode::OK, Some("application/pdf"), data);
        for (k, v) in PREVIEW_HEADERS {
            resp.headers_mut().insert(k, HeaderValue::from_static(v));
        }
        return Ok(resp);
    }

    let digest = hex::encode(sha2::Sha256::digest(&data));
    let cached = app.cache.join(format!("{digest}.pdf"));
    if !cached.exists() {
        let work = sandbox::work_dir().map_err(ise)?;
        let r = convert(&app, &work, &ext, &data, &cached).await;
        sandbox::cleanup(&work);
        r?;
    } else {
        let c = std::ffi::CString::new(cached.as_os_str().as_encoded_bytes()).map_err(ise)?;
        // SAFETY: valid NUL-terminated path; NULL times = now (os.utime(path)).
        if unsafe { libc::utimensat(libc::AT_FDCWD, c.as_ptr(), std::ptr::null(), 0) } != 0 {
            return Err(ise(std::io::Error::last_os_error()));
        }
    }
    file_response(&cached, "application/pdf", &PREVIEW_HEADERS, &headers).await
}

async fn convert(app: &App, work: &Path, ext: &str, data: &[u8], cached: &Path) -> Result<(), Response> {
    std::fs::create_dir(work.join("out")).map_err(ise)?;
    let src = format!("input{ext}");
    std::fs::write(work.join(&src), data).map_err(ise)?;
    let res = {
        let _slot = app.lo_slot.acquire().await.map_err(ise)?;
        sandbox::soffice_to_pdf(work, &src).await.map_err(ise)?
    };
    let out = work.join("out").join("input.pdf");
    let mut ev = Map::new();
    ev.insert("event".into(), json!("preview"));
    ev.insert("ext".into(), json!(ext));
    ev.insert("ok".into(), json!(out.exists()));
    ev.insert("bytes".into(), json!(data.len()));
    ev.insert("timed_out".into(), json!(res.timed_out));
    app.log(ev);
    if !out.exists() {
        return Err(detail(422, "could not convert this file"));
    }
    // work dir is on /tmp (another filesystem): copy, then atomic rename
    let tmp = cached.with_extension("part");
    {
        let mut from = std::fs::File::open(&out).map_err(ise)?;
        let mut to = std::fs::File::create(&tmp).map_err(ise)?;
        std::io::copy(&mut from, &mut to).map_err(ise)?;
    }
    std::fs::rename(&tmp, cached).map_err(ise)?;
    trim_cache(&app.cache).map_err(ise)?;
    Ok(())
}

// ------------------------------------------------------------------ Starlette FileResponse
enum RangeErr {
    Malformed(&'static str),
    Unsatisfiable,
}

fn parse_range_header(http_range: &str, size: i128) -> Result<Vec<(i128, i128)>, RangeErr> {
    let Some((units, range_)) = http_range.split_once('=') else {
        return Err(RangeErr::Malformed("Malformed range header."));
    };
    if pyx::strip(units).to_lowercase() != "bytes" {
        return Err(RangeErr::Malformed("Only support bytes range"));
    }
    if range_.matches(',').count() + 1 > 100 {
        return Ok(vec![]);
    }
    let mut ranges: Vec<(i128, i128)> = Vec::new();
    for part in range_.split(',') {
        let part = pyx::strip(part);
        if part.is_empty() || part == "-" || !part.contains('-') {
            continue;
        }
        let (s, e) = part.split_once('-').unwrap();
        let (s, e) = (pyx::strip(s), pyx::strip(e));
        let start = if !s.is_empty() {
            match pyx::py_int(s) {
                Some(v) => v,
                None => continue,
            }
        } else {
            match pyx::py_int(e) {
                Some(v) => (size - v).max(0),
                None => continue,
            }
        };
        let end = if !s.is_empty() && !e.is_empty() {
            match pyx::py_int(e) {
                Some(v) if v < size => v + 1,
                Some(_) => size,
                None => continue,
            }
        } else {
            size
        };
        ranges.push((start, end));
    }
    if ranges.is_empty() {
        return Err(RangeErr::Malformed("Range header: range must be requested"));
    }
    if ranges.iter().any(|(s, _)| !(0 <= *s && *s < size)) {
        return Err(RangeErr::Unsatisfiable);
    }
    if ranges.iter().any(|(s, e)| s >= e) {
        return Err(RangeErr::Malformed("Range header: start must be less than end"));
    }
    if ranges.len() == 1 {
        return Ok(ranges);
    }
    ranges.sort();
    let mut result = vec![ranges[0]];
    for &(s, e) in &ranges[1..] {
        let last = result.last_mut().unwrap();
        if s <= last.1 {
            last.1 = last.1.max(e);
        } else {
            result.push((s, e));
        }
    }
    Ok(result)
}

fn file_body(path: PathBuf, start: u64, len: u64) -> Body {
    let stream = futures::stream::unfold((None::<tokio::fs::File>, path, start, len), |(f, path, pos, left)| async move {
        if left == 0 {
            return None;
        }
        let mut f = match f {
            Some(f) => f,
            None => {
                let mut f = match tokio::fs::File::open(&path).await {
                    Ok(f) => f,
                    Err(e) => return Some((Err(e), (None, path, pos, 0))),
                };
                if let Err(e) = f.seek(std::io::SeekFrom::Start(pos)).await {
                    return Some((Err(e), (None, path, pos, 0)));
                }
                f
            }
        };
        let mut buf = vec![0u8; (64 * 1024).min(left as usize)];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok(Bytes::from(buf)), (Some(f), path, pos + n as u64, left - n as u64)))
            }
            Err(e) => Some((Err(e), (None, path, pos, 0))),
        }
    });
    Body::from_stream(stream)
}

async fn file_response(path: &Path, media_type: &str, extra: &[(&str, &str)], req: &HeaderMap) -> R {
    let st = match std::fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        Ok(_) => return Err(ise("File at path is not a file.")),
        Err(e) => return Err(ise(e)),
    };
    let size = st.len();
    let mtime = mtime_f64(&st);
    let last_modified = chrono::DateTime::from_timestamp(mtime.floor() as i64, 0)
        .map(|d| d.format("%a, %d %b %Y %H:%M:%S GMT").to_string())
        .unwrap_or_default();
    let etag = format!("\"{}\"", md5::hex(format!("{}-{}", pyx::float_repr(mtime), size).as_bytes()));
    let ctype = if media_type.starts_with("text/") && !media_type.to_lowercase().contains("charset=") {
        format!("{media_type}; charset=utf-8")
    } else {
        media_type.to_string()
    };
    let mut base = HeaderMap::new();
    for (k, v) in extra {
        base.insert(axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
    }
    base.insert("content-type", HeaderValue::from_str(&ctype).unwrap());
    base.insert("accept-ranges", HeaderValue::from_static("bytes"));
    base.insert("content-length", HeaderValue::from(size));
    base.insert("last-modified", HeaderValue::from_str(&last_modified).unwrap());
    base.insert("etag", HeaderValue::from_str(&etag).unwrap());

    let full = |base: HeaderMap| {
        let mut r = Response::new(file_body(path.to_path_buf(), 0, size));
        *r.headers_mut() = base;
        Ok(r)
    };
    let http_range = first_header(req, "range");
    let if_range = first_header(req, "if-range");
    let Some(http_range) = http_range else { return full(base) };
    if let Some(ir) = if_range {
        if ir.starts_with("W/") || (ir != last_modified && ir != etag) {
            return full(base);
        }
    }
    let ranges = match parse_range_header(&http_range, size as i128) {
        Ok(r) => r,
        Err(RangeErr::Malformed(msg)) => {
            return Ok(resp(StatusCode::BAD_REQUEST, Some("text/plain; charset=utf-8"), msg.as_bytes().to_vec()))
        }
        Err(RangeErr::Unsatisfiable) => {
            let mut r = resp(StatusCode::RANGE_NOT_SATISFIABLE, Some("text/plain; charset=utf-8"), vec![]);
            r.headers_mut().insert("content-range", HeaderValue::from_str(&format!("bytes */{size}")).unwrap());
            return Ok(r);
        }
    };
    match ranges.len() {
        0 => full(base),
        1 => {
            let (s, e) = ranges[0];
            let mut h = base;
            h.insert("content-range", HeaderValue::from_str(&format!("bytes {}-{}/{}", s, e - 1, size)).unwrap());
            h.insert("content-length", HeaderValue::from((e - s) as u64));
            let mut r = Response::new(file_body(path.to_path_buf(), s as u64, (e - s) as u64));
            *r.status_mut() = StatusCode::PARTIAL_CONTENT;
            *r.headers_mut() = h;
            Ok(r)
        }
        _ => {
            let boundary: String = {
                let mut b = [0u8; 13];
                rand::Rng::fill(&mut rand::thread_rng(), &mut b);
                hex::encode(b)
            };
            let mut f = tokio::fs::File::open(path).await.map_err(ise)?;
            let mut body: Vec<u8> = Vec::new();
            for &(s, e) in &ranges {
                body.extend_from_slice(
                    format!("--{boundary}\r\nContent-Type: {ctype}\r\nContent-Range: bytes {}-{}/{}\r\n\r\n", s, e - 1, size)
                        .as_bytes(),
                );
                f.seek(std::io::SeekFrom::Start(s as u64)).await.map_err(ise)?;
                let mut chunk = vec![0u8; (e - s) as usize];
                f.read_exact(&mut chunk).await.map_err(ise)?;
                body.extend_from_slice(&chunk);
                body.extend_from_slice(b"\r\n");
            }
            body.extend_from_slice(format!("--{boundary}--").as_bytes());
            let mut h = base;
            h.insert("content-type", HeaderValue::from_str(&format!("multipart/byteranges; boundary={boundary}")).unwrap());
            h.insert("content-length", HeaderValue::from(body.len()));
            let mut r = Response::new(Body::from(body));
            *r.status_mut() = StatusCode::PARTIAL_CONTENT;
            *r.headers_mut() = h;
            Ok(r)
        }
    }
}

// ------------------------------------------------------------------ routing (Starlette semantics)
enum Route {
    Render,
    Preview(String),
    Panel,
    Health,
}

/// Starlette matches `^/path$` against the percent-decoded path; Python's `$` also matches before a final "\n".
fn match_route(path: &str) -> Option<Route> {
    let exact = |p: &str| path == p || path.strip_suffix('\n') == Some(p);
    if exact("/render") {
        return Some(Route::Render);
    }
    if let Some(rest) = path.strip_prefix("/docview/preview/") {
        if !rest.is_empty() && !rest.contains('/') {
            return Some(Route::Preview(rest.to_string()));
        }
    }
    if exact("/docview/panel.js") {
        return Some(Route::Panel);
    }
    if exact("/health") {
        return Some(Route::Health);
    }
    None
}

/// uvicorn: urllib.parse.unquote(raw_path) (UTF-8, errors="replace").
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            out.push(u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap(), 16).unwrap());
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// urllib.parse.quote(url, safe=":/%#?=@[]!$&'()*+,;")
fn quote_url(s: &str) -> String {
    const SAFE: &[u8] = b":/%#?=@[]!$&'()*+,;_.-~";
    let mut out = String::new();
    for &c in s.as_bytes() {
        if c.is_ascii_alphanumeric() || SAFE.contains(&c) {
            out.push(c as char);
        } else {
            out.push_str(&format!("%{c:02X}"));
        }
    }
    out
}

fn redirect(req: &Request, peer: SocketAddr, path: &str) -> Result<Response, Response> {
    let h = req.headers();
    let mut scheme = "http".to_string();
    if peer.ip().to_string() == "127.0.0.1" {
        // uvicorn --proxy-headers trusts 127.0.0.1: the last X-Forwarded-Proto wins
        if let Some(v) = h.get_all("x-forwarded-proto").iter().last() {
            let p = pyx::strip(&latin1(v.as_bytes())).to_string();
            if ["http", "https", "ws", "wss"].contains(&p.as_str()) {
                scheme = p;
            }
        }
    }
    let p = path.replace('?', "%3F").replace('#', "%23").replace('\\', "%5C");
    let netloc = match first_header(h, "host") {
        Some(host) if !host.is_empty() => host,
        _ => {
            let local = peer; // fallback; uvicorn would use the server address
            local.to_string()
        }
    };
    let mut url = format!("{scheme}://{netloc}{p}");
    if let Some(q) = req.uri().query() {
        if !q.is_empty() {
            url.push('?');
            url.push_str(q);
        }
    }
    let mut r = resp(StatusCode::TEMPORARY_REDIRECT, None, vec![]);
    r.headers_mut().insert("location", HeaderValue::from_str(&quote_url(&url)).map_err(ise)?);
    Ok(r)
}

fn not_allowed(allow: &'static str) -> Response {
    let mut r = detail(405, "Method Not Allowed");
    r.headers_mut().insert("allow", HeaderValue::from_static(allow));
    r
}

async fn dispatch(State(app): State<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    let path = percent_decode(req.uri().path());
    let method = req.method().clone();
    let r: R = match match_route(&path) {
        Some(Route::Render) if method == Method::POST => {
            let (parts, body) = req.into_parts();
            // run to completion even if the client goes away (as Starlette does)
            tokio::spawn(render(app, parts.headers, body)).await.unwrap_or_else(|e| Err(ise(e)))
        }
        Some(Route::Render) => Err(not_allowed("POST")),
        Some(Route::Preview(id)) if method == Method::GET => {
            let headers = req.headers().clone();
            tokio::spawn(preview(app, id, headers)).await.unwrap_or_else(|e| Err(ise(e)))
        }
        Some(Route::Panel) if method == Method::GET => {
            let p = app.static_dir.join("panel.js");
            file_response(&p, "application/javascript", &[("cache-control", "no-cache")], req.headers()).await
        }
        Some(Route::Health) if method == Method::GET => Ok(json_resp(
            StatusCode::OK,
            &json!({
                "ok": true,
                "texlive": sandbox::texlive_year(),
                "tectonic": sandbox::BIN.join("tectonic").exists(),
                "pandoc": sandbox::BIN.join("pandoc").exists(),
            }),
        )),
        Some(_) => Err(not_allowed("GET")),
        None => {
            let mut out = Err(detail(404, "Not Found"));
            if path != "/" {
                let alt = if path.ends_with('/') { path.trim_end_matches('/').to_string() } else { format!("{path}/") };
                if match_route(&alt).is_some() {
                    out = redirect(&req, peer, &alt);
                }
            }
            out
        }
    };
    r.unwrap_or_else(|e| e)
}

// ------------------------------------------------------------------ main
/// `llm-docs sandbox-argv <work>`: the bwrap command lines of every tool, as JSON (for the parity check).
fn print_sandbox_argv(work: &Path) -> anyhow::Result<()> {
    let s = |p: sandbox::Plan| -> Value {
        json!({"argv": p.argv.iter().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>(), "timeout": p.timeout})
    };
    let year = sandbox::texlive_year();
    let mut out = Map::new();
    for e in ["pdflatex", "xelatex", "lualatex"] {
        out.insert(format!("latexmk_{e}"), sandbox::latexmk_plan(work, "main.tex", e, 90.0)?.map(s).unwrap_or(Value::Null));
    }
    out.insert("tectonic".into(), s(sandbox::tectonic_plan(work, "main.tex", 90.0)?));
    let args: Vec<String> = ["main.md", "-o", "main.docx"].iter().map(|x| x.to_string()).collect();
    out.insert("pandoc".into(), s(sandbox::pandoc_plan(work, &args, 90.0, false)?));
    out.insert("pandoc_pdf".into(), s(sandbox::pandoc_plan(work, &args, 90.0, true)?));
    out.insert("soffice".into(), s(sandbox::soffice_plan(work, "input.docx", 90.0)?));
    if let Some(y) = year {
        out.insert("texlive_setup".into(), s(sandbox::texlive_setup_plan(work, &y, 1800.0)?));
    }
    println!("{}", serde_json::to_string(&Value::Object(out))?);
    Ok(())
}

/// `llm-docs latex-check`: JSON lines {src, log, engine, tried} on stdin -> latex.rs results (parity check).
fn latex_check(app: &App) -> anyhow::Result<()> {
    use std::io::BufRead;
    for line in std::io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line?)?;
        let src = v["src"].as_str().unwrap_or("");
        let log = v["log"].as_str().unwrap_or("");
        let engine = v["engine"].as_str().unwrap_or("pdflatex");
        let tried: Vec<String> =
            v["tried"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        let out = json!({
            "pick_engine": latex::pick_engine(src),
            "fallback": latex::fallback_engine(engine, log),
            "brace": latex::brace_problems(src),
            "missing": latex::missing_chars(log),
            "strip": latex::strip_comments(src),
            "explain": latex::explain(log, src, engine, Some(app.installed_tex_files()), Some(&tried), 2200),
            "tex_errors": tex_errors(log, 3500),
            "safe_name": safe_name(src, "document"),
        });
        println!("{}", serde_json::to_string(&out)?);
    }
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    llm_common::init_tracing();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("sandbox-argv") => return print_sandbox_argv(Path::new(args.get(2).map(String::as_str).unwrap_or("/tmp/work"))),
        Some("texlive-setup") => {
            let r = sandbox::texlive_setup(1800.0).await?;
            print!("{}", r.out);
            std::process::exit(if r.code == 0 { 0 } else { 1 });
        }
        Some("latex-check") => {
            let app = App::new(String::new(), PathBuf::from("/dev/null"))?;
            return latex_check(&app);
        }
        _ => {}
    }
    let api_key = llm_common::env_req("DOCS_API_KEY")?;
    let app = App::new(api_key, llm_common::root().join("logs").join("docs.jsonl"))?;
    std::fs::create_dir_all(&app.cache)?;
    let router = axum::Router::new().fallback(dispatch).with_state(Arc::new(app));
    let listener = llm_common::listener("127.0.0.1:8003").await?;
    llm_common::serve(router, listener, Duration::from_secs(30)).await
}

#[cfg(test)]
mod tests;
