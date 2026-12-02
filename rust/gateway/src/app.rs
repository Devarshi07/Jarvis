//! Port of gateway/app.py: auth -> rate limit -> sanitize -> input moderation -> upstream (primary vLLM or the
//! CPU standby) -> output moderation while streaming -> audit. Also /process, /v1/models, /health, /admin/*.
//! Only these routes exist; everything else is 404 (with Starlette's 405 and trailing-slash redirects).

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::Response;
use futures::StreamExt;
use http_body_util::BodyExt;
use llm_common::now_f64;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::sync::mpsc;

use crate::guard::{GuardClient, Verdict};
use crate::ocr::{self, OcrError};
use crate::policy::Policy;
use crate::py::{self, Style};
use crate::sanitize::{self, PilOutcome, SanErr};
use crate::upstream::Upstream;

pub struct Config {
    pub root: PathBuf,
    pub policy: Policy,
    pub gateway_key: String,
    pub admin_key: String,
    pub vllm_key: String,
    pub vllm_url: String,
    pub standby_url: String,
    pub mode_file: PathBuf,
    /// None when moderation is disabled in the policy.
    pub guard_url: Option<String>,
}

#[derive(Default)]
struct Limiter {
    active: HashMap<String, i64>,
    hits: HashMap<String, VecDeque<f64>>,
}

pub struct App {
    pub pol: Policy,
    gateway_key: Vec<u8>,
    admin_key: Vec<u8>,
    pub primary: Upstream,
    pub standby: Upstream,
    pub mode: Mutex<Value>,
    mode_file: PathBuf,
    models_cache: Mutex<Option<Value>>,
    limiter: Mutex<Limiter>,
    pub guard: Option<GuardClient>,
    audit_dir: PathBuf,
    /// Tests: capture audit events instead of writing files.
    pub audit_sink: Option<Mutex<Vec<Value>>>,
}

// ---------------------------------------------------------------- responses
fn json_response(status: StatusCode, v: &Value) -> Response {
    let mut r = Response::new(Body::from(py::dumps(v, Style::Compact)));
    *r.status_mut() = status;
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

/// FastAPI's HTTPException response.
fn http_error(status: u16, detail: &str) -> Response {
    json_response(StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), &json!({"detail": detail}))
}

/// Starlette's ServerErrorMiddleware response for an unhandled exception.
fn internal_error(what: &str) -> Response {
    tracing::error!("unhandled error (HTTP 500): {what}");
    let mut r = Response::new(Body::from("Internal Server Error"));
    *r.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; charset=utf-8"));
    r
}

fn sse_response(body: Body) -> Response {
    let mut r = Response::new(body);
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    r
}

fn chunk(cid: &Value, model: &Value, delta: Value, finish: Option<&str>) -> String {
    let created = now_f64() as i64;
    let v = json!({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    format!("data: {}\n\n", py::dumps(&v, Style::Default))
}

pub fn blocked_msg(cats: &[String], where_: &str) -> String {
    format!(
        "⚠️ This {where_} was blocked by the safety filter ({}). If you think this is a mistake, rephrase your request or contact the admin.",
        cats.join(", ")
    )
}

/// True when a finished reply has thinking but no visible text and no tool call (Qwen3.5 sometimes ends its
/// turn without closing </think>): the caller then sends the thinking text as the answer.
pub fn ended_in_thinking(finish: Option<&Value>, content_truthy: bool, tool_calls_truthy: bool, thought: &str) -> bool {
    finish.and_then(|f| f.as_str()) == Some("stop") && !content_truthy && !tool_calls_truthy && !py::strip(thought).is_empty()
}

fn refusal(body: &Value, text: &str) -> Response {
    let cid = Value::from(format!("chatcmpl-guard-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]));
    let model = body.get("model").cloned().unwrap_or(Value::from(""));
    if py::truthy(body.get("stream")) {
        let s = chunk(&cid, &model, json!({"role": "assistant", "content": text}), None)
            + &chunk(&cid, &model, json!({}), Some("content_filter"))
            + "data: [DONE]\n\n";
        // a StreamingResponse in Python: chunked, no content-length
        return sse_response(Body::from_stream(futures::stream::once(async move { Ok::<_, std::io::Error>(Bytes::from(s)) })));
    }
    json_response(StatusCode::OK, &json!({"id": cid, "object": "chat.completion", "created": now_f64() as i64, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "content_filter"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}))
}

fn sha_hex(s: &str, n: usize) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))[..n].to_string()
}

fn header_str(h: &HeaderMap, name: &str) -> Option<String> {
    h.get(name).map(|v| py::latin1(v.as_bytes()))
}

fn has_images(clean: &Map<String, Value>) -> bool {
    clean.get("messages").and_then(|m| m.as_array()).map(|msgs| {
        msgs.iter().any(|m| match m.get("content") {
            Some(Value::Array(parts)) => parts.iter().any(|p| p.get("type").and_then(|t| t.as_str()) == Some("image_url")),
            _ => false,
        })
    }).unwrap_or(false)
}

/// The stand-in is a small text-only model: drop images and tools, keep the conversation.
pub fn for_standby(clean: &Map<String, Value>) -> Map<String, Value> {
    let mut msgs = Vec::new();
    for m in clean.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default() {
        let mut c = m.get("content").cloned().unwrap_or(Value::Null);
        if let Value::Array(parts) = &c {
            let mut text = parts
                .iter()
                .filter(|p| p.get("type").and_then(|t| t.as_str()) == Some("text"))
                .map(|p| p.get("text").map(py::to_str).unwrap_or_default())
                .collect::<Vec<_>>()
                .join("\n");
            if parts.iter().any(|p| p.get("type").and_then(|t| t.as_str()) == Some("image_url")) {
                text.push_str("\n[an image was attached, but the backup model cannot see images]");
            }
            c = Value::from(text);
        }
        let role = m.get("role").cloned().unwrap_or(Value::Null);
        let c_or = |c: &Value| if py::truthy(Some(c)) { c.clone() } else { Value::from("") };
        if role == "tool" {
            let s = if py::truthy(Some(&c)) { py::to_str(&c) } else { String::new() };
            msgs.push(json!({"role": "user", "content": format!("[tool result]\n{s}")}));
        } else if role == "assistant" && !py::truthy(Some(&c)) && py::truthy(m.get("tool_calls")) {
            continue;
        } else {
            msgs.push(json!({"role": role, "content": c_or(&c)}));
        }
    }
    let mut out: Map<String, Value> = clean
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "tools" | "tool_choice" | "parallel_tool_calls" | "response_format"
            | "chat_template_kwargs" | "thinking_token_budget"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    out.insert("messages".into(), Value::Array(msgs));
    out
}

fn err_name(e: &reqwest::Error) -> String {
    let kind = if e.is_connect() {
        "ConnectError"
    } else if e.is_timeout() {
        "ReadTimeout"
    } else if e.is_body() || e.is_decode() {
        "ReadError"
    } else {
        "HTTPError"
    };
    format!("{kind}: {e}")
}

/// Read the whole body (like `await request.body()`), keeping at most `cap + 1` bytes; returns (bytes, length).
async fn read_body(body: Body, cap: usize) -> Result<(Vec<u8>, usize), String> {
    let mut body = body;
    let mut buf = Vec::new();
    let mut total = 0usize;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|e| e.to_string())?;
        if let Some(d) = frame.data_ref() {
            total += d.len();
            if buf.len() <= cap {
                let room = cap + 1 - buf.len();
                buf.extend_from_slice(&d[..d.len().min(room)]);
            }
        }
    }
    Ok((buf, total))
}

/// `json.loads(bytes)`: Err(true) = JSONDecodeError (400 for chat), Err(false) = UnicodeDecodeError (500).
/// Bytes starting with a UTF-8 BOM are decoded as utf-8-sig, as json.detect_encoding does.
fn parse_json(raw: &[u8]) -> Result<Value, bool> {
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    if std::str::from_utf8(raw).is_err() {
        return Err(false);
    }
    serde_json::from_slice(raw).map_err(|_| true)
}

// ---------------------------------------------------------------- the app
impl App {
    pub fn new(cfg: Config) -> Arc<App> {
        let audit_dir = cfg.root.join(&cfg.policy.audit_dir);
        let _ = std::fs::create_dir_all(&audit_dir);
        let mode = load_mode(&cfg.mode_file);
        Arc::new(App {
            gateway_key: cfg.gateway_key.into_bytes(),
            admin_key: cfg.admin_key.into_bytes(),
            primary: Upstream::new("primary", &cfg.vllm_url, &cfg.vllm_key),
            standby: Upstream::new("standby", &cfg.standby_url, &cfg.vllm_key),
            mode: Mutex::new(mode),
            mode_file: cfg.mode_file,
            models_cache: Mutex::new(None),
            limiter: Mutex::new(Limiter::default()),
            guard: cfg.guard_url.as_deref().map(GuardClient::new),
            audit_dir,
            audit_sink: None,
            pol: cfg.policy,
        })
    }

    /// Metadata only: never message content. User id is hashed so logs aren't directly identifying.
    pub fn audit(&self, mut event: Map<String, Value>) {
        event.insert("ts".into(), Value::from(llm_common::local_ts()));
        if let Some(Value::String(u)) = event.get("user") {
            let h = sha_hex(u, 12);
            event.insert("user".into(), Value::from(h));
        }
        let v = Value::Object(event);
        if let Some(sink) = &self.audit_sink {
            sink.lock().unwrap().push(v);
            return;
        }
        let path = self.audit_dir.join(format!("{}.jsonl", chrono::Local::now().format("%Y-%m-%d")));
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = f.write_all(format!("{}\n", py::dumps(&v, Style::Default)).as_bytes());
        }
    }

    fn upstream(&self, name: &str) -> &Upstream {
        if name == "primary" {
            &self.primary
        } else {
            &self.standby
        }
    }

    pub fn choose(&self, vision: bool) -> Option<&Upstream> {
        let drain = *self.mode.lock().unwrap() == "drain";
        if self.primary.is_healthy() && !drain {
            return Some(&self.primary);
        }
        if self.standby.is_healthy() && !vision {
            return Some(&self.standby);
        }
        None
    }

    async fn wait_upstream(&self, vision: bool, deadline: Option<f64>) -> Option<&Upstream> {
        let deadline = deadline.unwrap_or_else(|| now_f64() + self.pol.hold_s);
        loop {
            if let Some(u) = self.choose(vision) {
                return Some(u);
            }
            if now_f64() >= deadline {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// Poll both upstreams every second (and the guard sidecar), auditing flips.
    pub async fn health_loop(self: Arc<App>) {
        if self.guard.is_some() {
            let app = self.clone();
            tokio::spawn(async move {
                while let Some(g) = &app.guard {
                    g.probe().await;
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            });
        }
        loop {
            for up in [&self.primary, &self.standby] {
                if let Some(ok) = up.probe().await {
                    let mut e = Map::new();
                    e.insert("event".into(), json!("upstream"));
                    e.insert("upstream".into(), json!(up.name));
                    e.insert("healthy".into(), json!(ok));
                    self.audit(e);
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    fn authorize(&self, h: &HeaderMap) -> Result<(), Response> {
        if check_bearer(h, &self.gateway_key) {
            Ok(())
        } else {
            Err(http_error(401, "unauthorized"))
        }
    }

    fn authorize_admin(&self, h: &HeaderMap) -> Result<(), Response> {
        if !self.admin_key.is_empty() && check_bearer(h, &self.admin_key) {
            Ok(())
        } else {
            Err(http_error(401, "unauthorized"))
        }
    }

    /// Rate-limit one request. `pool` picks the concurrency slot it takes: `None` takes none (memory review),
    /// `Chat` counts against concurrent_per_user, `Background` against its own BACKGROUND_SLOTS pool. All of
    /// them count toward the 5-min and daily limits.
    fn acquire(&self, uid: &str, pool: Option<Pool>) -> Option<&'static str> {
        let now = now_f64();
        let mut l = self.limiter.lock().unwrap();
        let (key, limit) = match pool {
            Some(p) => (p.key(uid), p.limit(&self.pol)),
            None => (String::new(), 0),
        };
        let active = *l.active.get(&key).unwrap_or(&0);
        let q = l.hits.entry(uid.to_string()).or_default();
        while q.front().map(|t| now - t > 86_400.0).unwrap_or(false) {
            q.pop_front();
        }
        let recent = q.iter().filter(|t| now - **t < 300.0).count() as i64;
        let concurrent = pool.is_some();
        if concurrent && active >= limit {
            return Some("too many requests at once; wait for your current reply to finish");
        }
        if recent >= self.pol.requests_per_5min {
            return Some("rate limit reached; try again in a few minutes");
        }
        if q.len() as i64 >= self.pol.requests_per_day {
            return Some("daily request limit reached");
        }
        q.push_back(now);
        if concurrent {
            *l.active.entry(key).or_insert(0) += 1;
        }
        None
    }

    fn release(&self, key: &str) {
        let mut l = self.limiter.lock().unwrap();
        let a = l.active.entry(key.to_string()).or_insert(0);
        *a = (*a - 1).max(0);
    }

    async fn moderate(&self, messages: &[(String, String)], blocklist: &[String]) -> (Verdict, Vec<String>) {
        let Some(g) = &self.guard else { return (Verdict::new("Disabled"), vec![]) };
        let v = g.check(messages).await;
        if v.label == "Error" {
            let hit = if self.pol.fail_closed { vec!["moderation unavailable".to_string()] } else { vec![] };
            return (v, hit);
        }
        let hit = v.blocked_by(blocklist);
        (v, hit)
    }

    async fn pil_fallback(&self, url: String, limits: Value) -> PilOutcome {
        match &self.guard {
            Some(g) => g.pil(json!({"op": "clean", "url": url, "limits": limits})).await,
            None => PilOutcome::Rejected("unreadable image".into()),
        }
    }
}

fn check_bearer(h: &HeaderMap, key: &[u8]) -> bool {
    let auth = h.get(header::AUTHORIZATION).map(|v| v.as_bytes()).unwrap_or(b"");
    let token: Vec<u8> = if auth.len() >= 7 && auth[..7].eq_ignore_ascii_case(b"bearer ") {
        py::latin1(&auth[7..]).into_bytes()
    } else {
        Vec::new()
    };
    token.len() == key.len() && bool::from(token.ct_eq(key))
}

fn load_mode(path: &PathBuf) -> Value {
    let Ok(text) = std::fs::read_to_string(path) else { return json!("auto") };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(o)) => o.get("mode").cloned().unwrap_or(json!("auto")),
        _ => json!("auto"),
    }
}

/// Per-user concurrency pools.
///
/// Open WebUI streams every real chat answer; its non-stream web requests are its own background tasks
/// (title at a new chat's start, tags after the first answer, search queries). Sharing the chat pool with
/// them made a second new chat started ~2 s after an answer 429 and show empty (tags + title + answer = 3 >
/// concurrent_per_user 2, seen 2026-11-30 04:37). So they get their own small pool: bounded (an Open WebUI
/// user calling its API with stream=false can't take unbounded GPU), and never starving real answers.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pool {
    Chat,
    Background,
}

const BACKGROUND_SLOTS: i64 = 3;

impl Pool {
    fn key(self, uid: &str) -> String {
        match self {
            Pool::Chat => uid.to_string(),
            Pool::Background => format!("{uid}\u{0}bg"),
        }
    }
    fn limit(self, pol: &crate::policy::Policy) -> i64 {
        match self {
            Pool::Chat => pol.concurrent_per_user,
            Pool::Background => BACKGROUND_SLOTS,
        }
    }
}

/// Holds a concurrency slot until released or dropped (the Python `release()` closure).
struct Slot {
    app: Arc<App>,
    key: String,
    done: AtomicBool,
}

impl Slot {
    /// `pool: None` = no slot was taken (nothing to release).
    fn new(app: &Arc<App>, uid: &str, pool: Option<Pool>) -> Slot {
        let key = pool.map(|p| p.key(uid)).unwrap_or_default();
        Slot { app: app.clone(), key, done: AtomicBool::new(pool.is_none()) }
    }
    fn release(&self) {
        if !self.done.swap(true, Ordering::SeqCst) {
            self.app.release(&self.key);
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.release();
    }
}

// ---------------------------------------------------------------- routing
const ROUTES: &[(&str, &[&str])] = &[
    // FastAPI's @app.get routes accept GET only (HEAD gets 405, like the Python gateway)
    ("/health", &["GET"]),
    ("/v1/models", &["GET"]),
    ("/admin/status", &["GET"]),
    ("/admin/mode", &["POST"]),
    ("/admin/reset-stats", &["POST"]),
    ("/v1/chat/completions", &["POST"]),
    ("/process", &["PUT"]),
];

pub fn router(app: Arc<App>) -> axum::Router {
    axum::Router::new().fallback(dispatch).with_state(app)
}

async fn dispatch(State(app): State<Arc<App>>, req: Request) -> Response {
    let path = py::unquote(&py::latin1(req.uri().path().as_bytes()));
    let method: Method = req.method().clone();
    let route = ROUTES.iter().find(|(p, _)| *p == path);
    let Some((p, methods)) = route else { return not_found(&req, &path) };
    if !methods.contains(&method.as_str()) {
        let mut r = http_error(405, "Method Not Allowed");
        r.headers_mut().insert(header::ALLOW, HeaderValue::from_str(&methods.join(", ")).expect("allow"));
        return r;
    }
    let (parts, body) = req.into_parts();
    let h = parts.headers;
    match *p {
        "/health" => health(&app),
        "/v1/models" => models(&app, &h).await,
        "/admin/status" => admin_status(&app, &h),
        "/admin/mode" => admin_mode(&app, &h, body).await,
        "/admin/reset-stats" => admin_reset(&app, &h),
        "/v1/chat/completions" => chat(app, h, body).await,
        "/process" => {
            // like a Python handler, it runs to completion even if the client goes away
            let app2 = app.clone();
            tokio::spawn(async move { process(app2, h, body).await })
                .await
                .unwrap_or_else(|e| internal_error(&e.to_string()))
        }
        _ => unreachable!(),
    }
}

/// Starlette: 307 to the path with/without a trailing slash if that matches a route, else 404.
fn not_found(req: &Request, path: &str) -> Response {
    if path != "/" {
        let alt = if path.ends_with('/') { path.trim_end_matches('/').to_string() } else { format!("{path}/") };
        if ROUTES.iter().any(|(p, _)| *p == alt) {
            let host = req.headers().get(header::HOST).map(|v| py::latin1(v.as_bytes())).unwrap_or_default();
            let q = req.uri().query().map(|q| format!("?{q}")).unwrap_or_default();
            let mut r = Response::new(Body::empty());
            *r.status_mut() = StatusCode::TEMPORARY_REDIRECT;
            if let Ok(v) = HeaderValue::from_str(&format!("http://{host}{alt}{q}")) {
                r.headers_mut().insert(header::LOCATION, v);
            }
            return r;
        }
    }
    http_error(404, "Not Found")
}

// ---------------------------------------------------------------- simple routes
fn health(app: &App) -> Response {
    let guard = app.guard.as_ref().map(|g| g.is_up()).unwrap_or(false);
    json_response(StatusCode::OK, &json!({"gateway": true, "vllm": app.primary.is_healthy(), "standby": app.standby.is_healthy(),
        "mode": *app.mode.lock().unwrap(), "serving": app.choose(false).map(|u| u.name).unwrap_or("none"), "guard": guard}))
}

/// Always answer with the primary's model list (cached), so the model never vanishes from the UI.
async fn models(app: &App, h: &HeaderMap) -> Response {
    if let Err(r) = app.authorize(h) {
        return r;
    }
    if app.primary.is_healthy() {
        if let Ok(r) = app.primary.get("/v1/models", Some(Duration::from_secs(5))).send().await {
            if r.status() == 200 {
                match r.bytes().await {
                    Ok(b) => match parse_json(&b) {
                        Ok(v) => {
                            *app.models_cache.lock().unwrap() = Some(v.clone());
                            return json_response(StatusCode::OK, &v);
                        }
                        Err(_) => return internal_error("models: invalid JSON from vLLM"),
                    },
                    Err(_) => {} // httpx.HTTPError: fall back to the cache
                }
            }
        }
    }
    let mut cache = app.models_cache.lock().unwrap();
    if cache.is_none() {
        *cache = Some(json!({"object": "list", "data": [{"id": app.pol.served_model_name, "object": "model", "owned_by": "vllm"}]}));
    }
    json_response(StatusCode::OK, cache.as_ref().unwrap())
}

fn admin_status(app: &App, h: &HeaderMap) -> Response {
    if let Err(r) = app.authorize_admin(h) {
        return r;
    }
    json_response(StatusCode::OK, &json!({"mode": *app.mode.lock().unwrap(), "serving": app.choose(false).map(|u| u.name),
        "primary": app.primary.summary(), "standby": app.standby.summary()}))
}

/// auto: primary when healthy, else standby. drain: new chats go to standby; in-flight ones finish.
async fn admin_mode(app: &App, h: &HeaderMap, body: Body) -> Response {
    if let Err(r) = app.authorize_admin(h) {
        return r;
    }
    let Ok((raw, _)) = read_body(body, usize::MAX - 1).await else { return internal_error("body") };
    let Ok(Value::Object(o)) = parse_json(&raw) else { return internal_error("admin/mode: bad JSON") };
    let mode = o.get("mode").cloned().unwrap_or(Value::Null);
    if mode != "auto" && mode != "drain" {
        return http_error(400, "mode must be auto or drain");
    }
    *app.mode.lock().unwrap() = mode.clone();
    let saved = py::dumps(&json!({"mode": mode, "ts": now_f64()}), Style::Default);
    if let Err(e) = std::fs::write(&app.mode_file, saved) {
        return internal_error(&format!("save_mode: {e}"));
    }
    let mut e = Map::new();
    e.insert("event".into(), json!("mode"));
    e.insert("mode".into(), mode.clone());
    app.audit(e);
    json_response(StatusCode::OK, &json!({"mode": mode}))
}

fn admin_reset(app: &App, h: &HeaderMap) -> Response {
    if let Err(r) = app.authorize_admin(h) {
        return r;
    }
    app.primary.reset_stats();
    app.standby.reset_stats();
    json_response(StatusCode::OK, &json!({"ok": true}))
}

fn obj(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

fn merged(first: &[(&str, Value)], base: &Map<String, Value>, rest: &[(&str, Value)]) -> Map<String, Value> {
    let mut m = obj(first);
    for (k, v) in base {
        m.insert(k.clone(), v.clone());
    }
    for (k, v) in rest {
        m.insert(k.to_string(), v.clone());
    }
    m
}

// ---------------------------------------------------------------- chat
async fn chat(app: Arc<App>, h: HeaderMap, body: Body) -> Response {
    if let Err(r) = app.authorize(&h) {
        return r;
    }
    let uid = header_str(&h, "x-openwebui-user-id").unwrap_or_else(|| "unknown".into());
    let role = header_str(&h, "x-openwebui-user-role").unwrap_or_else(|| "unknown".into());
    let t0 = Instant::now();
    let cap = app.pol.limits.max_request_bytes.max(0) as usize;
    let (raw, total) = match read_body(body, cap).await {
        Ok(x) => x,
        Err(e) => return internal_error(&format!("reading body: {e}")),
    };
    if total as i64 > app.pol.limits.max_request_bytes {
        return http_error(413, "request too large");
    }
    let body = match parse_json(&raw) {
        Ok(v) => v,
        Err(true) => return http_error(400, "invalid JSON"),
        Err(false) => return internal_error("UnicodeDecodeError in request body"),
    };
    drop(raw);
    let kid = header_str(&h, "x-api-key-id").filter(|k| !k.is_empty());
    // Open WebUI's background memory review takes no concurrency slot (still counts toward the 5-min/day
    // limits). Not for API-key traffic.
    let background = if kid.is_none() && body.is_object() {
        match sanitize::is_memory_review(body.get("messages")) {
            Ok(b) => b,
            Err(e) => return internal_error(&format!("{e:?}")),
        }
    } else {
        false
    };
    // Other non-stream web requests are Open WebUI's background tasks: their own bounded pool (see Pool).
    let pool = if background {
        None
    } else if kid.is_none() && !py::truthy(body.get("stream")) {
        Some(Pool::Background)
    } else {
        Some(Pool::Chat)
    };
    if let Some(why) = app.acquire(&uid, pool) {
        app.audit(obj(&[("event", json!("rate_limited")), ("user", json!(uid)), ("role", json!(role))]));
        return http_error(429, why);
    }
    let slot = Slot::new(&app, &uid, pool);

    let app2 = app.clone();
    let pil = move |url: String, limits: Value| {
        let app = app2.clone();
        async move { app.pil_fallback(url, limits).await }
    };
    let (mut clean, stats) = match sanitize::sanitize(&body, &app.pol, &pil).await {
        Ok(x) => x,
        Err(SanErr::Rejected(reason)) => {
            app.audit(obj(&[("event", json!("rejected")), ("user", json!(uid)), ("role", json!(role)), ("reason", json!(reason))]));
            slot.release();
            return http_error(400, &reason);
        }
        Err(SanErr::Internal(e)) => return internal_error(&e),
    };
    let msgs: Vec<Value> = clean["messages"].as_array().cloned().unwrap_or_default();
    let view = sanitize::guard_view(&msgs, 3);
    let (verdict, hit) = app.moderate(&view, &app.pol.block_input).await;
    let mut base = obj(&[("user", json!(uid)), ("role", json!(role))]);
    for (k, v) in stats {
        base.insert(k, v);
    }
    base.insert("in_label".into(), json!(verdict.label));
    base.insert("in_cats".into(), json!(verdict.categories));
    base.insert("in_guard_s".into(), json!(py::round_to(verdict.seconds, 2)));
    if let Some(k) = &kid {
        base.insert("api_key".into(), json!(sha_hex(k, 10)));
    }
    if !hit.is_empty() {
        app.audit(merged(&[("event", json!("blocked_input"))], &base, &[("blocked", json!(hit))]));
        slot.release();
        return refusal(&body, &blocked_msg(&hit, "request"));
    }

    // The 0.8B stand-in writes junk memories: while it serves, answer Open WebUI's memory review with
    // "no changes"; the next turn on the 9B reviews again.
    if base.get("task") == Some(&json!("memory_review")) && app.choose(false).map(|u| u.name) != Some("primary") {
        app.audit(merged(&[("event", json!("memory_review_skipped"))], &base, &[]));
        slot.release();
        return refusal(&body, "{\"operations\": []}");
    }

    if !py::truthy(clean.get("stream")) {
        // runs to completion even if the client disconnects, like the Python handler
        let app2 = app.clone();
        return tokio::spawn(async move { chat_once(app2, clean, base, view, slot, t0).await })
            .await
            .unwrap_or_else(|e| internal_error(&e.to_string()));
    }

    match clean.get_mut("stream_options") {
        None => {
            clean.insert("stream_options".into(), json!({"include_usage": true}));
        }
        Some(Value::Object(o)) => {
            o.insert("include_usage".into(), json!(true));
        }
        Some(_) => return internal_error("TypeError: stream_options is not a dict"),
    }
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let closed = tx.clone();
    let ctx = StreamCtx { app: app.clone(), clean, base, view, t0, tx, guard: StreamGuard { app: app.clone(), upstream: None, pending: None, slot } };
    tokio::spawn(async move {
        tokio::select! {
            _ = run_stream(ctx) => {}
            _ = closed.closed() => {}   // client went away: cancel, like Starlette cancelling the generator
        }
    });
    let stream = futures::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|x| (x, rx)) });
    sse_response(Body::from_stream(stream))
}

async fn chat_once(app: Arc<App>, clean: Map<String, Value>, mut base: Map<String, Value>, view: Vec<(String, String)>,
                   slot: Slot, t0: Instant) -> Response {
    let Some(up) = app.wait_upstream(has_images(&clean), None).await else {
        slot.release();
        return http_error(503, "the model is restarting; please try again in a minute");
    };
    let payload = if up.name == "primary" { Value::Object(clean.clone()) } else { Value::Object(for_standby(&clean)) };
    base.insert("upstream".into(), json!(up.name));
    up.begin();
    struct End<'a>(&'a Upstream, Slot);
    impl Drop for End<'_> {
        fn drop(&mut self) {
            self.0.end();
            self.1.release();
        }
    }
    let _end = End(up, slot);
    let res = match up.post_json("/v1/chat/completions", &payload, None).await {
        Ok(r) => {
            let status = r.status().as_u16();
            match r.bytes().await {
                Ok(b) => match parse_json(&b) {
                    Ok(v) => Ok((status, v)),
                    Err(_) => Err("JSONDecodeError: Expecting value".to_string()),
                },
                Err(e) => Err(err_name(&e)),
            }
        }
        Err(e) => Err(err_name(&e)),
    };
    let (status, mut data) = match res {
        Ok(x) => x,
        Err(e) => {
            up.record(false, None, None, None, Some(e));
            return http_error(502, "model error; please retry");
        }
    };
    let err = if status == 200 { None } else { Some(py::head(&py::to_str(&data), 300).to_string()) };
    up.record(status == 200, None, None, None, err);
    if status == 200 {
        let Some(msg) = data.get("choices").and_then(|c| c.get(0)).and_then(|c| c.get("message")).filter(|m| m.is_object()) else {
            return internal_error("KeyError: choices[0].message");
        };
        let as_text = |v: Option<&Value>| -> Result<String, ()> {
            match v {
                None => Ok(String::new()),
                Some(Value::String(s)) => Ok(s.clone()),
                Some(_) => Err(()),
            }
        };
        let Ok(thought) = as_text(py::or(py::or(msg.get("reasoning_content"), msg.get("reasoning")), None)) else {
            return internal_error("TypeError: reasoning is not a str");
        };
        let Ok(content) = as_text(py::or(msg.get("content"), None)) else {
            return internal_error("TypeError: content is not a str");
        };
        let mut oview = view.clone();
        oview.push(("assistant".into(), format!("{thought}{content}")));
        let (ov, ohit) = app.moderate(&oview, &app.pol.block_output).await;
        let finish = data["choices"][0].get("finish_reason").cloned();
        let msg = data["choices"][0]["message"].as_object_mut().expect("checked");
        if !ohit.is_empty() {
            msg.insert("content".into(), json!(blocked_msg(&ohit, "response")));
            msg.shift_remove("tool_calls");
            msg.shift_remove("reasoning_content");
            msg.shift_remove("reasoning");
            data["choices"][0]["finish_reason"] = json!("content_filter");
        } else if ended_in_thinking(finish.as_ref(), py::truthy(msg.get("content")), py::truthy(msg.get("tool_calls")), &thought) {
            msg.insert("content".into(), json!(py::strip(&thought)));
            base.insert("repaired".into(), json!(true));
        }
        let tokens = match data.get("usage") {
            None => Value::Null,
            Some(Value::Object(u)) => u.get("completion_tokens").cloned().unwrap_or(Value::Null),
            Some(_) => return internal_error("AttributeError: usage"),
        };
        app.audit(merged(&[("event", json!("chat"))], &base, &[
            ("out_label", json!(ov.label)), ("out_cats", json!(ov.categories)), ("blocked", json!(ohit)),
            ("tokens", tokens), ("secs", json!(py::round_to(t0.elapsed().as_secs_f64(), 2)))]));
    }
    json_response(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY), &data)
}

// ---------------------------------------------------------------- streaming
struct StreamGuard {
    app: Arc<App>,
    upstream: Option<&'static str>,
    pending: Option<tokio::task::JoinHandle<(Verdict, Vec<String>)>>,
    slot: Slot,
}

impl Drop for StreamGuard {
    /// the generator's `finally:`
    fn drop(&mut self) {
        if let Some(name) = self.upstream {
            self.app.upstream(name).end();
        }
        if let Some(p) = self.pending.take() {
            p.abort();
        }
    }
}

struct StreamCtx {
    app: Arc<App>,
    clean: Map<String, Value>,
    base: Map<String, Value>,
    view: Vec<(String, String)>,
    t0: Instant,
    tx: mpsc::Sender<Result<Bytes, std::io::Error>>,
    guard: StreamGuard,
}

struct Gone;

async fn emit(tx: &mpsc::Sender<Result<Bytes, std::io::Error>>, s: String) -> Result<(), Gone> {
    tx.send(Ok(Bytes::from(s))).await.map_err(|_| Gone)
}

/// httpx's `aiter_lines()` over a byte stream: str.splitlines() terminators, UTF-8 with replacement.
#[derive(Default)]
pub struct LineSplitter {
    buf: Vec<u8>,
}

impl LineSplitter {
    pub fn push(&mut self, data: &[u8], out: &mut Vec<String>) {
        self.buf.extend_from_slice(data);
        let b = &self.buf;
        let mut start = 0;
        let mut i = 0;
        let mut consumed = 0;
        while i < b.len() {
            let term = match b[i] {
                b'\n' | 0x0b | 0x0c | 0x1c | 0x1d | 0x1e => 1,
                b'\r' => {
                    if i + 1 == b.len() {
                        break; // maybe \r\n: wait for more
                    }
                    if b[i + 1] == b'\n' { 2 } else { 1 }
                }
                0xC2 if b.get(i + 1) == Some(&0x85) => 2,
                0xE2 if b.get(i + 1) == Some(&0x80) && matches!(b.get(i + 2), Some(0xA8) | Some(0xA9)) => 3,
                _ => 0,
            };
            if term > 0 {
                out.push(String::from_utf8_lossy(&b[start..i]).into_owned());
                i += term;
                start = i;
                consumed = i;
            } else {
                i += 1;
            }
        }
        self.buf.drain(..consumed);
    }

    pub fn finish(&mut self, out: &mut Vec<String>) {
        if self.buf.is_empty() {
            return;
        }
        let mut rest = std::mem::take(&mut self.buf);
        if rest.last() == Some(&b'\r') {
            rest.pop();
        }
        out.push(String::from_utf8_lossy(&rest).into_owned());
    }
}

/// Relay vLLM's SSE stream while re-moderating the growing answer in the background.
async fn run_stream(mut cx: StreamCtx) {
    if let Err(Gone) = stream_body(&mut cx).await {
        // receiver gone: nothing more to do; StreamGuard/Slot clean up
    }
}

async fn stream_body(cx: &mut StreamCtx) -> Result<(), Gone> {
    let app = cx.app.clone();
    let every = app.pol.output_check_every_chars;
    let vision = has_images(&cx.clean);
    let mut cid = json!("chatcmpl-guard");
    let mut model = cx.clean.get("model").cloned().unwrap_or(json!(""));
    let (mut answer, mut answer_len, mut checked_at) = (String::new(), 0usize, 0usize);
    let mut hit: Vec<String> = vec![];
    let mut usage: Option<Value> = None;
    let (mut thought, mut content_chars, mut tool_seen, mut finish) = (String::new(), 0usize, false, None::<Value>);
    let mut ttft: Option<f64> = None;

    // hold (with SSE keep-alive comments) until the GPU model or the stand-in can take the request
    let deadline = now_f64() + app.pol.hold_s;
    let up = loop {
        if let Some(u) = app.choose(vision) {
            break Some(u);
        }
        if now_f64() >= deadline {
            break None;
        }
        emit(&cx.tx, ": waiting for the model\n\n".into()).await?;
        app.wait_upstream(vision, Some(deadline.min(now_f64() + 5.0))).await;
    };
    let Some(up) = up else {
        emit(&cx.tx, chunk(&cid, &model, json!({"role": "assistant", "content": "⚠️ The model is restarting. Please send your message again in a minute."}), Some("stop"))).await?;
        emit(&cx.tx, "data: [DONE]\n\n".into()).await?;
        return Ok(());
    };
    let payload = if up.name == "primary" {
        Value::Object(cx.clean.clone())
    } else {
        let mut p = for_standby(&cx.clean);
        p.insert("stream_options".into(), json!({"include_usage": true}));
        Value::Object(p)
    };
    cx.base.insert("upstream".into(), json!(up.name));
    up.begin();
    cx.guard.upstream = Some(up.name);
    let t_up = Instant::now();
    if up.name == "standby" && !app.pol.standby_note.is_empty() {
        emit(&cx.tx, chunk(&cid, &model, json!({"role": "assistant", "content": format!("{}\n\n", app.pol.standby_note)}), None)).await?;
    }

    let check = |app: Arc<App>, view: Vec<(String, String)>, text: String| {
        tokio::spawn(async move {
            let mut v = view;
            v.push(("assistant".into(), text));
            app.moderate(&v, &app.pol.block_output).await
        })
    };

    let failure: Option<String> = 'relay: {
        let r = match up.post_json_builder("/v1/chat/completions", &payload).send().await {
            Ok(r) => r,
            Err(e) => break 'relay Some(err_name(&e)),
        };
        if r.status() != 200 {
            let status = r.status().as_u16();
            let body = match r.bytes().await {
                Ok(b) => b,
                Err(e) => break 'relay Some(err_name(&e)),
            };
            let err = py::head(&String::from_utf8_lossy(&body), 500).to_string();
            up.record(false, None, None, None, Some(format!("HTTP {status}: {err}")));
            emit(&cx.tx, chunk(&cid, &model, json!({"role": "assistant", "content": format!("⚠️ Model error: {err}")}), Some("stop"))).await?;
            emit(&cx.tx, "data: [DONE]\n\n".into()).await?;
            return Ok(());
        }
        let mut bytes = r.bytes_stream();
        let mut splitter = LineSplitter::default();
        let mut lines: Vec<String> = Vec::new();
        let mut eof = false;
        'outer: loop {
            if lines.is_empty() {
                if eof {
                    break;
                }
                match bytes.next().await {
                    Some(Ok(b)) => splitter.push(&b, &mut lines),
                    Some(Err(e)) => break 'relay Some(err_name(&e)),
                    None => {
                        splitter.finish(&mut lines);
                        eof = true;
                    }
                }
                lines.reverse();
                continue;
            }
            let line = lines.pop().expect("non-empty");
            let Some(data) = line.strip_prefix("data: ") else { continue };
            if py::strip(data) == "[DONE]" {
                break;
            }
            let Ok(obj) = serde_json::from_str::<Value>(data) else { continue };
            // anything but the OpenAI chunk shape raised in Python (AttributeError/TypeError): abort the response
            let flow = (|| -> Result<(), ()> {
                let o = obj.as_object().ok_or(())?;
                if let Some(v) = o.get("id") {
                    cid = v.clone();
                }
                if let Some(v) = o.get("model") {
                    model = v.clone();
                }
                if py::truthy(o.get("usage")) {
                    usage = o.get("usage").cloned();
                }
                let empty = vec![];
                let choices = match o.get("choices") {
                    None => &empty,
                    Some(Value::Array(a)) => a,
                    Some(_) => return Err(()),
                };
                for ch in choices {
                    let ch = ch.as_object().ok_or(())?;
                    let d = match py::or(ch.get("delta"), None) {
                        None => Map::new(),
                        Some(Value::Object(d)) => d.clone(),
                        Some(_) => return Err(()),
                    };
                    let text = |v: Option<&Value>| -> Result<String, ()> {
                        match v {
                            None => Ok(String::new()),
                            Some(Value::String(s)) => Ok(s.clone()),
                            Some(_) => Err(()),
                        }
                    };
                    let r_piece = text(py::or(py::or(d.get("reasoning_content"), d.get("reasoning")), None))?;
                    let c_piece = text(py::or(d.get("content"), None))?;
                    let tools = py::truthy(d.get("tool_calls"));
                    if ttft.is_none() && (!r_piece.is_empty() || !c_piece.is_empty() || tools) {
                        ttft = Some(t_up.elapsed().as_secs_f64());
                    }
                    answer_len += py::len(&r_piece) + py::len(&c_piece);
                    answer.push_str(&r_piece);
                    answer.push_str(&c_piece);
                    thought.push_str(&r_piece);
                    content_chars += py::len(&c_piece);
                    tool_seen = tool_seen || tools;
                    if py::truthy(ch.get("finish_reason")) {
                        finish = ch.get("finish_reason").cloned();
                    }
                }
                Ok(())
            })();
            if flow.is_err() {
                let _ = cx.tx.send(Err(std::io::Error::other("stream aborted"))).await;
                return Ok(());
            }
            // a background check finished: stop the stream if it flagged the answer
            if cx.guard.pending.as_ref().map(|p| p.is_finished()).unwrap_or(false) {
                let p = cx.guard.pending.take().expect("pending");
                hit = p.await.map(|(_, h)| h).unwrap_or_default();
                if !hit.is_empty() {
                    break 'outer;
                }
            }
            if cx.guard.pending.is_none() && (answer_len - checked_at) as i64 >= every && app.guard.is_some() {
                checked_at = answer_len;
                cx.guard.pending = Some(check(app.clone(), cx.view.clone(), py::tail(&answer, 6000).to_string()));
            }
            emit(&cx.tx, format!("{line}\n\n")).await?;
        }
        let t_done = t_up.elapsed().as_secs_f64(); // speed stats exclude the final moderation pass
        // final verdict on the full answer (the text has already streamed)
        if hit.is_empty() {
            if let Some(p) = cx.guard.pending.take() {
                hit = p.await.map(|(_, h)| h).unwrap_or_default();
            }
            if hit.is_empty() {
                hit = check(app.clone(), cx.view.clone(), py::tail(&answer, 6000).to_string()).await.map(|(_, h)| h).unwrap_or_default();
            }
        }
        if !hit.is_empty() {
            emit(&cx.tx, chunk(&cid, &model, json!({"content": format!("\n\n{}", blocked_msg(&hit, "response"))}), Some("content_filter"))).await?;
        } else if ended_in_thinking(finish.as_ref(), content_chars > 0, tool_seen, &thought) {
            cx.base.insert("repaired".into(), json!(true));
            emit(&cx.tx, chunk(&cid, &model, json!({"content": py::strip(&thought)}), Some("stop"))).await?;
        }
        // Free the user's concurrency slot before [DONE]: Open WebUI starts the next request the moment it sees
        // [DONE]. Upstream in-flight is still counted until the end.
        cx.guard.slot.release();
        emit(&cx.tx, "data: [DONE]\n\n".into()).await?;
        let tokens = usage.as_ref().and_then(|u| u.get("completion_tokens")).cloned();
        up.record(true, ttft, tokens.as_ref(), Some(t_done), None);
        let mut ev = merged(&[("event", json!("chat"))], &cx.base, &[("stream", json!(true)), ("blocked", json!(hit))]);
        ev.insert("tokens".into(), tokens.unwrap_or(Value::Null));
        ev.insert("secs".into(), json!(py::round_to(cx.t0.elapsed().as_secs_f64(), 2)));
        app.audit(ev);
        None
    };
    if let Some(e) = failure {
        // upstream died mid-answer (crash): tell the user instead of hanging
        up.record(false, None, None, None, Some(e));
        emit(&cx.tx, chunk(&cid, &model, json!({"content": "\n\n⚠️ The model restarted while answering. Please regenerate."}), Some("stop"))).await?;
        emit(&cx.tx, "data: [DONE]\n\n".into()).await?;
    }
    Ok(())
}

// ---------------------------------------------------------------- /process
/// Open WebUI external document loader: returns {page_content, metadata}.
async fn process(app: Arc<App>, h: HeaderMap, body: Body) -> Response {
    if let Err(r) = app.authorize(&h) {
        return r;
    }
    let uid = header_str(&h, "x-openwebui-user-id").unwrap_or_else(|| "unknown".into());
    let role = header_str(&h, "x-openwebui-user-role").unwrap_or_else(|| "unknown".into());
    let cap = app.pol.ocr_max_file_bytes.max(0) as usize;
    let (data, total) = match read_body(body, cap).await {
        Ok(x) => x,
        Err(e) => return internal_error(&format!("reading body: {e}")),
    };
    if total as i64 > app.pol.ocr_max_file_bytes {
        return http_error(413, "file too large (25 MB limit)");
    }
    let filename = py::unquote(&header_str(&h, "x-filename").unwrap_or_else(|| "document".into()));
    if let Some(why) = app.acquire(&uid, Some(Pool::Chat)) {
        return http_error(429, why);
    }
    let _slot = Slot::new(&app, &uid, Some(Pool::Chat));
    let t0 = Instant::now();
    // OCR needs the vision model: during an upgrade, wait for the GPU model instead of failing
    let Some(up) = app.wait_upstream(true, None).await else {
        return http_error(503, "the model is restarting; please upload again in a minute");
    };
    up.begin();
    struct End<'a>(&'a Upstream);
    impl Drop for End<'_> {
        fn drop(&mut self) {
            self.0.end();
        }
    }
    let _end = End(up);
    let model = match up.get("/v1/models", None).send().await {
        Ok(r) => match r.bytes().await.ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
            Some(v) => match v.get("data").and_then(|d| d.get(0)).and_then(|d| d.get("id")) {
                Some(id) => id.clone(),
                None => return internal_error("KeyError: models data[0].id"),
            },
            None => return internal_error("models: invalid JSON"),
        },
        Err(e) => return internal_error(&err_name(&e)),
    };
    let nbytes = data.len();
    let mime = header_str(&h, "content-type").unwrap_or_default();
    let res = ocr::extract(data, &mime, &filename, up, &model, &app.pol, app.guard.as_ref(), app.pol.document_injection_scan).await;
    let result = match res {
        Ok(v) => v,
        Err(OcrError::Unsupported(reason)) => {
            app.audit(obj(&[("event", json!("document_rejected")), ("user", json!(uid)), ("role", json!(role)), ("reason", json!(reason))]));
            return http_error(415, &reason);
        }
        Err(OcrError::Internal(e)) => return internal_error(&e),
    };
    let md = &result["metadata"];
    app.audit(obj(&[("event", json!("document")), ("user", json!(uid)), ("role", json!(role)), ("bytes", json!(nbytes)),
        ("pages", md["pages"].clone()), ("ocr_pages", md["ocr_pages"].clone()), ("injection_warning", md["injection_warning"].clone()),
        ("secs", json!(py::round_to(t0.elapsed().as_secs_f64(), 2)))]));
    json_response(StatusCode::OK, &result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(chunks: &[&[u8]]) -> Vec<String> {
        let mut s = LineSplitter::default();
        let mut out = vec![];
        for c in chunks {
            s.push(c, &mut out);
        }
        s.finish(&mut out);
        out
    }

    #[test]
    fn lines_like_httpx() {
        assert_eq!(split(&[b"data: a\n\ndata: b\r", b"\ndata: c"]), ["data: a", "", "data: b", "data: c"]);
        assert_eq!(split(&[b"x\xe2\x80", b"\xa8y\r\rz\xc2\x85w"]), ["x", "y", "", "z", "w"]);
        assert_eq!(split(&[b"a\xff\n", b"\xe2\x82"]), ["a\u{fffd}", "\u{fffd}"]);
        assert_eq!(split(&[b"end\r"]), ["end"]);
    }

    #[test]
    fn predicate() {
        // gateway/tests/test_thinking_and_scan.py::test_predicate
        let stop = json!("stop");
        let length = json!("length");
        assert!(ended_in_thinking(Some(&stop), false, false, "the answer"), "stop + thinking only -> repair");
        assert!(!ended_in_thinking(Some(&stop), true, false, "t"), "visible content -> no repair");
        assert!(!ended_in_thinking(Some(&stop), false, true, "t"), "tool call -> no repair");
        assert!(!ended_in_thinking(Some(&length), false, false, "t"), "cut off by max_tokens -> no repair");
        assert!(!ended_in_thinking(Some(&stop), false, false, "  \n"), "empty thinking -> no repair");
    }

    #[tokio::test]
    async fn background_tasks_do_not_starve_answers() {
        // 2026-11-30 04:37: tags(previous chat) + title(new chat) + the new chat's streamed answer = 3 requests;
        // with one shared pool of concurrent_per_user = 2 the answer 429'd and showed empty.
        let app = test_app("http://127.0.0.1:9");
        assert_eq!(app.pol.concurrent_per_user, 2);
        let tags = app.acquire("u", Some(Pool::Background));
        let title = app.acquire("u", Some(Pool::Background));
        assert!(tags.is_none() && title.is_none());
        assert!(app.acquire("u", Some(Pool::Chat)).is_none(), "the answer gets a chat slot");
        assert!(app.acquire("u", Some(Pool::Chat)).is_none(), "second concurrent answer still fits");
        assert!(app.acquire("u", Some(Pool::Chat)).is_some(), "chat pool is still capped at 2");
        // background pool is bounded too (stream=false via Open WebUI's API can't take unbounded GPU)
        assert!(app.acquire("u", Some(Pool::Background)).is_none());
        assert!(app.acquire("u", Some(Pool::Background)).is_some(), "background pool capped at 3");
        // pools are per user, and a slot dropped returns to its own pool
        assert!(app.acquire("v", Some(Pool::Chat)).is_none());
        {
            let _s = Slot::new(&app, "u", Some(Pool::Background));
        }
        assert!(app.acquire("u", Some(Pool::Background)).is_none(), "dropped slot freed a background slot");
        assert!(app.acquire("u", Some(Pool::Chat)).is_some(), "...not a chat slot");
        // memory review (no pool) only counts toward the rate limits
        assert!(app.acquire("u", None).is_none());
    }

    #[test]
    fn standby_payload() {
        let clean: Map<String, Value> = serde_json::from_value(json!({"model": "m", "tools": [], "chat_template_kwargs": {}, "stream": true,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "x"}}]},
                         {"role": "assistant", "content": null, "tool_calls": [{"id": "1"}]},
                         {"role": "tool", "content": null},
                         {"role": "assistant", "content": "ok", "reasoning": "r"}]})).unwrap();
        let out = for_standby(&clean);
        assert_eq!(Value::Object(out), json!({"model": "m", "stream": true, "messages": [
            {"role": "user", "content": "hi\n[an image was attached, but the backup model cannot see images]"},
            {"role": "user", "content": "[tool result]\n"},
            {"role": "assistant", "content": "ok"}]}));
    }

    // ------------------------------------------------ the stream/non-stream repair tests, against a mock upstream
    use axum::routing::{get, post};

    async fn mock(lines: Vec<String>, response: Value) -> String {
        let lines = Arc::new(lines);
        let response = Arc::new(response);
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/chat/completions", post(move |body: axum::Json<Value>| {
                let lines = lines.clone();
                let response = response.clone();
                async move {
                    if py::truthy(body.get("stream")) {
                        let s: String = lines.iter().map(|l| format!("{l}\n\n")).collect();
                        sse_response(Body::from(s))
                    } else {
                        json_response(StatusCode::OK, &response)
                    }
                }
            }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        format!("http://{addr}")
    }

    fn test_app(url: &str) -> Arc<App> {
        let dir = std::env::temp_dir().join(format!("gw-test-{}", uuid::Uuid::new_v4().simple()));
        let cfg = Config {
            root: dir.clone(),
            policy: Policy::parse(include_str!("../../../gateway/policy.toml")).unwrap(),
            gateway_key: "test-key".into(),
            admin_key: String::new(),
            vllm_key: "x".into(),
            vllm_url: url.into(),
            standby_url: "http://127.0.0.1:9".into(),
            mode_file: dir.join("mode.json"),
            guard_url: None, // moderation disabled in these tests, as in the Python test
        };
        let mut app = App::new(cfg);
        Arc::get_mut(&mut app).unwrap().audit_sink = Some(Mutex::new(vec![]));
        app.primary.healthy.store(true, Ordering::Relaxed);
        app
    }

    fn sse(delta: Option<Value>, finish: Option<&str>, usage: Option<Value>) -> String {
        let mut o = json!({"id": "c", "model": "m", "choices": match &delta {
            None => json!([]),
            Some(d) => json!([{"index": 0, "delta": d, "finish_reason": finish}]),
        }});
        if let Some(u) = usage {
            o["usage"] = u;
        }
        format!("data: {}", py::dumps(&o, Style::Default))
    }

    fn contents(raw: &str) -> String {
        let mut text = String::new();
        for block in raw.split("\n\n") {
            if let Some(d) = block.strip_prefix("data: ") {
                if py::strip(d) != "[DONE]" {
                    let v: Value = serde_json::from_str(d).unwrap();
                    for ch in v["choices"].as_array().unwrap() {
                        text.push_str(ch["delta"].get("content").and_then(|c| c.as_str()).unwrap_or(""));
                    }
                }
            }
        }
        text
    }

    async fn call(app: &Arc<App>, body: Value) -> (StatusCode, String) {
        let req = Request::builder().method("POST").uri("/v1/chat/completions")
            .header("authorization", "Bearer test-key").body(Body::from(body.to_string())).unwrap();
        let resp = dispatch(State(app.clone()), req).await;
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    async fn run_stream_case(lines: Vec<String>) -> (String, Vec<Value>) {
        let url = mock(lines, json!({})).await;
        let app = test_app(&url);
        let (_, raw) = call(&app, json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]})).await;
        let ev = app.audit_sink.as_ref().unwrap().lock().unwrap().clone();
        (raw, ev)
    }

    // gateway/tests/test_thinking_and_scan.py::test_stream
    #[tokio::test]
    async fn stream_thinking_only_is_repaired() {
        let bad = vec![sse(Some(json!({"role": "assistant", "reasoning": "Perfect! Here are "})), None, None),
                       sse(Some(json!({"reasoning": "the links."})), None, None), sse(Some(json!({})), Some("stop"), None),
                       sse(None, None, Some(json!({"completion_tokens": 9}))), "data: [DONE]".into()];
        let (raw, ev) = run_stream_case(bad).await;
        assert_eq!(contents(&raw), "Perfect! Here are the links.", "stream: thinking-only reply is sent as the answer");
        assert!(raw.trim_end().ends_with("data: [DONE]"), "stream: still ends with [DONE]");
        assert_eq!(ev.last().unwrap().get("repaired"), Some(&json!(true)), "stream: audit marks the reply as repaired");

        let good = vec![sse(Some(json!({"reasoning": "think"})), None, None), sse(Some(json!({"content": "Answer."})), None, None),
                        sse(Some(json!({})), Some("stop"), None), "data: [DONE]".into()];
        let (raw, ev) = run_stream_case(good).await;
        assert_eq!(contents(&raw), "Answer.", "stream: normal reply untouched");
        assert!(ev.last().unwrap().get("repaired").is_none(), "stream: normal reply not marked");

        let tool = vec![sse(Some(json!({"reasoning": "search"})), None, None),
                        sse(Some(json!({"tool_calls": [{"index": 0, "id": "t", "function": {"name": "s", "arguments": "{}"}}]})), None, None),
                        sse(Some(json!({})), Some("tool_calls"), None), "data: [DONE]".into()];
        let (raw, ev) = run_stream_case(tool).await;
        assert!(contents(&raw).is_empty() && ev.last().unwrap().get("repaired").is_none(), "stream: tool-call round untouched");
    }

    // gateway/tests/test_thinking_and_scan.py::test_nonstream
    #[tokio::test]
    async fn nonstream_thinking_only_is_repaired() {
        async fn go(message: Value) -> Value {
            let url = mock(vec![], json!({"id": "c", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {}})).await;
            let app = test_app(&url);
            let (status, body) = call(&app, json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})).await;
            assert_eq!(status, 200);
            serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["message"].clone()
        }
        let m = go(json!({"role": "assistant", "content": null, "reasoning": "The answer is 4."})).await;
        assert_eq!(m["content"], "The answer is 4.", "non-stream: thinking-only reply gets content");
        let m = go(json!({"role": "assistant", "content": "4", "reasoning": "think"})).await;
        assert_eq!(m["content"], "4", "non-stream: normal reply untouched");
    }

    // gateway/tests/test_thinking_and_scan.py::test_scan, through a counting guard sidecar
    #[tokio::test]
    async fn injection_scan_calls() {
        let calls: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(vec![]));
        let c2 = calls.clone();
        let stub = axum::Router::new().route("/check", post(move |b: axum::Json<Value>| {
            let c = c2.clone();
            async move {
                c.lock().unwrap().push(py::len(b["messages"][0]["content"].as_str().unwrap()));
                axum::Json(json!({"label": "Safe", "categories": [], "refusal": null, "seconds": 0.0}))
            }
        }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, stub).await.unwrap() });
        let g = GuardClient::new(&format!("http://{addr}"));
        for (length, want) in [(1500usize, 1usize), (5153, 1), (6000, 1), (7000, 2), (13_000, 3), (60_000, 3)] {
            calls.lock().unwrap().clear();
            assert!(!ocr::injection_scan(&"a".repeat(length), &g).await);
            let got = calls.lock().unwrap().clone();
            assert!(got.len() == want && got.iter().all(|n| *n <= 6000), "scan of {length} chars: {got:?} (want {want})");
        }
        calls.lock().unwrap().clear();
        ocr::injection_scan(&"x".repeat(13_000), &g).await;
        assert!(calls.lock().unwrap().iter().sum::<usize>() >= 13_000, "a 13,000-char document is fully covered");
    }
}
