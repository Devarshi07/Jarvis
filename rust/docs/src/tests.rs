//! Port of services/docs/tests/test_latex.py: the pure-helper unit tests and every compile test, run through
//! the same code path as POST /render (sandboxed TeX Live). Compile tests are serialized (one build at a time)
//! and need TeX Live + bwrap, like the Python suite. Builds go to $DOCS_WORK (default
//! /tmp/llm-docs-test-<uid>) and log to $DOCS_WORK/docs-test.jsonl, never to logs/docs.jsonl.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Value};

use super::*;

const JAKE: &str = include_str!("../../../services/docs/tests/jake_resume.tex");

fn jake_icons() -> String {
    JAKE.replace(
        r"\input{glyphtounicode}",
        "\\usepackage{fontawesome5}\n\\usepackage[dvipsnames]{xcolor}\n\\input{glyphtounicode}",
    )
    .replace(r"\small 123-456-7890 $|$", r"\small \faPhone\ 123-456-7890 $|$ {\color{NavyBlue}\faGithub} $|$")
}

const MODERNCV: &str = r"\documentclass[11pt,a4paper,sans]{moderncv}
\moderncvstyle{classic}
\moderncvcolor{blue}
\usepackage[scale=0.75]{geometry}
\name{Ada}{Lovelace}
\title{Analyst}
\address{12 St James's Square}{London}{UK}
\phone[mobile]{+44~20~7946~0000}
\email{ada@example.org}
\social[github]{ada}
\social[linkedin]{ada-lovelace}
\begin{document}
\makecvtitle
\section{Education}
\cventry{1832--1835}{Mathematics}{Private tutoring}{London}{}{Studied with Augustus De Morgan.}
\section{Experience}
\cventry{1842--1843}{Translator and author}{Scientific Memoirs}{London}{}{%
\begin{itemize}
\item Translated Menabrea's paper on the Analytical Engine
\item Added Notes A--G, including the first published algorithm
\end{itemize}}
\section{Skills}
\cvitem{Languages}{English, French, Italian}
\end{document}
";

const XELATEX_CV: &str = r"\documentclass[11pt]{article}
\usepackage[margin=0.7in]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Heros}
\usepackage{fontawesome5}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\definecolor{accent}{HTML}{1F4E79}
\titleformat{\section}{\large\bfseries\color{accent}}{}{0em}{}[\titlerule]
\pagestyle{empty}
\begin{document}
{\Huge Zoë Ångström}\\[4pt]
\faEnvelope\ zoe@example.org \quad \faGithub\ zoe \quad \faMapMarker*\ Zürich
\section{Experience}
\begin{itemize}[leftmargin=*]
\item Built a café-ordering service — 40\% faster checkout
\end{itemize}
\end{document}
";

fn simple(body: &str) -> String {
    format!("\\documentclass{{article}}\n\\begin{{document}}\n{body}\n\\end{{document}}\n")
}

// ------------------------------------------------------------------ helpers
static BUILD_LOCK: Mutex<()> = Mutex::new(());

fn test_app() -> &'static App {
    static APP: OnceLock<App> = OnceLock::new();
    APP.get_or_init(|| {
        if std::env::var_os("DOCS_WORK").is_none() {
            let uid = unsafe { libc::getuid() };
            // SAFETY: set once, before any thread reads DOCS_WORK (sandbox::WORK_ROOT is read lazily after this)
            std::env::set_var("DOCS_WORK", format!("/tmp/llm-docs-test-{uid}"));
        }
        let work = PathBuf::from(std::env::var_os("DOCS_WORK").unwrap());
        let _ = std::fs::create_dir_all(&work);
        App::new("test-key".into(), work.join("docs-test.jsonl")).unwrap()
    })
}

/// POST /render through the real handler (auth, JSON parsing, sandboxed builds); asserts HTTP 200.
fn render(source: &str, kind: &str, formats: &[&str]) -> Value {
    let _g = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let app = test_app();
    assert!(sandbox::texlive_year().is_some(), "TeX Live is not installed (scripts/install_texlive.sh)");
    let body = json!({"kind": kind, "source": source, "formats": formats, "filename": "test"});
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    rt.block_on(async {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", HeaderValue::from_str(&format!("Bearer {}", app.api_key)).unwrap());
        // App lives for the whole test process; render() wants an Arc, so build a thin one sharing nothing mutable
        let arc = Arc::new(App::new(app.api_key.clone(), app.log.clone()).unwrap());
        let r = render_req(arc, headers, Body::from(serde_json::to_vec(&body).unwrap())).await;
        assert_eq!(r.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    })
}

async fn render_req(app: Arc<App>, headers: HeaderMap, body: Body) -> Response {
    super::render(app, headers, body).await.unwrap_or_else(|e| e)
}

fn latex(source: &str) -> Value {
    render(source, "latex", &["pdf", "tex"])
}

fn pdf_of(res: &Value) -> Vec<u8> {
    let pdfs: Vec<&Value> = res["outputs"].as_array().unwrap().iter().filter(|o| o["mime"] == "application/pdf").collect();
    assert!(res["ok"] == true, "expected a PDF, got error:\n{}", res["error"]);
    assert!(!pdfs.is_empty(), "no PDF in outputs");
    let data = base64::engine::general_purpose::STANDARD.decode(pdfs[0]["b64"].as_str().unwrap()).unwrap();
    assert!(data.starts_with(b"%PDF-") && data.len() > 3000, "not a real PDF ({} bytes)", data.len());
    data
}

/// Text of a PDF via poppler's pdftotext (empty if it is not installed, as in the Python suite).
fn pdf_text(data: &[u8]) -> String {
    use std::io::Write;
    let Ok(mut child) = std::process::Command::new("pdftotext")
        .args(["-layout", "-", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
    else {
        return String::new();
    };
    child.stdin.take().unwrap().write_all(data).unwrap();
    String::from_utf8_lossy(&child.wait_with_output().unwrap().stdout).into_owned()
}

fn failed(res: &Value) -> String {
    assert!(res["ok"] != true, "expected the build to fail");
    assert!(
        !res["outputs"].as_array().unwrap().iter().any(|o| o["mime"] == "application/pdf"),
        "failed build returned a PDF"
    );
    let err = res["error"].as_str().unwrap_or("").to_string();
    assert!(err.chars().count() < 2600, "error report too long ({} chars)", err.chars().count());
    err
}

fn has(text: &str, needles: &[&str]) {
    for n in needles {
        assert!(text.contains(n), "missing {n:?} in:\n{text}");
    }
}

// ------------------------------------------------------------------ tests: templates that must compile
#[test]
fn test_jake_resume_unmodified() {
    let res = latex(JAKE);
    let text = pdf_text(&pdf_of(&res));
    assert_eq!(res["engine"], "pdfLaTeX");
    if !text.is_empty() {
        has(&text, &["Jake Ryan", "Southwestern University", "Texas A&M University"]);
    }
}

#[test]
fn test_jake_resume_with_fontawesome_and_xcolor() {
    let res = latex(&jake_icons());
    pdf_of(&res);
    assert_eq!(res["engine"], "pdfLaTeX");
}

#[test]
fn test_moderncv() {
    pdf_of(&latex(MODERNCV));
}

#[test]
fn test_xelatex_cv_autodetected() {
    let res = latex(XELATEX_CV);
    pdf_of(&res);
    assert_eq!(res["engine"], "XeLaTeX");
    assert!(!pyx::truthy(&res["warning"]), "{}", res["warning"]);
}

#[test]
fn test_magic_comment_lualatex() {
    let res = latex(&format!("% !TEX program = lualatex\n{}", simple(r"Lua\TeX: \directlua{tex.print(6*7)}")));
    pdf_of(&res);
    assert_eq!(res["engine"], "LuaLaTeX");
}

#[test]
fn test_unicode_falls_back_to_xelatex() {
    let res = latex(&simple("Done ✓ — naïve café → résumé"));
    pdf_of(&res);
    assert_eq!(res["engine"], "XeLaTeX");
    has(res["warning"].as_str().unwrap_or(""), &["✓"]); // Latin Modern has no check mark: the model is told
}

#[test]
fn test_word_output_still_works() {
    let res = render(JAKE, "latex", &["pdf", "tex", "docx"]);
    let mut names: Vec<String> =
        res["outputs"].as_array().unwrap().iter().map(|o| o["name"].as_str().unwrap().to_string()).collect();
    names.sort();
    assert_eq!(names, vec!["test.docx", "test.pdf", "test.tex"]);
}

#[test]
fn test_markdown_pdf_unchanged() {
    let md = "# Report\n\nSome **bold**, *italic*, `code`, a [link](https://example.org) and math $e^{i\\pi}+1=0$.\n\n\
              | a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nprint('hi')\n```\n\n- café — naïve ✓\n";
    pdf_of(&render(md, "markdown", &["pdf"]));
}

// ------------------------------------------------------------------ tests: errors the model can fix
#[test]
fn test_error_custom_class() {
    let err = failed(&latex(&JAKE.replace("{article}", "{resume}")));
    has(&err, &["line 8", "resume", "article", "\\documentclass"]);
}

#[test]
fn test_error_typo_suggests_command() {
    let src = simple("Hello\n{\\footsizem small text}");
    let err = failed(&latex(&src));
    has(&err, &["line 4", "\\footsizem", "Did you mean \\footnotesize", ">>    4 |"]);
}

#[test]
fn test_error_color_without_xcolor() {
    let err = failed(&latex(&simple("{\\color{blue} blue}")));
    has(&err, &["line 3", "\\color", "\\usepackage{xcolor}"]);
}

#[test]
fn test_error_unclosed_brace_in_macro_argument() {
    // like the model's broken \resumeItem: the closing } is missing, so the argument runs to the end of file
    let src = JAKE.replacen(r"\resumeItem{Developed a REST API", r"\resumeItem{Developed a REST API {", 1);
    assert_ne!(src, JAKE);
    let err = failed(&latex(&src));
    has(&err, &["Brace check", "never closed", "Hint:"]);
    let bad_line = pyx::splitlines(&src).iter().position(|l| l.contains("Developed a REST API {")).unwrap() + 1;
    has(&err, &[&format!("line {bad_line}")]);
}

#[test]
fn test_error_too_many_closing_braces() {
    let err = failed(&latex(&simple("Text}} more")));
    has(&err, &["line 3", "Too many }'s", "no matching {"]);
}

#[test]
fn test_error_paragraph_ended_in_list_options() {
    let src = "\\documentclass{article}\n\\usepackage{enumitem}\n\\begin{document}\n\
               \\begin{itemize}[leftmargin=0.15in, label={]\n\n\\item one\n\\end{itemize}\n\\end{document}\n";
    let err = failed(&latex(src));
    has(&err, &["Hint:", "Brace", "line 4"]);
}

#[test]
fn test_error_missing_package_suggests_name() {
    let err = failed(&latex("\\documentclass{article}\n\\usepackage{hyperef}\n\\begin{document}x\\end{document}\n"));
    has(&err, &["line 2", "hyperref"]);
}

#[test]
fn test_jake_with_fontspec_compiles_with_xelatex() {
    // the LaTeX kernel (2025+) defines \pdfglyphtounicode/\pdfgentounicode for XeTeX too
    let src = JAKE.replace(r"\usepackage{latexsym}", "\\usepackage{latexsym}\n\\usepackage{fontspec}");
    let res = latex(&src);
    pdf_of(&res);
    assert_eq!(res["engine"], "XeLaTeX");
}

#[test]
fn test_sandbox_blocks_shell_escape_and_home() {
    let src = simple(
        "\\immediate\\write18{touch /work/pwned}\\IfFileExists{pwned}{SHELL}{noshell} \
         \\IfFileExists{/home}{HOME}{nohome} \\IfFileExists{/etc/passwd}{PASSWD}{nopasswd}",
    );
    let text = pdf_text(&pdf_of(&render(&src, "latex", &["pdf"])));
    if !text.is_empty() {
        has(&text, &["noshell", "nohome", "nopasswd"]);
    }
}

// ------------------------------------------------------------------ unit tests (pure helpers, no TeX run)
#[test]
fn unit_tests() {
    assert_eq!(latex::pick_engine(JAKE), "pdflatex");
    assert_eq!(latex::pick_engine(XELATEX_CV), "xelatex");
    assert_eq!(latex::pick_engine("% \\usepackage{fontspec}\n\\documentclass{article}"), "pdflatex"); // commented out
    assert_eq!(latex::pick_engine("%!TEX program = xelatex\n\\documentclass{article}"), "xelatex");
    assert_eq!(latex::pick_engine("\\documentclass{article}\\usepackage{luacode}"), "lualatex");
    assert_eq!(
        latex::fallback_engine(
            "pdflatex",
            "! LaTeX Error: Unicode character ✓ (U+2713)\n               not set up for use with LaTeX."
        )
        .as_deref(),
        Some("xelatex")
    );
    assert_eq!(latex::fallback_engine("pdflatex", "./main.tex:3: Undefined control sequence."), None);
    assert_eq!(latex::brace_problems("a {b\n c}\n d {e\n"), vec!["the { on line 3 is never closed:  d {e"]);
    assert_eq!(latex::brace_problems("x \\{ y \\} % {\n\\verb|{|\n"), Vec::<String>::new());
    assert!(latex::brace_problems("ok}\n")[0].starts_with("line 1 has a }"));
}

#[test]
fn safe_name_like_python() {
    assert_eq!(safe_name("My Report.PDF", "document"), "My Report");
    assert_eq!(safe_name("  ../../etc/passwd ", "document"), "etcpasswd");
    assert_eq!(safe_name("", "document"), "document");
    assert_eq!(safe_name("Zoë Ångström — CV.tex", "document"), "Zoë Ångström  CV");
}

#[test]
fn tex_errors_keeps_context() {
    let log = "a\nb\n! Undefined control sequence.\nl.3 \\foo\nc\nd\ne";
    assert_eq!(tex_errors(log, 3500), "b\n! Undefined control sequence.\nl.3 \\foo\nc\nd");
    assert_eq!(tex_errors("x\ny", 3500), "x\ny");
}
