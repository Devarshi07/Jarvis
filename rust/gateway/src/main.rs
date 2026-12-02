//! llm-gateway: the guardrail gateway (Rust port of gateway/app.py). Open WebUI and the API-key service ->
//! this (127.0.0.1:8001, systemd socket llm-gateway.socket) -> vLLM (127.0.0.1:8000) or the CPU stand-in
//! (127.0.0.1:8010). The guard model runs in the Python sidecar gateway/guard_server.py ($GUARD_URL).

mod app;
mod docx;
mod guard;
mod html;
mod html5_entities;
mod imaging;
mod ocr;
mod pdfium;
mod policy;
mod py;
mod sanitize;
mod upstream;

use std::time::Duration;

use anyhow::Context;
use llm_common::{env_or, env_req, root};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    llm_common::init_tracing();
    let root = root();
    let policy_path = root.join("gateway/policy.toml");
    let policy = policy::Policy::parse(
        &std::fs::read_to_string(&policy_path).with_context(|| format!("reading {}", policy_path.display()))?,
    )?;
    let guard_url = policy.moderation_enabled.then(|| env_or("GUARD_URL", "http://127.0.0.1:8005"));
    let cfg = app::Config {
        root: root.clone(),
        gateway_key: env_req("GATEWAY_API_KEY")?,
        vllm_key: env_req("VLLM_API_KEY")?,
        vllm_url: env_or("VLLM_URL", "http://127.0.0.1:8000"),
        standby_url: env_or("STANDBY_URL", "http://127.0.0.1:8010"),
        admin_key: env_or("GATEWAY_ADMIN_KEY", ""),
        mode_file: std::env::var_os("GATEWAY_MODE_FILE").map(Into::into).unwrap_or_else(|| root.join("logs/gateway_mode.json")),
        guard_url,
        policy,
    };
    if std::env::args().any(|a| a == "--check") {
        // preflight for scripts/rollout.py: config + policy parse, PDFium loads; exits without serving
        pdfium::preload().map_err(|e| anyhow::anyhow!("PDFium: {e}"))?;
        println!("ok: policy {} parsed, PDFium {} loaded, guard sidecar {}", policy_path.display(),
                 pdfium::library_path().display(), cfg.guard_url.as_deref().unwrap_or("disabled"));
        return Ok(());
    }
    if let Err(e) = pdfium::preload() {
        tracing::error!("PDF support unavailable: {e} (set PDFIUM_LIB); PDFs will get HTTP 500");
    }
    let app = app::App::new(cfg);
    tokio::spawn(app.clone().health_loop());
    let listener = llm_common::listener("127.0.0.1:8001").await?;
    llm_common::serve(app::router(app), listener, Duration::from_secs(120)).await
}
