//! Shared plumbing for the Rust ports of the LLM services (invites, apikeys, docs, gateway).
//!
//! Each service keeps the exact HTTP contract of the Python service it replaces; this crate only holds
//! the bits every one of them needs: env loading, the listening socket (systemd socket activation or a
//! plain bind), graceful shutdown, and the append-only JSONL logs under logs/.

use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;

/// Project root: $LLM_ROOT, else ~/llm-inference (same rule as the scripts/*.sh launchers).
pub fn root() -> PathBuf {
    std::env::var_os("LLM_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("llm-inference"))
}

/// Required env var, with a readable error.
pub fn env_req(name: &str) -> anyhow::Result<String> {
    std::env::var(name).with_context(|| format!("environment variable {name} is not set"))
}

pub fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

pub fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_target(false)
        .try_init();
}

/// The listening socket. Under systemd socket activation (LISTEN_FDS >= 1) it takes fd 3, so the port
/// stays open across restarts; otherwise it binds `$BIND_ADDR` or `default_addr`.
pub async fn listener(default_addr: &str) -> anyhow::Result<tokio::net::TcpListener> {
    let mut fds = listenfd::ListenFd::from_env();
    if let Some(std_listener) = fds.take_tcp_listener(0)? {
        std_listener.set_nonblocking(true)?;
        tracing::info!("listening on systemd socket {:?}", std_listener.local_addr()?);
        return Ok(tokio::net::TcpListener::from_std(std_listener)?);
    }
    let addr: SocketAddr = env_or("BIND_ADDR", default_addr).parse().context("bad BIND_ADDR")?;
    let l = tokio::net::TcpListener::bind(addr).await.with_context(|| format!("bind {addr}"))?;
    tracing::info!("listening on {addr}");
    Ok(l)
}

/// Serve `app` until SIGTERM/SIGINT, then give in-flight requests up to `grace` to finish
/// (uvicorn's --timeout-graceful-shutdown).
pub async fn serve(app: axum::Router, listener: tokio::net::TcpListener, grace: Duration) -> anyhow::Result<()> {
    let (tx, rx) = tokio::sync::watch::channel(false);
    let server = axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            let _ = tx.send(true);
        });
    let mut rx2 = rx.clone();
    tokio::select! {
        r = server => { r?; }
        _ = async move {
            let _ = rx2.wait_for(|v| *v).await;
            tokio::time::sleep(grace).await;
        } => { tracing::warn!("graceful shutdown timed out after {grace:?}"); }
    }
    Ok(())
}

async fn shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
    tokio::select! {
        _ = term.recv() => {},
        _ = tokio::signal::ctrl_c() => {},
    }
    tracing::info!("shutting down");
}

/// Append one JSON object as a line to a log file (creating parent dirs). Errors are swallowed, as in
/// the Python services: logging must never break a request.
pub fn append_jsonl(path: &Path, value: &serde_json::Value) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{}", serde_json::to_string(value).unwrap_or_default());
    }
}

/// Seconds since the epoch as f64 (Python's time.time()).
pub fn now_f64() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Local time as "%Y-%m-%dT%H:%M:%S%z" (Python's time.strftime with that format).
pub fn local_ts() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%z").to_string()
}
