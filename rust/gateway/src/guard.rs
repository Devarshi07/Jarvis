//! Client for the guard sidecar (gateway/guard_server.py), which keeps the Qwen3Guard model and the original
//! gateway/guard.py (single worker, keep-warm) in Python. `check()` behaves like `Guard.check`: any failure
//! to reach the sidecar is a Verdict("Error") (the gateway then fails closed per policy).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use crate::sanitize::PilOutcome;

#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub label: String,
    pub categories: Vec<String>,
    pub refusal: Option<bool>,
    pub seconds: f64,
}

impl Verdict {
    pub fn new(label: &str) -> Verdict {
        Verdict { label: label.into(), categories: vec![], refusal: None, seconds: 0.0 }
    }

    pub fn blocked_by(&self, blocklist: &[String]) -> Vec<String> {
        if self.label != "Unsafe" {
            return vec![];
        }
        self.categories.iter().filter(|c| blocklist.contains(c)).cloned().collect()
    }
}

pub struct GuardClient {
    url: String,
    http: reqwest::Client,
    /// Last /health probe succeeded (reported as /health "guard").
    pub up: AtomicBool,
}

impl GuardClient {
    pub fn new(url: &str) -> GuardClient {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(60))
            .build()
            .expect("http client");
        GuardClient { url: url.trim_end_matches('/').to_string(), http, up: AtomicBool::new(false) }
    }

    /// messages: [(role, content)], as Guard.check takes them.
    pub async fn check(&self, messages: &[(String, String)]) -> Verdict {
        let msgs: Vec<Value> = messages.iter().map(|(r, c)| json!({"role": r, "content": c})).collect();
        let res = self.http.post(format!("{}/check", self.url)).json(&json!({"messages": msgs})).send().await;
        let Ok(r) = res else { return Verdict::new("Error") };
        if !r.status().is_success() {
            return Verdict::new("Error");
        }
        let Ok(v) = r.json::<Value>().await else { return Verdict::new("Error") };
        Verdict {
            label: v.get("label").and_then(|x| x.as_str()).unwrap_or("Error").to_string(),
            categories: v
                .get("categories")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|c| c.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            refusal: v.get("refusal").and_then(|x| x.as_bool()),
            seconds: v.get("seconds").and_then(|x| x.as_f64()).unwrap_or(0.0),
        }
    }

    pub async fn probe(&self) -> bool {
        let ok = matches!(
            self.http.get(format!("{}/health", self.url)).timeout(Duration::from_secs(3)).send().await,
            Ok(r) if r.status().is_success()
        );
        self.up.store(ok, Ordering::Relaxed);
        ok
    }

    pub fn is_up(&self) -> bool {
        self.up.load(Ordering::Relaxed)
    }

    /// Pillow fallback for image formats the gateway does not decode itself. op "clean" runs
    /// sanitize._clean_image(url, limits); op "ocr" runs Image.open + ocr._to_data_url.
    pub async fn pil(&self, body: Value) -> PilOutcome {
        let res = self.http.post(format!("{}/image", self.url)).json(&body).send().await;
        let Ok(r) = res else { return PilOutcome::Rejected("unreadable image".into()) };
        let Ok(v) = r.json::<Value>().await else { return PilOutcome::Rejected("unreadable image".into()) };
        if let Some(u) = v.get("url").and_then(|x| x.as_str()) {
            PilOutcome::Url(u.to_string())
        } else if let Some(m) = v.get("rejected").and_then(|x| x.as_str()) {
            PilOutcome::Rejected(m.to_string())
        } else {
            PilOutcome::Internal(v.get("error").and_then(|x| x.as_str()).unwrap_or("PIL fallback failed").to_string())
        }
    }
}
