//! Upstreams: the primary (vLLM on the GPU) and the standby (CPU stand-in), with health, in-flight counts
//! and speed stats (app.py `Upstream`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use llm_common::now_f64;
use serde_json::{json, Value};

use crate::py;

pub struct Stats {
    pub since: f64,
    pub requests: i64,
    pub errors: i64,
    pub ttft: VecDeque<f64>,
    pub tps: VecDeque<f64>,
    pub last_error: Option<String>,
}

impl Stats {
    fn new() -> Stats {
        Stats { since: now_f64(), requests: 0, errors: 0, ttft: VecDeque::new(), tps: VecDeque::new(), last_error: None }
    }
}

fn push_capped(q: &mut VecDeque<f64>, v: f64) {
    if q.len() == 500 {
        q.pop_front();
    }
    q.push_back(v);
}

pub struct Upstream {
    pub name: &'static str,
    pub url: String,
    key: String,
    http: reqwest::Client,
    pub healthy: AtomicBool,
    pub changed: Mutex<f64>,
    pub inflight: AtomicI64,
    pub last_request: Mutex<f64>,
    pub stats: Mutex<Stats>,
}

impl Upstream {
    pub fn new(name: &'static str, url: &str, key: &str) -> Upstream {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .pool_idle_timeout(Duration::from_secs(5)) // httpx keep-alive expiry
            .redirect(reqwest::redirect::Policy::none()) // httpx does not follow redirects
            .build()
            .expect("http client");
        Upstream {
            name,
            url: url.trim_end_matches('/').to_string(),
            key: key.to_string(),
            http,
            healthy: AtomicBool::new(false),
            changed: Mutex::new(now_f64()),
            inflight: AtomicI64::new(0),
            last_request: Mutex::new(0.0),
            stats: Mutex::new(Stats::new()),
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed)
    }

    pub fn get(&self, path: &str, timeout: Option<Duration>) -> reqwest::RequestBuilder {
        let rb = self.http.get(format!("{}{path}", self.url)).bearer_auth(&self.key);
        match timeout {
            Some(t) => rb.timeout(t),
            None => rb,
        }
    }

    /// POST with an httpx-style JSON body (compact separators, UTF-8, no ASCII escaping).
    pub fn post_json_builder(&self, path: &str, body: &Value) -> reqwest::RequestBuilder {
        self.http
            .post(format!("{}{path}", self.url))
            .bearer_auth(&self.key)
            .header("content-type", "application/json")
            .body(py::dumps(body, py::Style::Compact))
    }

    pub async fn post_json(&self, path: &str, body: &Value, timeout: Option<Duration>) -> reqwest::Result<reqwest::Response> {
        let rb = self.post_json_builder(path, body);
        match timeout {
            Some(t) => rb.timeout(t).send().await,
            None => rb.send().await,
        }
    }

    pub fn begin(&self) {
        self.inflight.fetch_add(1, Ordering::SeqCst);
        *self.last_request.lock().unwrap() = now_f64();
    }

    pub fn end(&self) {
        self.inflight.fetch_sub(1, Ordering::SeqCst);
    }

    pub fn reset_stats(&self) {
        *self.stats.lock().unwrap() = Stats::new();
    }

    pub fn record(&self, ok: bool, ttft: Option<f64>, tokens: Option<&Value>, secs: Option<f64>, err: Option<String>) {
        let mut st = self.stats.lock().unwrap();
        st.requests += 1;
        if !ok {
            st.errors += 1;
            st.last_error = Some(py::head(&err.unwrap_or_default(), 300).to_string());
        }
        if let Some(t) = ttft {
            push_capped(&mut st.ttft, t);
        }
        // if tokens and secs and ttft is not None and secs - ttft > 0.2 and tokens >= 16
        let tok = tokens.filter(|v| py::truthy(Some(v))).and_then(|v| v.as_f64());
        if let (Some(tok), Some(secs), Some(t)) = (tok, secs.filter(|s| *s != 0.0), ttft) {
            if secs - t > 0.2 && tok >= 16.0 {
                push_capped(&mut st.tps, tok / (secs - t));
            }
        }
    }

    pub fn summary(&self) -> Value {
        fn med(xs: &VecDeque<f64>) -> Value {
            let mut v: Vec<f64> = xs.iter().copied().collect();
            if v.is_empty() {
                return Value::Null;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            json!(py::round_to(v[v.len() / 2], 3))
        }
        let now = now_f64();
        let st = self.stats.lock().unwrap();
        let last = *self.last_request.lock().unwrap();
        json!({"url": self.url, "healthy": self.is_healthy(), "for_s": py::round_int(now - *self.changed.lock().unwrap()),
               "inflight": self.inflight.load(Ordering::SeqCst),
               "last_request_s_ago": if last != 0.0 { json!(py::round_int(now - last)) } else { Value::Null },
               "since_s": py::round_int(now - st.since), "requests": st.requests, "errors": st.errors,
               "ttft_p50": med(&st.ttft), "tps_p50": med(&st.tps), "last_error": st.last_error})
    }

    /// One health probe (GET /health, 3 s). Returns Some(new state) when it flipped.
    pub async fn probe(&self) -> Option<bool> {
        let ok = matches!(self.get("/health", Some(Duration::from_secs(3))).send().await, Ok(r) if r.status() == 200);
        if ok != self.is_healthy() {
            self.healthy.store(ok, Ordering::Relaxed);
            *self.changed.lock().unwrap() = now_f64();
            return Some(ok);
        }
        None
    }
}
