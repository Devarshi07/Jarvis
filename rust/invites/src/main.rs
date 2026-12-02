//! Invite-only sign-up for Open WebUI: drop-in Rust port of `services/invite_gateway/app.py`.
//!
//! Tailscale Funnel routes only these paths here (everything else goes straight to Open WebUI):
//!
//!   /join/<code>          invite link: validates the code, sets a short-lived signed cookie that
//!                         unlocks sign-up in this browser, redirects to the sign-up page
//!   /invites ...          admin page + JSON API to create / list / revoke invite links
//!                         (only for a logged-in Open WebUI admin)
//!   /api/config           proxied; `enable_signup` is true only for invited browsers
//!   /api/v1/auths/signup  proxied only with a valid invite cookie; each success consumes one use
//!
//! The HTTP contract (routes, status codes, bodies, headers, cookies, FastAPI's 404/405/trailing-
//! slash behaviour, uvicorn's --proxy-headers) and the cookie format (itsdangerous) are the
//! Python service's, byte for byte; see `parity/parity_test.py`.

mod pyjson;
mod signing;
mod store;
mod upstream;
mod web;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::Router;
use base64::Engine;
use rand::RngCore;
use serde_json::{json, Map, Value};

use store::{Db, PyVal};
use upstream::{Payload, Upstream};

const COOKIE: &str = "llm_invite";
const COOKIE_MAX_AGE: u64 = 3600; // an opened invite link unlocks sign-up for one hour in that browser

const PAGE: &str = include_str!("templates/page.html");
const ADMINS_ONLY: &str = include_str!("templates/admins_only.html");
const INVITES: &str = include_str!("templates/invites.html");

// ---------------------------------------------------------------- errors

/// What an endpoint raised: an `HTTPException` (FastAPI renders `{"detail": ...}`) or anything
/// else (Starlette's plain-text 500).
#[derive(Debug)]
pub enum Fail {
    Http(u16, String),
    Internal(String),
}

impl Fail {
    pub fn internal(msg: impl Into<String>) -> Fail {
        Fail::Internal(msg.into())
    }
    pub fn db(e: rusqlite::Error) -> Fail {
        Fail::Internal(format!("sqlite: {e}"))
    }
    fn http(status: u16) -> Fail {
        let detail = StatusCode::from_u16(status).ok().and_then(|s| s.canonical_reason()).unwrap_or("").to_string();
        Fail::Http(status, detail)
    }
    fn into_response(self) -> Response {
        match self {
            Fail::Http(status, detail) => json_response(status, &json!({ "detail": detail }), &[]),
            Fail::Internal(msg) => {
                tracing::error!("Exception in ASGI application: {msg}");
                let mut r = Response::new(Body::from("Internal Server Error"));
                *r.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
                let h = r.headers_mut();
                h.insert("content-length", HeaderValue::from_static("21"));
                h.insert("content-type", HeaderValue::from_static("text/plain; charset=utf-8"));
                r
            }
        }
    }
}

type Res = Result<Response, Fail>;

// ---------------------------------------------------------------- responses

fn status(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

/// Starlette `JSONResponse` (compact, `ensure_ascii=False`).
fn json_response(code: u16, v: &Value, extra: &[(&str, &str)]) -> Response {
    let body = pyjson::dumps(v, pyjson::Style::Compact);
    let mut b = Response::builder().status(status(code));
    for (k, v) in extra {
        b = b.header(*k, *v);
    }
    b.header("content-length", body.len())
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap_or_default()
}

/// `page(title, body, status)`.
fn page(title: &str, body: &str, code: u16) -> Response {
    let (head, rest) = PAGE.split_once("@@TITLE@@").unwrap_or((PAGE, ""));
    let (mid, tail) = rest.split_once("@@BODY@@").unwrap_or((rest, ""));
    let html = format!("{head}{}{mid}{body}{tail}", web::html_escape(title));
    Response::builder()
        .status(status(code))
        .header("content-length", html.len())
        .header("content-type", "text/html; charset=utf-8")
        .body(Body::from(html))
        .unwrap_or_default()
}

fn redirect(code: u16, location: &str) -> Response {
    Response::builder()
        .status(status(code))
        .header("content-length", "0")
        .header("location", HeaderValue::from_str(location).unwrap_or(HeaderValue::from_static("/")))
        .body(Body::empty())
        .unwrap_or_default()
}

// ---------------------------------------------------------------- request view

/// The request as the Python code sees it: decoded path, Latin-1 header values.
struct Ctx {
    method: Method,
    path: String,
    query: String,
    headers: Vec<(String, String)>,
    peer: SocketAddr,
}

impl Ctx {
    /// `request.headers.get(name)`: the first value.
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    fn cookie(&self, name: &str) -> Option<String> {
        let headers = self.headers.iter().filter(|(k, _)| k == "cookie").map(|(_, v)| v.as_str());
        web::parse_cookies(headers).into_iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    /// `forward_headers(request)`: a dict, so the last value of a repeated header wins.
    fn forward_headers(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for (k, v) in &self.headers {
            if upstream::HOP_HEADERS.contains(&k.as_str()) {
                continue;
            }
            match out.iter_mut().find(|(name, _)| name == k) {
                Some(slot) => slot.1 = v.clone(),
                None => out.push((k.clone(), v.clone())),
            }
        }
        out
    }
}

// ---------------------------------------------------------------- app

struct App {
    db: Db,
    up: Upstream,
    public_url: String,
    signer: signing::Serializer,
    trusted: web::TrustedHosts,
    server: SocketAddr,
}

fn now_secs() -> u64 {
    llm_common::now_f64() as u64
}

impl App {
    /// `cookie_code(request)`: the invite code carried by this browser's signed cookie, if still valid.
    fn cookie_code(&self, ctx: &Ctx) -> Result<Option<PyVal>, Fail> {
        let raw = match ctx.cookie(COOKIE) {
            Some(r) if !r.is_empty() => r,
            _ => return Ok(None),
        };
        let code = match self.signer.loads(raw.as_bytes(), COOKIE_MAX_AGE, now_secs()) {
            Ok(v) => PyVal::from_json(&v)?,
            Err(signing::LoadError::Bad) => return Ok(None),
            Err(signing::LoadError::Fatal) => return Err(Fail::internal("itsdangerous BadPayload")),
        };
        let row = self.db.get_invite(&code)?;
        Ok((store::invite_status(row.as_ref(), llm_common::now_f64())? == "active").then_some(code))
    }

    /// `admin_user(request)`: the Open WebUI user behind the request's token, if an admin.
    async fn admin_user(&self, ctx: &Ctx) -> Result<(Map<String, Value>, String), Fail> {
        let token = match ctx.cookie("token") {
            Some(t) if !t.is_empty() => t,
            _ => {
                let h = ctx.header("authorization").unwrap_or("");
                pyjson::py_strip(h.strip_prefix("Bearer ").unwrap_or(h)).to_string()
            }
        };
        if token.is_empty() {
            return Err(Fail::http(401));
        }
        let auth = vec![("authorization".to_string(), format!("Bearer {token}"))];
        let r = self.up.send(Method::GET, "/api/v1/auths/", &auth, Payload::None).await?;
        if r.status != 200 {
            return Err(Fail::http(403));
        }
        let user = match r.json() {
            Some(Value::Object(m)) => m,
            _ => return Err(Fail::internal("admin check: response is not a JSON object")),
        };
        if user.get("role") != Some(&Value::String("admin".into())) {
            return Err(Fail::http(403));
        }
        Ok((user, token))
    }

    /// `ensure_webui_signup(token)`.
    async fn ensure_webui_signup(&self, token: &str) -> Result<String, Fail> {
        let hdr = vec![("authorization".to_string(), format!("Bearer {token}"))];
        let r = self.up.send(Method::GET, "/api/v1/auths/admin/config", &hdr, Payload::None).await?;
        if r.status != 200 {
            return Ok(format!("could not read Open WebUI config ({})", r.status));
        }
        let mut cfg = match r.json() {
            Some(Value::Object(m)) => m,
            _ => return Err(Fail::internal("admin config: response is not a JSON object")),
        };
        if cfg.get("ENABLE_SIGNUP") == Some(&Value::Bool(true))
            && cfg.get("DEFAULT_USER_ROLE") == Some(&Value::String("user".into()))
        {
            return Ok("ok".into());
        }
        cfg.insert("ENABLE_SIGNUP".into(), Value::Bool(true));
        cfg.insert("DEFAULT_USER_ROLE".into(), Value::String("user".into()));
        let w = self.up.send(Method::POST, "/api/v1/auths/admin/config", &hdr, Payload::Json(Value::Object(cfg))).await?;
        Ok(if w.status == 200 {
            "enabled invite sign-ups in Open WebUI".into()
        } else {
            format!("could not update Open WebUI config ({})", w.status)
        })
    }

    // ------------------------------------------------------------ invite links

    fn join(&self, code: &str) -> Res {
        let row = self.db.get_invite(&PyVal::Str(code.to_string()))?;
        let st = store::invite_status(row.as_ref(), llm_common::now_f64())?;
        if st != "active" {
            let msg = match st {
                "unknown" => "This invite link isn't valid.",
                "revoked" => "This invite link was revoked.",
                "expired" => "This invite link has expired.",
                _ => "This invite link has already been used.",
            };
            let body = format!(
                "<h1>{msg}</h1>\n<p class=\"sub\">Ask the person who invited you for a new link.</p>\n<p><a href=\"/auth\">Already have an account? Sign in</a></p>"
            );
            return Ok(page("Invite not valid", &body, 410));
        }
        let token = self.signer.dumps(&Value::String(code.to_string()), now_secs());
        let mut resp = redirect(303, "/auth");
        let cookie = web::invite_set_cookie(COOKIE, &token, COOKIE_MAX_AGE);
        resp.headers_mut().append("set-cookie", HeaderValue::from_str(&cookie).map_err(|e| Fail::internal(e.to_string()))?);
        Ok(resp)
    }

    async fn config(&self, ctx: &Ctx) -> Res {
        let r = self.up.send(Method::GET, "/api/config", &ctx.forward_headers(), Payload::None).await?;
        let ct = r.header("content-type").unwrap_or_default();
        if r.status != 200 || !ct.windows(4).any(|w| w == b"json") {
            return upstream::passthrough(&r, None);
        }
        let mut data = match r.json() {
            Some(Value::Object(m)) => m,
            _ => return Err(Fail::internal("/api/config: response is not a JSON object")),
        };
        if let Some(Value::Object(features)) = data.get("features") {
            let mut features = features.clone();
            features.insert("enable_signup".into(), Value::Bool(self.cookie_code(ctx)?.is_some()));
            data.insert("features".into(), Value::Object(features));
        }
        let body = pyjson::dumps(&Value::Object(data), pyjson::Style::Default).into_bytes();
        upstream::passthrough(&r, Some(body))
    }

    async fn signup(&self, ctx: &Ctx, body: Bytes) -> Res {
        let Some(code) = self.cookie_code(ctx)? else {
            return Ok(json_response(403, &json!({"detail": "Sign-up is invite-only. Open your invite link first."}), &[]));
        };
        // Reserve one use atomically before creating the account (two people racing for a
        // single-use link can't both get in); give it back if Open WebUI rejects the sign-up.
        let n = self.db.execute(
            "UPDATE invites SET uses = uses + 1 WHERE code = ? AND revoked = 0 AND uses < max_uses \
             AND (expires_at IS NULL OR expires_at >= ?)",
            &[&code, &(now_secs() as i64)],
        )?;
        if n != 1 {
            return Ok(json_response(403, &json!({"detail": "This invite link is no longer valid."}), &[]));
        }
        let r = self.up.send(Method::POST, "/api/v1/auths/signup", &ctx.forward_headers(), Payload::Bytes(body.to_vec())).await?;
        let ok = r.status / 100 == 2;
        if ok {
            let form = match pyjson::loads_bytes(&body) {
                Some(Value::Object(m)) => m,
                Some(_) => return Err(Fail::internal("AttributeError: sign-up body is not a JSON object")),
                None => Map::new(),
            };
            let field = |k: &str| -> String {
                let s = form.get(k).map(pyjson::py_str).unwrap_or_default();
                s.chars().take(200).collect()
            };
            self.db.execute(
                "INSERT INTO redemptions VALUES (?, ?, ?, ?)",
                &[&code, &field("email"), &field("name"), &(now_secs() as i64)],
            )?;
        } else {
            self.db.execute("UPDATE invites SET uses = uses - 1 WHERE code = ? AND uses > 0", &[&code])?;
        }
        let mut resp = upstream::passthrough(&r, None)?;
        if ok {
            let del = web::delete_cookie(COOKIE, chrono::Utc::now());
            resp.headers_mut().append("set-cookie", HeaderValue::from_str(&del).map_err(|e| Fail::internal(e.to_string()))?);
        }
        Ok(resp)
    }

    // ------------------------------------------------------------ admin

    async fn invites_page(&self, ctx: &Ctx) -> Res {
        let (user, token) = match self.admin_user(ctx).await {
            Ok(u) => u,
            Err(Fail::Http(code, _)) => return Ok(page("Invites", ADMINS_ONLY, code)),
            Err(e) => return Err(e),
        };
        let note = self.ensure_webui_signup(&token).await?;
        let warn = if note == "ok" { String::new() } else { format!("<p class=\"sub\">{}</p>", web::html_escape(&note)) };
        let name = match user.get("name") {
            None => "admin".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(_) => return Err(Fail::internal("AttributeError: user name is not a str")),
        };
        let (a, rest) = INVITES.split_once("@@NAME@@").unwrap_or((INVITES, ""));
        let (b, c) = rest.split_once("@@WARN@@").unwrap_or((rest, ""));
        let body = format!("{a}{}{b}{warn}{c}", web::html_escape(&name));
        Ok(page("Invites", &body, 200))
    }

    fn require_xhr(ctx: &Ctx) -> Result<(), Fail> {
        // blocks cross-site form posts
        if ctx.header("x-requested-with") != Some("invites") {
            return Err(Fail::Http(400, "missing header".into()));
        }
        Ok(())
    }

    async fn api_list(&self, ctx: &Ctx) -> Res {
        self.admin_user(ctx).await?;
        Self::require_xhr(ctx)?;
        let rows = self.db.list_invites()?;
        let mut joined: Vec<(String, Vec<Value>)> = Vec::new();
        for r in self.db.list_redemptions()? {
            let key = store::get(&r, "code")?.key();
            let entry = json!({
                "email": store::get(&r, "email")?.to_json()?,
                "name": store::get(&r, "name")?.to_json()?,
                "used_at": store::get(&r, "used_at")?.to_json()?,
            });
            match joined.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1.push(entry),
                None => joined.push((key, vec![entry])),
            }
        }
        let now = llm_common::now_f64();
        let mut invites = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut m = Map::new();
            for (k, v) in row {
                m.insert(k.clone(), v.to_json()?);
            }
            let code = store::get(row, "code")?;
            m.insert("status".into(), Value::String(store::invite_status(Some(row), now)?.into()));
            m.insert("url".into(), Value::String(format!("{}/join/{}", self.public_url, code.py_str())));
            let key = code.key();
            let j = joined.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()).unwrap_or_default();
            m.insert("joined".into(), Value::Array(j));
            invites.push(Value::Object(m));
        }
        Ok(json_response(200, &json!({ "invites": invites }), &[]))
    }

    async fn api_create(&self, ctx: &Ctx, body: Bytes) -> Res {
        let (user, _) = self.admin_user(ctx).await?;
        Self::require_xhr(ctx)?;
        let body = match pyjson::loads_bytes(&body) {
            Some(Value::Object(m)) => m,
            _ => return Err(Fail::internal("request.json(): not a JSON object")),
        };
        let int_or = |k: &str, default: i128| -> Result<pyjson::PyInt, Fail> {
            match body.get(k) {
                Some(v) if pyjson::truthy(v) => pyjson::py_int(v).ok_or_else(|| Fail::internal(format!("int({k}) failed"))),
                _ => Ok(pyjson::PyInt::Small(default)),
            }
        };
        let max_uses = int_or("max_uses", 1)?;
        let days = int_or("days", 7)?;
        let (Some(max_uses), Some(days)) = (max_uses.in_range(1, 100), days.in_range(1, 365)) else {
            return Err(Fail::Http(400, "uses must be 1-100 and days 1-365".into()));
        };
        let mut raw = [0u8; 16];
        rand::rngs::OsRng.fill_bytes(&mut raw);
        let code = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw);
        let now = now_secs() as i64;
        let note: String = pyjson::py_str(body.get("note").unwrap_or(&Value::String(String::new()))).chars().take(80).collect();
        let created_by = PyVal::from_json(user.get("email").unwrap_or(&Value::String(String::new())))?;
        self.db.execute(
            "INSERT INTO invites (code, note, created_by, created_at, expires_at, max_uses) VALUES (?, ?, ?, ?, ?, ?)",
            &[&code, &note, &created_by, &now, &(now + days as i64 * 86400), &(max_uses as i64)],
        )?;
        Ok(json_response(200, &json!({"code": code, "url": format!("{}/join/{}", self.public_url, code)}), &[]))
    }

    async fn api_revoke(&self, ctx: &Ctx, body: Bytes) -> Res {
        self.admin_user(ctx).await?;
        Self::require_xhr(ctx)?;
        let code = match pyjson::loads_bytes(&body) {
            Some(Value::Object(m)) => pyjson::py_str(m.get("code").unwrap_or(&Value::String(String::new()))),
            _ => return Err(Fail::internal("request.json(): not a JSON object")),
        };
        self.db.execute("UPDATE invites SET revoked = 1 WHERE code = ?", &[&code])?;
        Ok(json_response(200, &json!({"ok": true}), &[]))
    }
}

// ---------------------------------------------------------------- routing (Starlette semantics)

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Join,
    Config,
    Signup,
    Invites,
    List,
    Create,
    Revoke,
    Health,
}

const LITERAL_ROUTES: &[(&str, Route, &str)] = &[
    ("/api/config", Route::Config, "GET"),
    ("/api/v1/auths/signup", Route::Signup, "POST"),
    ("/invites", Route::Invites, "GET"),
    ("/invites/api/list", Route::List, "GET"),
    ("/invites/api/create", Route::Create, "POST"),
    ("/invites/api/revoke", Route::Revoke, "POST"),
    ("/invites/health", Route::Health, "GET"),
];

/// Starlette's compiled route regexes (`^/join/(?P<code>[^/]+)$`, `^/invites$`, ...) matched with
/// `re.match`, where `$` also matches before a trailing newline.
fn match_route(path: &str) -> Option<(Route, &'static str, Option<String>)> {
    if let Some(code) = path.strip_prefix("/join/") {
        if !code.is_empty() && !code.contains('/') {
            return Some((Route::Join, "GET", Some(code.to_string())));
        }
    }
    LITERAL_ROUTES
        .iter()
        .find(|(lit, _, _)| path == *lit || path.strip_suffix('\n') == Some(*lit))
        .map(|(_, r, m)| (*r, *m, None))
}

async fn dispatch(State(app): State<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let ctx = Ctx {
        method: parts.method.clone(),
        path: web::decode_path(parts.uri.path()),
        query: parts.uri.query().unwrap_or("").to_string(),
        headers: parts.headers.iter().map(|(k, v)| (k.as_str().to_string(), web::latin1(v.as_bytes()))).collect(),
        peer,
    };
    match handle(&app, &ctx, body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

async fn read_body(body: Body) -> Result<Bytes, Fail> {
    axum::body::to_bytes(body, usize::MAX).await.map_err(|e| Fail::internal(format!("reading body: {e}")))
}

async fn handle(app: &App, ctx: &Ctx, body: Body) -> Res {
    match match_route(&ctx.path) {
        Some((route, method, code)) if ctx.method.as_str() == method => match route {
            Route::Join => app.join(code.as_deref().unwrap_or_default()),
            Route::Config => app.config(ctx).await,
            Route::Signup => app.signup(ctx, read_body(body).await?).await,
            Route::Invites => app.invites_page(ctx).await,
            Route::List => app.api_list(ctx).await,
            Route::Create => app.api_create(ctx, read_body(body).await?).await,
            Route::Revoke => app.api_revoke(ctx, read_body(body).await?).await,
            Route::Health => Ok(json_response(200, &json!({"ok": true}), &[])),
        },
        Some((_, method, _)) => Ok(json_response(405, &json!({"detail": "Method Not Allowed"}), &[("allow", method)])),
        None => {
            if ctx.path != "/" {
                let other = match ctx.path.strip_suffix('/') {
                    Some(_) => ctx.path.trim_end_matches('/').to_string(),
                    None => format!("{}/", ctx.path),
                };
                if match_route(&other).is_some() {
                    let last = |name: &str| ctx.headers.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
                    let scheme = web::effective_scheme(&app.trusted, ctx.peer.ip(), last("x-forwarded-proto"));
                    let loc = web::redirect_location(&scheme, ctx.header("host"), app.server, &other, &ctx.query);
                    return Ok(redirect(307, &loc));
                }
            }
            Err(Fail::http(404))
        }
    }
}

// ---------------------------------------------------------------- main

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    llm_common::init_tracing();
    let root = llm_common::root();
    let db_path = root.join("webui-data").join("invites.db");
    let webui = llm_common::env_or("OPENWEBUI_URL", "http://127.0.0.1:8080");
    let public_url = llm_common::env_or("PUBLIC_URL", "https://your-host.ts.net").trim_end_matches('/').to_string();
    let secret = llm_common::env_req("WEBUI_SECRET_KEY")?;
    let db = Db::init(&db_path)?;
    let listener = llm_common::listener("127.0.0.1:8090").await?;
    let server = listener.local_addr()?;
    let app = Arc::new(App {
        db,
        up: Upstream::new(&webui)?,
        public_url,
        signer: signing::Serializer::new(&secret, "llm-invite-v1"),
        trusted: web::TrustedHosts::parse(&llm_common::env_or("FORWARDED_ALLOW_IPS", "127.0.0.1,::1")),
        server,
    });
    let router = Router::new().fallback(dispatch).with_state(app);
    llm_common::serve(router, listener, Duration::from_secs(30)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_like_starlette() {
        assert_eq!(match_route("/join/abc").map(|r| r.0), Some(Route::Join));
        assert_eq!(match_route("/join/abc").and_then(|r| r.2), Some("abc".to_string()));
        assert_eq!(match_route("/join/a\n").and_then(|r| r.2), Some("a\n".to_string()));
        assert!(match_route("/join/").is_none());
        assert!(match_route("/join/a/b").is_none());
        assert_eq!(match_route("/invites\n").map(|r| r.0), Some(Route::Invites));
        assert!(match_route("/invites\n\n").is_none());
        assert!(match_route("/invites/").is_none());
        assert_eq!(match_route("/invites/api/create").map(|r| r.1), Some("POST"));
    }
}
