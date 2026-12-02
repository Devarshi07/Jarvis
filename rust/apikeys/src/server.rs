//! Named API keys for the private LLM (127.0.0.1:8002). Tailscale Funnel routes /v1 and /keys here.
//! Port of services/api_keys/app.py (FastAPI under `uvicorn --proxy-headers`), same HTTP contract:
//!
//!   /v1/models, /v1/chat/completions   OpenAI-compatible API. Checks an llm_… key, then forwards to the
//!                                      guardrail gateway (127.0.0.1:8001) as the key's owner.
//!   /keys                              page where signed-in Open WebUI users manage their keys
//!   /keys/api/*                        JSON behind that page (Open WebUI session cookie + same-origin header)
//!   /static/loader.js                  Open WebUI customization hook, served from services/api_keys/static
//!
//! Routing reproduces Starlette's rules (first full match wins, a path-only match gives 405 with Allow,
//! otherwise a 307 to the slash-toggled path if that would match, else 404 {"detail":"Not Found"}),
//! including matching on the percent-decoded path. The client address is uvicorn's --proxy-headers rule.

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::Router;
use futures::StreamExt;

use crate::py::{self, PyStr, PyVal, Style};
use crate::store::{self, Created, Store};

const MAX_BODY: u64 = 40_000_000; // same as the gateway's max_request_bytes
const ROLE_TTL: Duration = Duration::from_secs(15); // seconds a user's Open WebUI role is cached
const FAIL_WINDOW: Duration = Duration::from_secs(300);
const FAIL_LIMIT: usize = 30;

const PAGE_SHELL: &str = include_str!("page_shell.html");
const PAGE_BODY: &str = include_str!("page_body.html");
const CSP: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'";

/// Anything that would surface as an unhandled exception in the Python app (-> plain 500).
#[derive(Debug)]
struct Fail(String);

impl<E: std::fmt::Display> From<E> for Fail {
    fn from(e: E) -> Self {
        Fail(e.to_string())
    }
}

type HResult = Result<Response, Fail>;

pub struct App {
    store: Store,
    gateway: String,
    gateway_key: String,
    webui: String,
    public_url: String,
    log_path: PathBuf,
    loader_js: Bytes,
    gw: reqwest::Client,
    webui_client: reqwest::Client,
    trusted: TrustedHosts,
    local_addr: SocketAddr,
    roles: Mutex<HashMap<String, (PyVal, Instant)>>,
    fails: Mutex<HashMap<String, VecDeque<Instant>>>,
}

// ------------------------------------------------------------------------------------------ startup
pub async fn run() -> anyhow::Result<()> {
    llm_common::init_tracing();
    let gateway = llm_common::env_or("GATEWAY_URL", "http://127.0.0.1:8001");
    let gateway_key = llm_common::env_req("GATEWAY_API_KEY")?;
    let webui = llm_common::env_or("OPENWEBUI_URL", "http://127.0.0.1:8080");
    let public_url = llm_common::env_or("PUBLIC_URL", "https://your-host.ts.net").trim_end_matches('/').to_string();
    let root = llm_common::root();
    let log_path = root.join("logs").join("apikeys.jsonl");
    // Read once at startup like the Python app; text-mode read => universal newlines.
    let loader_path = root.join("services").join("api_keys").join("static").join("loader.js");
    let loader = std::fs::read(&loader_path).map_err(|e| anyhow::anyhow!("{}: {e}", loader_path.display()))?;
    let loader = String::from_utf8(loader)?.replace("\r\n", "\n").replace('\r', "\n");
    let store = Store::from_env()?;
    store.init()?;
    // httpx.Timeout(10, read=900, write=60, pool=30) for the gateway, 10 s for Open WebUI
    let gw = http_client(Duration::from_secs(900))?;
    let webui_client = http_client(Duration::from_secs(10))?;
    let listener = llm_common::listener("127.0.0.1:8002").await?;
    let local_addr = listener.local_addr()?;
    let app = Arc::new(App {
        store,
        gateway,
        gateway_key,
        webui,
        public_url,
        log_path,
        loader_js: Bytes::from(loader),
        gw,
        webui_client,
        trusted: TrustedHosts::new(&llm_common::env_or("FORWARDED_ALLOW_IPS", "127.0.0.1,::1")),
        local_addr,
        roles: Mutex::new(HashMap::new()),
        fails: Mutex::new(HashMap::new()),
    });
    let router = Router::new().fallback(handle).with_state(app);
    llm_common::serve(router, listener, Duration::from_secs(120)).await
}

/// Connect timeout 10 s, the given per-read timeout, httpx's keep-alive pool (20 idle, 5 s expiry), and
/// no transparent decompression (the stream is relayed raw, like httpx's aiter_raw()).
fn http_client(read: Duration) -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(read)
        .pool_idle_timeout(Duration::from_secs(5))
        .pool_max_idle_per_host(20)
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .no_zstd()
        .build()
}

/// httpx `base_url` joining: the base path gets a trailing slash, then the relative path is appended.
fn join_url(base: &str, rel: &str) -> String {
    let (head, query) = match base.split_once('?') {
        Some((h, q)) => (h, Some(q)),
        None => (base, None),
    };
    let scheme_end = head.find("://").map(|i| i + 3).unwrap_or(0);
    let mut s = head.to_string();
    if !head[scheme_end..].contains('/') || !s.ends_with('/') {
        s.push('/');
    }
    s.push_str(rel.trim_start_matches('/'));
    if let Some(q) = query {
        s.push('?');
        s.push_str(q);
    }
    s
}

// ------------------------------------------------------------------------------------------ helpers
fn header_str(h: &HeaderMap, name: &str) -> Option<String> {
    h.get(name).map(|v| py::latin1(v.as_bytes()))
}

fn build(status: u16, headers: &[(&str, &str)], content_type: Option<&[u8]>, body: Body) -> HResult {
    let mut r = Response::new(body);
    *r.status_mut() = StatusCode::from_u16(status)?;
    let h = r.headers_mut();
    for (k, v) in headers {
        h.append(HeaderName::from_bytes(k.as_bytes())?, HeaderValue::from_bytes(v.as_bytes())?);
    }
    if let Some(ct) = content_type {
        h.insert(header::CONTENT_TYPE, HeaderValue::from_bytes(ct)?);
    }
    Ok(r)
}

/// Starlette appends "; charset=utf-8" to text/* media types that don't name a charset.
fn media_type(ct: &[u8]) -> Vec<u8> {
    let mut v = ct.to_vec();
    let lower = py::latin1(ct).to_lowercase();
    if lower.starts_with("text/") && !lower.contains("charset=") {
        v.extend_from_slice(b"; charset=utf-8");
    }
    v
}

fn json_response(status: u16, v: &PyVal, headers: &[(&str, &str)]) -> HResult {
    let body = py::json_dumps(v, Style::Response)?;
    build(status, headers, Some(b"application/json".as_slice()), Body::from(body))
}

fn oai_error(status: u16, message: &str, code: &str) -> HResult {
    let v = PyVal::dict(vec![(
        "error",
        PyVal::dict(vec![
            ("message", PyVal::str(message)),
            ("type", PyVal::str("invalid_request_error")),
            ("code", PyVal::str(code)),
        ]),
    )]);
    let headers: &[(&str, &str)] = if status == 401 { &[("www-authenticate", "Bearer")] } else { &[] };
    json_response(status, &v, headers)
}

/// FastAPI's handler for HTTPException: {"detail": ...}.
fn detail(status: u16, msg: &str, headers: &[(&str, &str)]) -> HResult {
    json_response(status, &PyVal::dict(vec![("detail", PyVal::str(msg))]), headers)
}

fn no_store(v: &PyVal) -> HResult {
    json_response(200, v, &[("cache-control", "no-store")])
}

fn internal_error() -> Response {
    let mut r = Response::new(Body::from("Internal Server Error"));
    *r.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; charset=utf-8"));
    r
}

impl App {
    fn log(&self, mut items: Vec<(&str, PyVal)>) {
        items.push(("ts", PyVal::str(llm_common::local_ts())));
        let Ok(line) = py::json_dumps(&PyVal::dict(items), Style::Log) else { return };
        use std::io::Write;
        // Like Python's LOG.open("a"): creates the file, not the logs/ directory; errors are ignored.
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(&self.log_path) {
            let _ = f.write_all(format!("{line}\n").as_bytes());
        }
    }

    async fn blocking<T: Send + 'static>(
        self: &Arc<Self>,
        f: impl FnOnce(&Store) -> store::Result<T> + Send + 'static,
    ) -> Result<T, Fail> {
        let app = self.clone();
        Ok(tokio::task::spawn_blocking(move || f(&app.store)).await??)
    }
}

// ------------------------------------------------------------------------------------------ client address
/// uvicorn's ProxyHeadersMiddleware trust list (FORWARDED_ALLOW_IPS, default "127.0.0.1,::1").
struct TrustedHosts {
    always: bool,
    literals: HashSet<String>,
    hosts: HashSet<IpAddr>,
    nets: Vec<(IpAddr, u8)>,
}

fn parse_net(s: &str) -> Option<(IpAddr, u8)> {
    let (a, p) = s.split_once('/')?;
    let ip: IpAddr = a.parse().ok()?;
    let max = if ip.is_ipv4() { 32 } else { 128 };
    let p: u8 = p.parse().ok().filter(|p| *p <= max)?;
    // ip_network(strict=True) refuses host bits
    (masked(ip, p) == ip).then_some((ip, p))
}

fn masked(ip: IpAddr, p: u8) -> IpAddr {
    match ip {
        IpAddr::V4(v) => {
            let m = if p == 0 { 0 } else { u32::MAX << (32 - p) };
            IpAddr::V4((u32::from(v) & m).into())
        }
        IpAddr::V6(v) => {
            let m = if p == 0 { 0 } else { u128::MAX << (128 - p) };
            IpAddr::V6((u128::from(v) & m).into())
        }
    }
}

impl TrustedHosts {
    fn new(spec: &str) -> Self {
        let mut t = TrustedHosts { always: spec == "*", literals: HashSet::new(), hosts: HashSet::new(), nets: Vec::new() };
        if !t.always {
            for host in spec.split(',').map(py::strip) {
                if host.contains('/') {
                    match parse_net(host) {
                        Some(n) => t.nets.push(n),
                        None => {
                            t.literals.insert(host.to_string());
                        }
                    }
                } else {
                    match host.parse::<IpAddr>() {
                        Ok(ip) => {
                            t.hosts.insert(ip);
                        }
                        Err(_) => {
                            t.literals.insert(host.to_string());
                        }
                    }
                }
            }
        }
        t
    }

    fn contains(&self, host: &str) -> bool {
        if self.always {
            return true;
        }
        if host.is_empty() {
            return false;
        }
        match host.parse::<IpAddr>() {
            Ok(ip) => {
                self.hosts.contains(&ip)
                    || self.nets.iter().any(|(n, p)| n.is_ipv4() == ip.is_ipv4() && masked(ip, *p) == *n)
            }
            Err(_) => self.literals.contains(host),
        }
    }

    /// The first untrusted host from the right of X-Forwarded-For.
    fn client_from_xff(&self, xff: &str) -> String {
        let hosts: Vec<&str> = xff.split(',').map(py::strip).collect();
        if self.always {
            return parse_host_port(hosts[0]);
        }
        for hp in hosts.iter().rev() {
            let h = parse_host_port(hp);
            if !self.contains(&h) {
                return h;
            }
        }
        parse_host_port(hosts[0])
    }
}

/// uvicorn's _parse_host_port, host part only.
fn parse_host_port(value: &str) -> String {
    if let Some(rest) = value.strip_prefix('[') {
        let Some(end) = rest.find(']') else { return value.to_string() };
        let host = &rest[..end];
        let rem = &rest[end + 1..];
        if rem.is_empty() || rem.starts_with(':') {
            return host.to_string();
        }
        return value.to_string();
    }
    if value.matches(':').count() == 1 {
        let (host, port) = value.rsplit_once(':').expect("one colon");
        if py::parse_int(port).is_some() {
            return host.to_string();
        }
        return value.to_string();
    }
    value.to_string()
}

struct Ctx {
    ip: String,
    scheme: String,
    path: String,
    query: Vec<u8>,
}

impl Ctx {
    fn new(app: &App, peer: SocketAddr, headers: &HeaderMap, uri: &axum::http::Uri) -> Ctx {
        let peer_host = peer.ip().to_string();
        let mut ip = peer_host.clone();
        let mut scheme = "http".to_string();
        if app.trusted.contains(&peer_host) {
            if let Some(p) = headers.get_all("x-forwarded-proto").iter().next_back() {
                let p = py::latin1(p.as_bytes());
                let p = py::strip(&p);
                if ["http", "https", "ws", "wss"].contains(&p) {
                    scheme = p.to_string();
                }
            }
            let xff: Vec<String> = headers.get_all("x-forwarded-for").iter().map(|v| py::latin1(v.as_bytes())).collect();
            if !xff.is_empty() {
                let host = app.trusted.client_from_xff(&xff.join(", "));
                if !host.is_empty() {
                    ip = host;
                }
            }
        }
        let raw = uri.path();
        let path = if raw.contains('%') { String::from_utf8_lossy(&percent_decode(raw.as_bytes())).into_owned() } else { raw.to_string() };
        Ctx { ip, scheme, path, query: uri.query().unwrap_or("").as_bytes().to_vec() }
    }

    /// request.query_params.get(name): parse_qsl(latin-1, keep_blank_values=True), last value wins.
    fn query_param(&self, name: &str) -> Option<String> {
        let qs = py::latin1(&self.query);
        let mut found = None;
        for field in qs.split('&') {
            if field.is_empty() {
                continue;
            }
            let (k, v) = field.split_once('=').unwrap_or((field, ""));
            if unquote(&k.replace('+', " ")) == name {
                found = Some(unquote(&v.replace('+', " ")));
            }
        }
        found
    }
}

/// urllib.parse.unquote_to_bytes: %XX decoded, malformed escapes kept as they are.
fn percent_decode(b: &[u8]) -> Vec<u8> {
    urlencoding::decode_binary(b).into_owned()
}

/// urllib.parse.unquote(str): %-escapes within ASCII runs decoded as UTF-8 (errors="replace").
fn unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let mut out = String::new();
    let mut run = Vec::new();
    for c in s.chars() {
        if c.is_ascii() {
            run.push(c as u8);
        } else {
            out.push_str(&String::from_utf8_lossy(&percent_decode(&run)));
            run.clear();
            out.push(c);
        }
    }
    out.push_str(&String::from_utf8_lossy(&percent_decode(&run)));
    out
}

/// urllib.parse.quote(url, safe=":/%#?=@[]!$&'()*+,;") as RedirectResponse applies it.
fn quote_location(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~:/%#?=@[]!$&'()*+,;".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

// ------------------------------------------------------------------------------------------ routing
#[derive(Clone, Copy, PartialEq)]
enum Route {
    Models,
    Chat,
    V1Other,
    List,
    Create,
    Revoke,
    Loader,
    Health,
    Keys,
}

const V1_METHODS: &[&str] = &["GET", "POST", "PUT", "PATCH", "DELETE"];

/// Routes whose path regex matches, in registration order. Starlette's `^...$` also matches before a
/// single trailing "\n" (Python's `$`), and `{path:path}` (`.*`) never spans a newline.
fn routes_for(p: &str) -> Vec<(Route, &'static [&'static str], String)> {
    let exact = |lit: &str| p == lit || (p.len() == lit.len() + 1 && p.starts_with(lit) && p.ends_with('\n'));
    let mut out = Vec::new();
    if exact("/v1/models") {
        out.push((Route::Models, &["GET"][..], String::new()));
    }
    if exact("/v1/chat/completions") {
        out.push((Route::Chat, &["POST"][..], String::new()));
    }
    let q = p.strip_suffix('\n').unwrap_or(p);
    if let Some(rest) = q.strip_prefix("/v1/") {
        if !rest.contains('\n') {
            out.push((Route::V1Other, V1_METHODS, rest.to_string()));
        }
    }
    for (lit, route, m) in [
        ("/keys/api/list", Route::List, "GET"),
        ("/keys/api/create", Route::Create, "POST"),
        ("/keys/api/revoke", Route::Revoke, "POST"),
        ("/static/loader.js", Route::Loader, "GET"),
        ("/keys/health", Route::Health, "GET"),
        ("/keys", Route::Keys, "GET"),
    ] {
        if exact(lit) {
            out.push((
                route,
                match m {
                    "GET" => &["GET"][..],
                    _ => &["POST"][..],
                },
                String::new(),
            ));
        }
    }
    out
}

async fn handle(State(app): State<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let ctx = Ctx::new(&app, peer, &parts.headers, &parts.uri);
    let mut resp = match dispatch(&app, &ctx, &parts.method, &parts.headers, body).await {
        Ok(r) => r,
        Err(Fail(e)) => {
            tracing::error!("Exception in ASGI application: {} {}: {e}", parts.method, ctx.path);
            internal_error()
        }
    };
    // uvicorn's status line carries Python's HTTPStatus phrase ("413 Request Entity Too Large", "599 ").
    let phrase = crate::pystatus::reason(resp.status().as_u16());
    resp.extensions_mut().insert(hyper::ext::ReasonPhrase::from_static(phrase.as_bytes()));
    resp
}

async fn dispatch(app: &Arc<App>, ctx: &Ctx, method: &Method, headers: &HeaderMap, body: Body) -> HResult {
    let matches = routes_for(&ctx.path);
    if let Some((route, _, param)) = matches.iter().find(|(_, ms, _)| ms.contains(&method.as_str())) {
        return match route {
            Route::Models => models(app, ctx, headers).await,
            Route::Chat => chat(app, ctx, headers, body).await,
            Route::V1Other => oai_error(
                404,
                &format!("/v1/{param} is not available; supported: /v1/models, /v1/chat/completions"),
                "not_found",
            ),
            Route::List => api_list(app, headers).await,
            Route::Create => api_create(app, ctx, headers, body).await,
            Route::Revoke => api_revoke(app, ctx, headers, body).await,
            Route::Loader => build(
                200,
                &[("cache-control", "no-cache"), ("x-content-type-options", "nosniff")],
                Some(b"text/javascript; charset=utf-8".as_slice()),
                Body::from(app.loader_js.clone()),
            ),
            Route::Health => json_response(200, &PyVal::dict(vec![("ok", PyVal::Bool(true))]), &[]),
            Route::Keys => keys_page(app, ctx, headers).await,
        };
    }
    if let Some((_, methods, _)) = matches.first() {
        return detail(405, "Method Not Allowed", &[("allow", &methods.join(", "))]);
    }
    if ctx.path != "/" {
        let alt = if ctx.path.ends_with('/') { ctx.path.trim_end_matches('/').to_string() } else { format!("{}/", ctx.path) };
        if !routes_for(&alt).is_empty() {
            return redirect(app, ctx, headers, &alt);
        }
    }
    detail(404, "Not Found", &[])
}

/// RedirectResponse(URL(scope=redirect_scope)): 307, empty body, absolute Location.
fn redirect(app: &App, ctx: &Ctx, headers: &HeaderMap, path: &str) -> HResult {
    let host = headers.get("host").map(|v| py::latin1(v.as_bytes()));
    let netloc = match host.as_deref().and_then(valid_host_header) {
        Some(h) => h,
        None => {
            let ip = app.local_addr.ip().to_string();
            let host = if ip.contains(':') { format!("[{ip}]") } else { ip };
            let default_port = if ctx.scheme == "https" || ctx.scheme == "wss" { 443 } else { 80 };
            let port = app.local_addr.port();
            if port == default_port {
                host
            } else {
                format!("{host}:{port}")
            }
        }
    };
    let path = path.replace('?', "%3F").replace('#', "%23").replace('\\', "%5C");
    let query = String::from_utf8(ctx.query.clone())?;
    let mut url = format!("{}://{netloc}{path}", ctx.scheme);
    if !query.is_empty() {
        url.push('?');
        url.push_str(&query);
    }
    build(307, &[("content-length", "0"), ("location", &quote_location(&url))], None, Body::empty())
}

/// Starlette's parse_host_header + is_valid_port: the Host header as the URL authority, if valid.
fn valid_host_header(h: &str) -> Option<String> {
    static RE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
        regex::Regex::new(
            r"(?i)^(?P<host>[a-z0-9._~%!$&'()*+,;=-]+|\[(?:(?P<ipv6>[a-f0-9]*:[a-f0-9.:]+)|(?-i:v)[a-f0-9]+\.[a-z0-9._~!$&'()*+,;=:-]+)\])(?::(?P<port>[0-9]+))?$",
        )
        .expect("host regex")
    });
    let m = RE.captures(h)?;
    if let Some(v6) = m.name("ipv6") {
        v6.as_str().parse::<std::net::Ipv6Addr>().ok()?;
    }
    let host = m.name("host")?.as_str();
    match m.name("port") {
        None => Some(host.to_string()),
        Some(p) => {
            let digits = p.as_str().trim_start_matches('0');
            let ok = digits.len() <= 5 && digits.parse::<u32>().unwrap_or(0) <= 65535;
            ok.then(|| format!("{host}:{}", p.as_str()))
        }
    }
}

// ------------------------------------------------------------------------------------------ API (key auth -> gateway)
struct AuthRow {
    id: String,
    user_id: String,
    role: String,
}

impl App {
    fn too_many_failures(&self, ip: &str) -> bool {
        let mut fails = self.fails.lock().expect("fails lock");
        let q = fails.entry(ip.to_string()).or_default();
        let now = Instant::now();
        while q.front().is_some_and(|t| now.duration_since(*t) > FAIL_WINDOW) {
            q.pop_front();
        }
        q.len() >= FAIL_LIMIT
    }

    async fn owner_role(self: &Arc<Self>, user_id: &str) -> Result<PyVal, Fail> {
        if let Some((role, exp)) = self.roles.lock().expect("roles lock").get(user_id) {
            if *exp > Instant::now() {
                return Ok(role.clone());
            }
        }
        let uid = user_id.to_string();
        let user = self.blocking(move |s| s.webui_user(&uid)).await?;
        let role = user.map(|u| store::to_pyval(u.get("role"))).unwrap_or(PyVal::None);
        self.roles.lock().expect("roles lock").insert(user_id.to_string(), (role.clone(), Instant::now() + ROLE_TTL));
        Ok(role)
    }

    async fn authenticate(self: &Arc<Self>, ctx: &Ctx, headers: &HeaderMap) -> Result<Result<AuthRow, Response>, Fail> {
        let ip = &ctx.ip;
        if self.too_many_failures(ip) {
            return Ok(Err(oai_error(
                429,
                "too many invalid API keys from this address; try again in a few minutes",
                "rate_limited",
            )?));
        }
        let auth = header_str(headers, "authorization").unwrap_or_default();
        let prefix: String = auth.chars().take(7).collect::<String>().to_ascii_lowercase();
        let key = if prefix == "bearer " {
            py::strip(&auth.chars().skip(7).collect::<String>()).to_string()
        } else {
            py::strip(&header_str(headers, "x-api-key").unwrap_or_default()).to_string()
        };
        let row = if key.is_empty() {
            None
        } else {
            let k = key.clone();
            self.blocking(move |s| s.verify(&k)).await?
        };
        let role = match &row {
            Some(r) => self.owner_role(&r.text("user_id")?).await?,
            None => PyVal::None,
        };
        let active = matches!(&role, PyVal::Str(s) if s.raw.is_none() && store::ACTIVE_ROLES.contains(&s.s.as_str()));
        let row = match row {
            Some(r) if active => r,
            row => {
                self.fails.lock().expect("fails lock").entry(ip.clone()).or_default().push_back(Instant::now());
                let key_id = match &row {
                    Some(r) => store::to_pyval(r.get("id")),
                    None if key.starts_with("llm_") => PyVal::str(key.chars().skip(4).take(8).collect::<String>()),
                    None => PyVal::None,
                };
                let reason = if key.is_empty() {
                    "no key".to_string()
                } else if row.is_none() {
                    "invalid, expired or revoked".to_string()
                } else {
                    format!("owner role {}", role.to_pystr().s)
                };
                self.log(vec![
                    ("event", PyVal::str("auth_failed")),
                    ("ip", PyVal::str(ip.clone())),
                    ("key_id", key_id),
                    ("reason", PyVal::str(reason)),
                ]);
                let msg = if key.is_empty() {
                    "missing API key: send 'Authorization: Bearer llm_…'"
                } else {
                    "invalid, expired or revoked API key"
                };
                return Ok(Err(oai_error(401, msg, "invalid_api_key")?));
            }
        };
        let id = row.text("id")?;
        let kid = id.clone();
        let app = self.clone();
        tokio::task::spawn_blocking(move || {
            let _ = app.store.touch(&kid); // last used / use count
        });
        let PyVal::Str(role) = role else { unreachable!("checked active") };
        Ok(Ok(AuthRow { id, user_id: row.text("user_id")?, role: role.s }))
    }

    fn gateway_request(&self, method: reqwest::Method, path: &str, row: &AuthRow) -> Result<reqwest::RequestBuilder, Fail> {
        Ok(self
            .gw
            .request(method, join_url(&self.gateway, path))
            .header("Authorization", format!("Bearer {}", self.gateway_key))
            .header("X-OpenWebUI-User-Id", &row.user_id) // the gateway's rate limits and audit key on this
            .header("X-OpenWebUI-User-Role", &row.role)
            .header("X-Api-Key-Id", &row.id))
    }
}

/// Upstream content-type as httpx's headers.get() returns it (repeated values joined by ", ").
fn upstream_ct(h: &reqwest::header::HeaderMap) -> Option<Vec<u8>> {
    let vals: Vec<&[u8]> = h.get_all(reqwest::header::CONTENT_TYPE).iter().map(|v| v.as_bytes()).collect();
    (!vals.is_empty()).then(|| vals.join(&b", "[..]))
}

async fn models(app: &Arc<App>, ctx: &Ctx, headers: &HeaderMap) -> HResult {
    let row = match app.authenticate(ctx, headers).await? {
        Ok(r) => r,
        Err(resp) => return Ok(resp),
    };
    let r = app.gateway_request(reqwest::Method::GET, "/v1/models", &row)?.send().await?;
    let status = r.status().as_u16();
    let ct = upstream_ct(r.headers()).map(|c| media_type(&c));
    let body = r.bytes().await?;
    build(status, &[], ct.as_deref(), Body::from(body))
}

async fn chat(app: &Arc<App>, ctx: &Ctx, headers: &HeaderMap, body: Body) -> HResult {
    let row = match app.authenticate(ctx, headers).await? {
        Ok(r) => r,
        Err(resp) => return Ok(resp),
    };
    let declared = match headers.get(header::CONTENT_LENGTH) {
        Some(v) if !v.is_empty() => v.to_str()?.trim().parse::<u64>()?,
        _ => 0,
    };
    if declared > MAX_BODY {
        return oai_error(413, "request too large", "request_too_large");
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk?);
        if buf.len() as u64 > MAX_BODY {
            return oai_error(413, "request too large", "request_too_large");
        }
    }
    let upstream = match app
        .gateway_request(reqwest::Method::POST, "/v1/chat/completions", &row)?
        .header("Content-Type", "application/json")
        .body(buf)
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => return oai_error(503, "the model is unavailable right now; try again shortly", "upstream_unavailable"),
    };
    let status = upstream.status().as_u16();
    let ct = media_type(&upstream_ct(upstream.headers()).unwrap_or_else(|| b"application/json".to_vec()));
    // Chunk by chunk, no buffering. A client disconnect drops the stream, which closes the upstream
    // connection, so the gateway stops generating.
    build(
        status,
        &[("cache-control", "no-cache"), ("x-accel-buffering", "no")],
        Some(&ct),
        Body::from_stream(upstream.bytes_stream()),
    )
}

// ------------------------------------------------------------------------------------------ /keys (Open WebUI session)
/// Starlette's cookie_parser over every Cookie header, then http.cookies._unquote.
fn cookies(headers: &HeaderMap) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for h in headers.get_all(header::COOKIE) {
        for chunk in py::latin1(h.as_bytes()).split(';') {
            let (k, v) = chunk.split_once('=').unwrap_or(("", chunk));
            let (k, v) = (py::strip(k), py::strip(v));
            if !k.is_empty() || !v.is_empty() {
                out.insert(k.to_string(), cookie_unquote(v));
            }
        }
    }
    out
}

fn cookie_unquote(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 || chars[0] != '"' || chars[chars.len() - 1] != '"' {
        return s.to_string();
    }
    let inner = &chars[1..chars.len() - 1];
    let mut out = String::new();
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == '\\' && i + 1 < inner.len() {
            let a = inner[i + 1];
            if i + 3 < inner.len()
                && ('0'..='3').contains(&a)
                && ('0'..='7').contains(&inner[i + 2])
                && ('0'..='7').contains(&inner[i + 3])
            {
                let v = (a as u32 - 48) * 64 + (inner[i + 2] as u32 - 48) * 8 + (inner[i + 3] as u32 - 48);
                out.push(char::from_u32(v).expect("< 256"));
                i += 4;
                continue;
            }
            if a != '\n' {
                out.push(a);
                i += 2;
                continue;
            }
        }
        out.push(inner[i]);
        i += 1;
    }
    out
}

/// The signed-in Open WebUI user, from its own session cookie. API keys are never accepted here.
/// Err((status, detail)) is the HTTPException the Python code raises.
async fn session_user(app: &Arc<App>, headers: &HeaderMap) -> Result<Result<PyVal, (u16, &'static str)>, Fail> {
    let token = cookies(headers).remove("token").unwrap_or_default();
    if token.is_empty() || token.starts_with("sk-") || token.starts_with("llm_") {
        return Ok(Err((401, "not signed in")));
    }
    if !token.is_ascii() {
        return Err(Fail("UnicodeEncodeError: httpx encodes header values as ASCII".into()));
    }
    let auth = HeaderValue::from_str(&format!("Bearer {token}"))?;
    let r = app.webui_client.get(join_url(&app.webui, "/api/v1/auths/")).header(header::AUTHORIZATION, auth).send().await?;
    let status = r.status();
    let body = r.bytes().await?;
    if status != StatusCode::OK {
        return Ok(Err((401, "not signed in")));
    }
    let user = py::json_loads(&body)?;
    if !matches!(user, PyVal::Dict(_)) {
        return Err(Fail("AttributeError: user.get".into()));
    }
    match user.get("role") {
        Some(role) if !role.is_hashable() => return Err(Fail("TypeError: unhashable type".into())),
        Some(PyVal::Str(s)) if s.raw.is_none() && store::ACTIVE_ROLES.contains(&s.s.as_str()) => {}
        _ => return Ok(Err((403, "your account is not approved yet"))),
    }
    Ok(Ok(user))
}

/// user["id"] (Open WebUI ids are UUID strings; anything else is treated as an error).
fn user_id(user: &PyVal) -> Result<String, Fail> {
    match user.get("id") {
        Some(PyVal::Str(s)) => Ok(s.utf8()?.to_string()),
        Some(other) => Err(Fail(format!("unsupported user id {}", other.repr()))),
        None => Err(Fail("KeyError: 'id'".into())),
    }
}

fn user_role(user: &PyVal) -> &str {
    user.get("role").and_then(|r| r.as_str()).map(|s| s.s.as_str()).unwrap_or("")
}

/// Blocks cross-site requests: a custom header can't be sent cross-origin without a CORS preflight we never allow.
fn same_origin(app: &App, headers: &HeaderMap) -> Option<HResult> {
    if header_str(headers, "x-requested-with").as_deref() != Some("keys") {
        return Some(detail(400, "missing header", &[]));
    }
    if let Some(origin) = header_str(headers, "origin") {
        let o = origin.trim_end_matches('/');
        if !origin.is_empty() && ![app.public_url.as_str(), "http://127.0.0.1:8002", "http://localhost:8002"].contains(&o) {
            return Some(detail(403, "bad origin", &[]));
        }
    }
    None
}

macro_rules! signed_in {
    ($app:expr, $headers:expr) => {{
        let user = match session_user($app, $headers).await? {
            Ok(u) => u,
            Err((status, msg)) => return detail(status, msg, &[]),
        };
        if let Some(r) = same_origin($app, $headers) {
            return r;
        }
        user
    }};
}

async fn api_list(app: &Arc<App>, headers: &HeaderMap) -> HResult {
    let user = signed_in!(app, headers);
    let uid = user_id(&user)?;
    let u2 = uid.clone();
    let mine = app.blocking(move |s| s.list_keys(Some(&u2), true)).await?;
    let mut out = PyVal::dict(vec![
        (
            "user",
            PyVal::dict(vec![
                ("name", user.get("name").cloned().unwrap_or(PyVal::None)),
                ("role", user.get("role").cloned().unwrap_or(PyVal::None)),
            ]),
        ),
        ("keys", PyVal::List(mine)),
        ("max", PyVal::int(app.store.max_per_user)),
    ]);
    if user_role(&user) == "admin" {
        let mut everyone: Vec<PyVal> = app
            .blocking(|s| s.list_keys(None, true))
            .await?
            .into_iter()
            .filter(|k| k.get("user_id") != Some(&PyVal::str(uid.clone())))
            .collect();
        let mut names: HashMap<String, String> = HashMap::new();
        for k in everyone.iter_mut() {
            let owner_id = match k.get("user_id") {
                Some(PyVal::Str(s)) => s.s.clone(),
                other => return Err(Fail(format!("unsupported key owner {other:?}"))),
            };
            if !names.contains_key(&owner_id) {
                let oid = owner_id.clone();
                let label = match app.blocking(move |s| s.webui_user(&oid)).await? {
                    Some(u) => format!("{} <{}>", u.text("name")?, u.text("email")?),
                    None => "(deleted user)".to_string(),
                };
                names.insert(owner_id.clone(), label);
            }
            k.set("owner", PyVal::str(names[&owner_id].clone()));
        }
        out.set("others", PyVal::List(everyone));
    }
    no_store(&out)
}

async fn api_create(app: &Arc<App>, ctx: &Ctx, headers: &HeaderMap, body: Body) -> HResult {
    let user = signed_in!(app, headers);
    let data = py::json_loads(&axum::body::to_bytes(body, usize::MAX).await?)?;
    if !matches!(data, PyVal::Dict(_)) {
        return Err(Fail("AttributeError: data.get".into()));
    }
    let uid = user_id(&user)?;
    let name = data.get("name").map(|v| v.to_pystr()).unwrap_or_else(|| PyStr::new(""));
    let expiry = data.get("expiry").map(|v| v.to_pystr()).unwrap_or_else(|| PyStr::new("90"));
    let u2 = uid.clone();
    let (key, row) = match app.blocking(move |s| s.create(&u2, &name, &expiry)).await? {
        Created::Invalid(msg) => return detail(400, &msg, &[]),
        Created::Ok { key, row } => (key, row),
    };
    let field = |k: &str| row.get(k).cloned().unwrap_or(PyVal::None);
    app.log(vec![
        ("event", PyVal::str("created")),
        ("key_id", field("id")),
        ("user", PyVal::str(uid.clone())),
        ("name", field("name")),
        ("expires_at", field("expires_at")),
        ("ip", PyVal::str(ctx.ip.clone())),
    ]);
    no_store(&PyVal::dict(vec![("key", PyVal::str(key)), ("row", row)]))
}

async fn api_revoke(app: &Arc<App>, ctx: &Ctx, headers: &HeaderMap, body: Body) -> HResult {
    let user = signed_in!(app, headers);
    let data = py::json_loads(&axum::body::to_bytes(body, usize::MAX).await?)?;
    if !matches!(data, PyVal::Dict(_)) {
        return Err(Fail("AttributeError: data.get".into()));
    }
    let kid = data.get("id").map(|v| v.to_pystr()).unwrap_or_else(|| PyStr::new(""));
    let kid = kid.utf8()?.to_string();
    let uid = user_id(&user)?;
    let owner = if user_role(&user) == "admin" { None } else { Some(uid.clone()) }; // admins may revoke any key
    let (k2, by) = (kid.clone(), format!("user:{uid}"));
    if !app.blocking(move |s| s.revoke(&k2, &by, owner.as_deref())).await? {
        return detail(404, "no such active key", &[]);
    }
    app.log(vec![
        ("event", PyVal::str("revoked")),
        ("key_id", PyVal::str(kid)),
        ("by", PyVal::str(uid)),
        ("ip", PyVal::str(ctx.ip.clone())),
    ]);
    no_store(&PyVal::dict(vec![("ok", PyVal::Bool(true))]))
}

async fn keys_page(app: &Arc<App>, ctx: &Ctx, headers: &HeaderMap) -> HResult {
    let user = match session_user(app, headers).await? {
        Ok(u) => u,
        Err((status, _)) => {
            let msg = if status == 403 {
                "Your account is waiting for approval.".to_string()
            } else {
                format!(
                    "Sign in to <a href=\"{}/auth?redirect=%2Fkeys\" target=\"_top\">the chat</a> first, then come back here.",
                    app.public_url
                )
            };
            return page(ctx, &format!("<h1>API keys</h1><p class='sub'>{msg}</p>"), status);
        }
    };
    let name = match user.get("name") {
        Some(v) if v.truthy() => match v {
            PyVal::Str(s) => py::html_escape(s.utf8()?),
            other => return Err(Fail(format!("AttributeError: html.escape({})", other.repr()))),
        },
        _ => String::new(),
    };
    let body = PAGE_BODY.replace("__NAME__", &name).replace("__BASE__", &py::html_escape(&app.public_url));
    page(ctx, &body, 200)
}

fn page(ctx: &Ctx, body: &str, status: u16) -> HResult {
    let theme = ctx.query_param("theme").filter(|t| t == "dark" || t == "light").unwrap_or_default(); // from Open WebUI when embedded
    let embed = if ctx.query_param("embed").as_deref() == Some("1") { "embed" } else { "" };
    let mut html = String::with_capacity(PAGE_SHELL.len() + body.len());
    let mut rest = PAGE_SHELL;
    for (marker, value) in [("@@THEME@@", theme.as_str()), ("@@EMBED@@", embed), ("@@TITLE@@", "API keys"), ("@@BODY@@", body)] {
        let (head, tail) = rest.split_once(marker).expect("page marker");
        html.push_str(head);
        html.push_str(value);
        rest = tail;
    }
    html.push_str(rest);
    build(
        status,
        &[("cache-control", "no-store"), ("x-frame-options", "SAMEORIGIN"), ("content-security-policy", CSP)],
        Some(b"text/html; charset=utf-8".as_slice()),
        Body::from(html),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app(dir: &std::path::Path) -> Arc<App> {
        let store = Store { db_path: dir.join("apikeys.db"), webui_db: dir.join("webui.db"), max_per_user: 10 };
        store.init().unwrap();
        let w = rusqlite::Connection::open(&store.webui_db).unwrap();
        w.execute_batch(
            "CREATE TABLE \"user\" (id TEXT, name TEXT, email TEXT, role TEXT);
             INSERT INTO \"user\" VALUES ('u1', 'U', 'u@x', 'user'), ('p1', 'P', 'p@x', 'pending');",
        )
        .unwrap();
        Arc::new(App {
            store,
            gateway: "http://127.0.0.1:9".into(),
            gateway_key: "k".into(),
            webui: "http://127.0.0.1:9".into(),
            public_url: "https://x".into(),
            log_path: dir.join("apikeys.jsonl"),
            loader_js: Bytes::new(),
            gw: http_client(Duration::from_secs(1)).unwrap(),
            webui_client: http_client(Duration::from_secs(1)).unwrap(),
            trusted: TrustedHosts::new("127.0.0.1,::1"),
            local_addr: "127.0.0.1:8002".parse().unwrap(),
            roles: Mutex::new(HashMap::new()),
            fails: Mutex::new(HashMap::new()),
        })
    }

    fn ctx(ip: &str) -> Ctx {
        Ctx { ip: ip.into(), scheme: "http".into(), path: "/v1/models".into(), query: vec![] }
    }

    fn hdrs(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(*k, HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[tokio::test]
    async fn authenticate_keys_roles_and_rate_limit() {
        let dir = tempfile::tempdir().unwrap();
        let app = test_app(dir.path());
        let mk = |uid: &str, name: &str| match app.store.create(uid, &PyStr::new(name), &PyStr::new("7")).unwrap() {
            Created::Ok { key, .. } => key,
            Created::Invalid(m) => panic!("{m}"),
        };
        let (good, pending) = (mk("u1", "a"), mk("p1", "b"));
        let status = |r: Result<AuthRow, Response>| r.err().map(|resp| resp.status().as_u16());
        // Bearer (any case, extra spaces) and X-Api-Key both work; the row carries owner and role
        let ok = app.authenticate(&ctx("1.1.1.1"), &hdrs(&[("authorization", &format!("bEaReR   {good} "))])).await.unwrap().ok().unwrap();
        assert_eq!((ok.user_id.as_str(), ok.role.as_str(), ok.id.as_str()), ("u1", "user", &good[4..12]));
        assert!(app.authenticate(&ctx("1.1.1.1"), &hdrs(&[("x-api-key", &good)])).await.unwrap().is_ok());
        // a non-bearer Authorization falls back to X-Api-Key
        assert!(app.authenticate(&ctx("1.1.1.1"), &hdrs(&[("authorization", "Basic x"), ("x-api-key", &good)])).await.unwrap().is_ok());
        // missing, wrong, pending owner -> 401 with WWW-Authenticate
        for h in [hdrs(&[]), hdrs(&[("authorization", &format!("Bearer {}x", &good[..55]))]), hdrs(&[("x-api-key", &pending)])] {
            let r = app.authenticate(&ctx("2.2.2.2"), &h).await.unwrap();
            assert_eq!(r.as_ref().err().map(|e| e.headers()["www-authenticate"].clone()), Some(HeaderValue::from_static("Bearer")));
            assert_eq!(status(r), Some(401));
        }
        let log = std::fs::read_to_string(dir.path().join("apikeys.jsonl")).unwrap();
        assert!(log.contains("\"reason\": \"no key\"") && log.contains("\"reason\": \"owner role pending\""), "{log}");
        assert!(log.contains(&format!("\"key_id\": \"{}\"", &good[4..12])));
        // 30 failures within 5 minutes -> 429 for that address only, even with a valid key
        for _ in 0..27 {
            assert_eq!(status(app.authenticate(&ctx("2.2.2.2"), &hdrs(&[("x-api-key", "llm_x")])).await.unwrap()), Some(401));
        }
        assert_eq!(status(app.authenticate(&ctx("2.2.2.2"), &hdrs(&[("x-api-key", &good)])).await.unwrap()), Some(429));
        assert!(app.authenticate(&ctx("3.3.3.3"), &hdrs(&[("x-api-key", &good)])).await.unwrap().is_ok());
        // revoked keys stop working at once
        app.store.revoke(&good[4..12], "t", None).unwrap();
        assert_eq!(status(app.authenticate(&ctx("3.3.3.3"), &hdrs(&[("x-api-key", &good)])).await.unwrap()), Some(401));
    }

    #[test]
    fn route_matching() {
        let names = |p: &str| routes_for(p).into_iter().map(|(_, m, param)| (m.join(","), param)).collect::<Vec<_>>();
        assert_eq!(names("/v1/models").len(), 2);
        assert_eq!(names("/v1/models\n").len(), 2);
        assert_eq!(names("/v1/a\nb").len(), 0);
        assert_eq!(names("/v1/x/y")[0].1, "x/y");
        assert_eq!(names("/keys\n").len(), 1);
        assert!(names("/keys/").is_empty());
        assert!(names("/v1").is_empty());
    }

    #[test]
    fn client_ip_rules() {
        let t = TrustedHosts::new("127.0.0.1,::1");
        assert_eq!(t.client_from_xff("1.2.3.4"), "1.2.3.4");
        assert_eq!(t.client_from_xff("9.9.9.9, 1.2.3.4, 127.0.0.1"), "1.2.3.4");
        assert_eq!(t.client_from_xff("127.0.0.1, ::1"), "127.0.0.1");
        assert_eq!(t.client_from_xff("1.2.3.4:5678"), "1.2.3.4");
        assert_eq!(t.client_from_xff("[2001:db8::1]:80"), "2001:db8::1");
        let n = TrustedHosts::new("10.0.0.0/8, proxy");
        assert!(n.contains("10.1.2.3") && n.contains("proxy") && !n.contains("11.0.0.1"));
        assert!(TrustedHosts::new("*").contains("anything"));
    }

    #[test]
    fn cookie_and_query_parsing() {
        let mut h = HeaderMap::new();
        h.append(header::COOKIE, HeaderValue::from_static("a=1; token=\"x\\073y\\\"\"; =z"));
        h.append(header::COOKIE, HeaderValue::from_static("b=2"));
        let c = cookies(&h);
        assert_eq!(c["token"], "x;y\"");
        assert_eq!(c[""], "z");
        assert_eq!(c["b"], "2");
        let ctx = Ctx { ip: String::new(), scheme: "http".into(), path: "/".into(), query: b"theme=x&theme=%64ark&embed".to_vec() };
        assert_eq!(ctx.query_param("theme").as_deref(), Some("dark"));
        assert_eq!(ctx.query_param("embed").as_deref(), Some(""));
        assert_eq!(join_url("http://127.0.0.1:8001", "/v1/models"), "http://127.0.0.1:8001/v1/models");
        assert_eq!(join_url("http://h/p", "/v1/models"), "http://h/p/v1/models");
        assert_eq!(quote_location("http://h/a b/é?x=1"), "http://h/a%20b/%C3%A9?x=1");
        assert_eq!(valid_host_header("example.com:443").as_deref(), Some("example.com:443"));
        assert_eq!(valid_host_header("bad host"), None);
        assert_eq!(valid_host_header("h:99999"), None);
    }
}
