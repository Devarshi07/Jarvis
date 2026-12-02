//! HTTP-level helpers that reproduce uvicorn/Starlette/stdlib behaviour exactly: request-path
//! decoding, cookie parsing (`starlette.requests.cookie_parser` + `http.cookies._unquote`),
//! `urllib.parse.quote`, Host-header parsing for absolute redirect URLs, `html.escape` and the
//! `Set-Cookie` strings `http.cookies.SimpleCookie` produces.

use std::net::{IpAddr, SocketAddr};

use crate::pyjson::py_strip;

/// Header bytes as Starlette sees them (`bytes.decode("latin-1")`).
pub fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

/// uvicorn (httptools): `path = raw_path.decode("ascii"); if "%" in path: path = unquote(path)`.
/// `unquote` decodes `%XX` runs as UTF-8 with `errors="replace"` and leaves bad escapes alone.
pub fn decode_path(raw: &str) -> String {
    if !raw.contains('%') {
        return raw.to_string();
    }
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(c: u8) -> Option<u8> {
    (c as char).to_digit(16).map(|d| d as u8)
}

/// `urllib.parse.quote(s, safe=safe)`.
pub fn quote(s: &str, safe: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~".contains(&b) || (b < 0x80 && safe.as_bytes().contains(&b)) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// `http.cookies._unquote`.
pub fn cookie_unquote(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    if c.len() < 2 || c[0] != '"' || c[c.len() - 1] != '"' {
        return s.to_string();
    }
    let inner = &c[1..c.len() - 1];
    let mut out = String::new();
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == '\\' {
            let oct = |j: usize, hi: char| inner.get(j).is_some_and(|ch| ('0'..=hi).contains(ch));
            if oct(i + 1, '3') && oct(i + 2, '7') && oct(i + 3, '7') {
                let n = inner[i + 1..i + 4].iter().fold(0u32, |acc, ch| acc * 8 + ch.to_digit(8).unwrap_or(0));
                out.push(char::from_u32(n).unwrap_or('\u{fffd}'));
                i += 4;
                continue;
            }
            if let Some(&next) = inner.get(i + 1) {
                if next != '\n' {
                    out.push(next);
                    i += 2;
                    continue;
                }
            }
        }
        out.push(inner[i]);
        i += 1;
    }
    out
}

/// `starlette.requests.cookie_parser`, applied to each `Cookie` header in order (later wins).
pub fn parse_cookies<'a>(headers: impl Iterator<Item = &'a str>) -> Vec<(String, String)> {
    let mut jar: Vec<(String, String)> = Vec::new();
    for header in headers {
        for chunk in header.split(';') {
            let (k, v) = chunk.split_once('=').unwrap_or(("", chunk));
            let (k, v) = (py_strip(k), py_strip(v));
            if k.is_empty() && v.is_empty() {
                continue;
            }
            let v = cookie_unquote(v);
            match jar.iter_mut().find(|(name, _)| name == k) {
                Some(slot) => slot.1 = v,
                None => jar.push((k.to_string(), v)),
            }
        }
    }
    jar
}

/// `html.escape(s, quote=True)`.
pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

/// `Response.set_cookie(key, value, max_age, httponly=True, secure=True, samesite="lax", path="/")`
/// as `SimpleCookie` renders it (attributes sorted by name). Only for values made of cookie-legal
/// characters, which signed tokens always are.
pub fn invite_set_cookie(name: &str, value: &str, max_age: u64) -> String {
    format!("{name}={value}; HttpOnly; Max-Age={max_age}; Path=/; SameSite=lax; Secure")
}

/// `Response.delete_cookie(key, path="/")`: `expires=0` is rendered by `http.cookies._getdate(0)`,
/// i.e. the current time.
pub fn delete_cookie(name: &str, now: chrono::DateTime<chrono::Utc>) -> String {
    format!("{name}=\"\"; expires={}; Max-Age=0; Path=/; SameSite=lax", now.format("%a, %d %b %Y %H:%M:%S GMT"))
}

// ------------------------------------------------------------------ redirect URL (Starlette URL(scope=...))

/// `starlette._utils.parse_host_header` + `is_valid_port`: the authority to use, or `None`.
pub fn host_authority(h: &str) -> Option<String> {
    let host_class = |c: char| c.is_ascii_alphanumeric() || "._~%!$&'()*+,;=-".contains(c);
    let (host, rest) = if let Some(after) = h.strip_prefix('[') {
        let close = after.find(']')?;
        let inner = &after[..close];
        if !bracket_inner_ok(inner) {
            return None;
        }
        (&h[..close + 2], &after[close + 1..])
    } else {
        let end = h.find(|c: char| !host_class(c)).unwrap_or(h.len());
        if end == 0 {
            return None;
        }
        (&h[..end], &h[end..])
    };
    if rest.is_empty() {
        return Some(host.to_string());
    }
    let port = rest.strip_prefix(':')?;
    if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let p = port.trim_start_matches('0');
    if p.len() > 5 || p.parse::<u32>().unwrap_or(0) > 65535 {
        return None;
    }
    Some(format!("{host}:{port}"))
}

fn bracket_inner_ok(inner: &str) -> bool {
    let hexc = |c: char| c.is_ascii_hexdigit();
    // (?P<ipv6>[a-f0-9]*:[a-f0-9.:]+), then validated with ipaddress.IPv6Address
    if let Some(colon) = inner.find(':') {
        let (pre, post) = (&inner[..colon], &inner[colon + 1..]);
        if pre.chars().all(hexc) && !post.is_empty() && post.chars().all(|c| hexc(c) || c == '.' || c == ':') {
            return inner.parse::<std::net::Ipv6Addr>().is_ok();
        }
    }
    // v[a-f0-9]+\.[a-z0-9._~!$&'()*+,;=:-]+  (the "v" is case-sensitive)
    let Some(rest) = inner.strip_prefix('v') else { return false };
    let Some(dot) = rest.find('.') else { return false };
    let (hexpart, tail) = (&rest[..dot], &rest[dot + 1..]);
    !hexpart.is_empty()
        && hexpart.chars().all(hexc)
        && !tail.is_empty()
        && tail.chars().all(|c| c.is_ascii_alphanumeric() || "._~!$&'()*+,;=:-".contains(c))
}

/// `str(URL(scope=redirect_scope))` passed through `RedirectResponse`'s `quote(...)`.
pub fn redirect_location(scheme: &str, host_header: Option<&str>, server: SocketAddr, path: &str, query: &str) -> String {
    let netloc = match host_header.and_then(host_authority) {
        Some(a) => a,
        None => {
            let host = match server.ip() {
                IpAddr::V6(ip) => format!("[{ip}]"),
                IpAddr::V4(ip) => ip.to_string(),
            };
            let default_port = match scheme {
                "https" | "wss" => 443,
                _ => 80,
            };
            if server.port() == default_port { host } else { format!("{host}:{}", server.port()) }
        }
    };
    let path = path.replace('?', "%3F").replace('#', "%23").replace('\\', "%5C");
    let mut url = format!("{scheme}://{netloc}{path}");
    if !query.is_empty() {
        url.push('?');
        url.push_str(query);
    }
    quote(&url, ":/%#?=@[]!$&'()*+,;")
}

// ------------------------------------------------------------------ --proxy-headers

/// uvicorn's `FORWARDED_ALLOW_IPS` (default `127.0.0.1,::1`).
pub struct TrustedHosts {
    always: bool,
    hosts: Vec<IpAddr>,
    nets: Vec<(IpAddr, u8)>,
}

impl TrustedHosts {
    pub fn parse(spec: &str) -> Self {
        let items: Vec<&str> = spec.split(',').map(str::trim).collect();
        let always = spec == "*";
        let mut hosts = Vec::new();
        let mut nets = Vec::new();
        for item in items {
            if let Some((addr, bits)) = item.split_once('/') {
                if let (Ok(a), Ok(b)) = (addr.parse::<IpAddr>(), bits.parse::<u8>()) {
                    nets.push((a, b));
                }
            } else if let Ok(a) = item.parse::<IpAddr>() {
                hosts.push(a);
            }
        }
        TrustedHosts { always, hosts, nets }
    }

    pub fn contains(&self, ip: IpAddr) -> bool {
        if self.always || self.hosts.contains(&ip) {
            return true;
        }
        self.nets.iter().any(|(net, bits)| match (net, ip) {
            (IpAddr::V4(n), IpAddr::V4(a)) => {
                let m = if *bits == 0 { 0 } else { u32::MAX << (32 - (*bits).min(32) as u32) };
                u32::from(*n) & m == u32::from(a) & m
            }
            (IpAddr::V6(n), IpAddr::V6(a)) => {
                let m = if *bits == 0 { 0 } else { u128::MAX << (128 - (*bits).min(128) as u32) };
                u128::from(*n) & m == u128::from(a) & m
            }
            _ => false,
        })
    }
}

/// `scope["scheme"]` after uvicorn's ProxyHeadersMiddleware: the last `X-Forwarded-Proto`, stripped,
/// if it is http/https/ws/wss and the peer is trusted.
pub fn effective_scheme(trusted: &TrustedHosts, peer: IpAddr, last_forwarded_proto: Option<&str>) -> String {
    if trusted.contains(peer) {
        if let Some(p) = last_forwarded_proto {
            let p = py_strip(p);
            if matches!(p, "http" | "https" | "ws" | "wss") {
                return p.to_string();
            }
        }
    }
    "http".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_decoding_like_unquote() {
        assert_eq!(decode_path("/join/abc"), "/join/abc");
        assert_eq!(decode_path("/join/a%20b%2Fc"), "/join/a b/c");
        assert_eq!(decode_path("/x%zz%4"), "/x%zz%4");
        assert_eq!(decode_path("/x%C3%A9%ff"), "/xé\u{fffd}");
        assert_eq!(decode_path("/x%0A"), "/x\n");
        assert_eq!(decode_path("/%"), "/%");
        assert_eq!(decode_path("/%4"), "/%4");
        assert_eq!(decode_path("/%41"), "/A");
    }

    #[test]
    fn quote_like_urllib() {
        let safe = ":/%#?=@[]!$&'()*+,;";
        assert_eq!(quote("http://h:1/a b/é?x=\"y\"&z=~", safe), "http://h:1/a%20b/%C3%A9?x=%22y%22&z=~");
        assert_eq!(quote("<{|}>^`", safe), "%3C%7B%7C%7D%3E%5E%60");
    }

    #[test]
    fn cookies_like_starlette() {
        let c = parse_cookies(["a=1; b = \"x\\\"y\\101\" ; justvalue; =; c=d=e; a=2"].into_iter());
        assert_eq!(
            c,
            vec![
                ("a".into(), "2".into()),
                ("b".into(), "x\"yA".into()),
                ("".into(), "justvalue".into()),
                ("c".into(), "d=e".into())
            ]
        );
        let c = parse_cookies(["llm_invite=one", "llm_invite=two; t=x"].into_iter());
        assert_eq!(c[0], ("llm_invite".into(), "two".into()));
        assert_eq!(cookie_unquote("\"a\\\nb\""), "a\\\nb");
        assert_eq!(cookie_unquote("\""), "\"");
        assert_eq!(cookie_unquote("\"\""), "");
        assert_eq!(cookie_unquote("\"\\400\""), "400"); // \4 is not an octal lead digit
    }

    #[test]
    fn host_header_parsing() {
        assert_eq!(host_authority("example.com"), Some("example.com".into()));
        assert_eq!(host_authority("Example.COM:0443"), Some("Example.COM:0443".into()));
        assert_eq!(host_authority("h:65536"), None);
        assert_eq!(host_authority("h:000000080"), Some("h:000000080".into()));
        assert_eq!(host_authority("h:"), None);
        assert_eq!(host_authority("a b"), None);
        assert_eq!(host_authority("[::1]:8090"), Some("[::1]:8090".into()));
        assert_eq!(host_authority("[::zz]"), None);
        assert_eq!(host_authority("[1::2::3]"), None);
        assert_eq!(host_authority("[v1.fe:x]"), Some("[v1.fe:x]".into()));
        assert_eq!(host_authority("[V1.x]"), None);
        assert_eq!(host_authority(""), None);
    }

    #[test]
    fn redirect_urls() {
        let srv: SocketAddr = "127.0.0.1:8090".parse().unwrap();
        assert_eq!(redirect_location("https", Some("pop.ts.net"), srv, "/invites", ""), "https://pop.ts.net/invites");
        assert_eq!(redirect_location("http", None, srv, "/join/a b?", "x=1"), "http://127.0.0.1:8090/join/a%20b%3F?x=1");
        let srv80: SocketAddr = "127.0.0.1:80".parse().unwrap();
        assert_eq!(redirect_location("http", Some("bad host"), srv80, "/x", ""), "http://127.0.0.1/x");
    }

    #[test]
    fn proxy_scheme() {
        let t = TrustedHosts::parse("127.0.0.1,::1");
        let lo: IpAddr = "127.0.0.1".parse().unwrap();
        let other: IpAddr = "10.0.0.2".parse().unwrap();
        assert_eq!(effective_scheme(&t, lo, Some(" https ")), "https");
        assert_eq!(effective_scheme(&t, lo, Some("ftp")), "http");
        assert_eq!(effective_scheme(&t, other, Some("https")), "http");
        assert!(TrustedHosts::parse("10.0.0.0/8").contains(other));
        assert!(TrustedHosts::parse("*").contains(other));
    }

    #[test]
    fn misc() {
        assert_eq!(html_escape("<a href='x'>&\"</a>"), "&lt;a href=&#x27;x&#x27;&gt;&amp;&quot;&lt;/a&gt;");
        let now = chrono::DateTime::parse_from_rfc3339("2026-11-30T08:05:09Z").unwrap().with_timezone(&chrono::Utc);
        assert_eq!(delete_cookie("llm_invite", now), "llm_invite=\"\"; expires=Mon, 30 Nov 2026 08:05:09 GMT; Max-Age=0; Path=/; SameSite=lax");
        assert_eq!(latin1(b"\xe9a"), "éa");
    }
}
