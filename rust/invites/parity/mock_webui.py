"""Mock Open WebUI for the invite-gateway parity test (never touches the real :8080).

Run with envs/webui/bin/python (it needs brotli + zstandard to produce compressed bodies):
    mock_webui.py <port>

Behaviour is driven by the bearer token (admin checks) and by an `x-mock` request header that the
gateway forwards on /api/config and /api/v1/auths/signup. Every request is logged; GET /__log
returns the log and clears it (the parity test diffs what each gateway sent upstream).
"""
from __future__ import annotations

import gzip
import json
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import brotli
import zstandard

LOG: list[dict] = []
LOCK = threading.Lock()

CONFIG = {
    "status": True,
    "name": "Open WebUI ✓",
    "version": "0.6.x",
    "default_locale": "",
    "oauth": {"providers": {}},
    "features": {
        "auth": True,
        "enable_signup": True,
        "enable_login_form": True,
        "enable_websocket": True,
        "ratio": 0.1,
        "big": 1e16,
        "tiny": 1e-05,
        "neg": -2.5,
        "quote": "she said \"hi\" \\ <b>&</b>\n\u0001\u007f",
    },
    "unicode": "héllo — 日本語 😀",
    "list": [1, 2.0, None, False, {"a": []}],
}


def encode(body: bytes, how: str) -> tuple[bytes, str | None]:
    if how == "gzip":
        return gzip.compress(body), "gzip"
    if how == "deflate":
        return zlib.compress(body), "deflate"
    if how == "rawdeflate":
        c = zlib.compressobj(wbits=-15)
        return c.compress(body) + c.flush(), "deflate"
    if how == "br":
        return brotli.compress(body), "br"
    if how == "zstd":
        return zstandard.ZstdCompressor().compress(body), "zstd"
    if how == "gzip-br":
        return brotli.compress(gzip.compress(body)), "gzip, br"
    if how == "unknown-enc":
        return body, "x-custom"
    return body, None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def reply(self, status: int, body: bytes | str = b"", ctype: str | None = "application/json",
              extra: list[tuple[str, str]] | None = None, enc: str = ""):
        if isinstance(body, str):
            body = body.encode()
        body, ce = encode(body, enc)
        self.send_response(status)
        if ctype is not None:
            self.send_header("Content-Type", ctype)
        if ce:
            self.send_header("Content-Encoding", ce)
        for k, v in extra or []:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def jreply(self, status: int, obj, **kw):
        self.reply(status, json.dumps(obj), **kw)

    def handle_any(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else b""
        if self.path.startswith("/__log"):
            with LOCK:
                out = list(LOG)
                LOG.clear()
            return self.jreply(200, out)
        hdrs: dict[str, list[str]] = {}
        for k, v in self.headers.raw_items():
            hdrs.setdefault(k.lower(), []).append(v)
        with LOCK:
            LOG.append({"method": self.command, "path": self.path, "headers": hdrs,
                        "body": body.decode("latin-1")})
        auth = self.headers.get("authorization", "")
        token = auth.removeprefix("Bearer ")
        mock = self.headers.get("x-mock", "")
        p = self.path

        if p == "/api/v1/auths/" and self.command == "GET":
            if token == "nonjson":
                return self.reply(200, "not json", ctype="text/plain")
            if token == "list":
                return self.jreply(200, [1, 2])
            if token == "gzip-admin":
                return self.jreply(200, {"name": "Zip <Admin>", "role": "admin", "email": "z@example.com"}, enc="gzip")
            if token == "admin-noname":
                return self.jreply(200, {"role": "admin", "email": 7})
            if token == "admin-intname":
                return self.jreply(200, {"role": "admin", "name": 5})
            if token == "admin-listemail":
                return self.jreply(200, {"role": "admin", "name": "L", "email": ["x"]})
            if token.startswith("admin"):
                return self.jreply(200, {"id": "u1", "name": "Ad <min> & 'co' \"q\"", "email": "admin@example.com",
                                         "role": "admin"})
            if token == "user-token":
                return self.jreply(200, {"id": "u2", "name": "Bob", "role": "user"})
            if token == "pending-token":
                return self.jreply(200, {"id": "u3", "name": "Pen", "role": "pending"})
            return self.jreply(401, {"detail": "Your session has expired or the token is invalid."})

        if p == "/api/v1/auths/admin/config":
            if self.command == "GET":
                if token == "admin-cfgfail":
                    return self.jreply(500, {"detail": "boom"})
                if token in ("admin-cfgoff", "admin-postfail"):
                    return self.jreply(200, {"SHOW_ADMIN_DETAILS": True, "ENABLE_SIGNUP": False,
                                             "DEFAULT_USER_ROLE": "pending", "JWT_EXPIRES_IN": "7d",
                                             "RATIO": 0.5, "NOTE": "ünï ✓"})
                if token == "admin-cfgtruthy":
                    return self.jreply(200, {"ENABLE_SIGNUP": 1, "DEFAULT_USER_ROLE": "user"})
                return self.jreply(200, {"ENABLE_SIGNUP": True, "DEFAULT_USER_ROLE": "user", "X": 1})
            if token == "admin-postfail":
                return self.jreply(400, {"detail": "nope"})
            return self.reply(200, body or b"{}")

        if p == "/api/config" and self.command == "GET":
            if mock == "nofeatures":
                return self.jreply(200, {"status": True, "name": "x"})
            if mock == "features-list":
                return self.jreply(200, {"features": [1]})
            if mock == "html":
                return self.reply(200, "<html>hi</html>", ctype="text/html")
            if mock == "500":
                return self.jreply(500, {"detail": "upstream down"})
            if mock == "list":
                return self.jreply(200, [1, 2, 3])
            if mock == "badjson":
                return self.reply(200, "{bad json", ctype="application/json")
            if mock == "multi-cookie":
                return self.jreply(200, CONFIG, extra=[("Set-Cookie", "a=1; Path=/"), ("Set-Cookie", "b=2; Path=/"),
                                                       ("X-Extra", "one"), ("X-Extra", "two")])
            if mock == "text-nocharset":
                return self.reply(503, "maintenance", ctype="text/plain")
            if mock == "nocontenttype":
                return self.reply(200, b"raw", ctype=None)
            if mock == "redirect":
                return self.reply(302, b"", ctype=None, extra=[("Location", "/elsewhere")])
            if mock == "utf8header":
                return self.jreply(200, CONFIG, extra=[("X-Name", "café")])
            if mock == "204":
                return self.reply(204, b"", ctype=None)
            if mock == "jsonish":
                return self.reply(200, json.dumps({"features": {"x": 1}}), ctype="application/vnd.api+json; charset=utf-8")
            if mock == "dupkeys":
                return self.reply(200, '{"features": {"enable_signup": 1, "a": 2, "enable_signup": 3}, "k": 1, "k": 2}')
            if mock == "notjsonct":
                return self.reply(200, json.dumps(CONFIG), ctype="text/plain")
            return self.jreply(200, CONFIG, enc=mock)

        if p == "/api/v1/auths/signup" and self.command == "POST":
            try:
                form = json.loads(body)
            except ValueError:
                form = {}
            email = form.get("email", "") if isinstance(form, dict) else ""
            if email == "taken@example.com":
                return self.jreply(400, {"detail": "Uh-oh! This email is already registered."})
            if email == "boom@example.com":
                return self.reply(500, "Internal Server Error", ctype="text/plain")
            return self.jreply(200, {"id": "new", "email": email, "role": "user", "token": "jwt-new-user"},
                               extra=[("Set-Cookie", "token=jwt-new-user; HttpOnly; Path=/; SameSite=lax"),
                                      ("X-Upstream", "yes")], enc=mock)

        return self.jreply(404, {"detail": "Not Found"})

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = handle_any


if __name__ == "__main__":
    port = int(sys.argv[1])
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
