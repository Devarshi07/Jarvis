#!/usr/bin/env python3
"""Parity check: services/docs (Python, FastAPI) vs rust/docs (llm-docs) on the same requests.

Starts both services on scratch ports with scratch dirs (never the production ones), plus a mock Open WebUI on
127.0.0.1:19003 serving fixture files, then sends identical requests to both and compares status codes, JSON
fields (exact error/warning text), headers, output validity (PDF page count + text via pypdfium2, DOCX text) and
the docs.jsonl log lines. Builds run one at a time. Also compares:
  * the bubblewrap command line of every tool (Python's sandbox._bwrap vs `llm-docs sandbox-argv`),
  * latex.py vs latex.rs on a corpus of sources/logs (`llm-docs latex-check`),
  * the live sandbox process of a running build (environment, open fds, session) of both services,
  * RSS of both services.

Usage:  envs/gateway/bin/python rust/docs/parity/parity_test.py [--skip-timeout] [-k NAME]
Env:    PARITY_SCRATCH (default: /tmp/llm-docs-parity-<uid>)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pypdfium2

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent.parent
DOCS_SRC = PROJECT / "services" / "docs"
RUST_BIN = PROJECT / "rust" / "target" / "release" / "llm-docs"
PY = PROJECT / "envs" / "gateway" / "bin" / "python"
REAL_ENVS = Path.home() / "llm-envs" / "docs"
SC = Path(os.environ.get("PARITY_SCRATCH", f"/tmp/llm-docs-parity-{os.getuid()}"))
PY_URL, RS_URL, MOCK_PORT = "http://127.0.0.1:28003", "http://127.0.0.1:18003", 19003
KEY = "test-key"
GOOD_TOKEN = "good-token"
JAKE = (DOCS_SRC / "tests" / "jake_resume.tex").read_text()

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"\n     {detail}" if detail and not ok else ""), flush=True)
    return ok


# ------------------------------------------------------------------ scratch layout
def env_dir(tag: str) -> Path:
    d = SC / f"env-{tag}"
    (d / "lo-profile").mkdir(parents=True, exist_ok=True)
    (d / "preview-cache").mkdir(exist_ok=True)
    for l in ("bin", "texlive", "fontconfig", "texmf-var", "cache"):
        if not (d / l).exists():
            (d / l).symlink_to(REAL_ENVS / l)
    return d


def root_dir(tag: str) -> Path:
    r = SC / f"root-{tag}"
    (r / "logs").mkdir(parents=True, exist_ok=True)
    (r / "services" / "docs").mkdir(parents=True, exist_ok=True)
    st = r / "services" / "docs" / "static"
    if not st.exists():
        st.symlink_to(DOCS_SRC / "static")
    log = r / "logs" / "docs.jsonl"
    if log.exists():
        log.unlink()
    return r


def base_env(tag: str) -> dict:
    (SC / f"work-{tag}").mkdir(parents=True, exist_ok=True)
    return {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "DOCS_API_KEY": KEY,
            "LLM_ROOT": str(root_dir(tag)), "DOCS_ENV": str(env_dir(tag)), "DOCS_WORK": str(SC / f"work-{tag}"),
            "OPENWEBUI_URL": f"http://127.0.0.1:{MOCK_PORT}", "SECRET_CANARY": "do-not-leak"}


# ------------------------------------------------------------------ mock Open WebUI
FIXTURES: dict[str, dict] = {}
SEEN_AUTH: list[str] = []


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        auth = self.headers.get("Authorization", "")
        SEEN_AUTH.append(auth)
        m = re.fullmatch(r"/api/v1/files/([^/]+)(/content)?", self.path)
        if not m or m.group(1) not in FIXTURES:
            return self._send(404, b'{"detail":"not found"}')
        if auth != f"Bearer {GOOD_TOKEN}":
            return self._send(401, b'{"detail":"unauthorized"}')
        fx = FIXTURES[m.group(1)]
        if m.group(2):
            if fx.get("content_status", 200) != 200:
                return self._send(fx["content_status"], b'{"detail":"gone"}')
            return self._send(200, fx["data"], "application/octet-stream")
        if fx.get("meta_status", 200) != 200:
            return self._send(fx["meta_status"], b'{"detail":"nope"}')
        if "raw_meta" in fx:
            return self._send(200, fx["raw_meta"])
        return self._send(200, json.dumps(fx["meta"]).encode())


def start_mock() -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", MOCK_PORT), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def make_fixtures():
    fx = SC / "fixtures"
    fx.mkdir(exist_ok=True)
    pandoc = REAL_ENVS / "bin" / "pandoc"
    md = fx / "doc.md"
    md.write_text("# Quarterly report\n\nRevenue grew **12%**.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n# Next\n\nMore text.\n")
    for ext in ("docx", "pptx"):
        if not (fx / f"doc.{ext}").exists():
            subprocess.run([str(pandoc), str(md), "-o", str(fx / f"doc.{ext}")], check=True)
    if not (fx / "data.xlsx").exists():
        (fx / "data.csv").write_text("name,value\nalpha,1\nbeta,2\n")
        subprocess.run(["soffice", f"-env:UserInstallation=file://{fx}/lo", "--headless", "--convert-to", "xlsx",
                        "--outdir", str(fx), str(fx / "data.csv")], check=True, capture_output=True, timeout=120)
    docx = (fx / "doc.docx").read_bytes()
    FIXTURES.update({
        "aaaaaaaa-0001": {"meta": {"filename": "report.docx"}, "data": docx},
        "aaaaaaaa-0002": {"meta": {"filename": "deck/slides.PPTX"}, "data": (fx / "doc.pptx").read_bytes()},
        "aaaaaaaa-0003": {"meta": {"filename": "paper.pdf"}, "data": b""},          # filled from a render
        "aaaaaaaa-0004": {"meta": {"filename": "notes.txt"}, "data": b"hello"},
        "aaaaaaaa-0005": {"meta_status": 403, "meta": {}, "data": b""},
        "aaaaaaaa-0006": {"meta_status": 500, "meta": {}, "data": b""},
        "aaaaaaaa-0007": {"meta": {"filename": "gone.docx"}, "content_status": 404, "data": b""},
        "aaaaaaaa-0008": {"meta": {"filename": "big.pdf"}, "data": b"%PDF-1.4\n" + b"0" * 30_000_000},
        "aaaaaaaa-0009": {"meta": {"filename": None, "meta": {"name": "fromMeta.xlsx"}},
                          "data": (fx / "data.xlsx").read_bytes()},
        "aaaaaaaa-000a": {"raw_meta": b"not json", "data": b""},
        "aaaaaaaa-000b": {"meta": {"filename": ""}, "data": b"x"},                     # -> "file": 415
        "aaaaaaaa-000c": {"meta": {"filename": 5}, "data": b"x"},                      # Path(5): 500
        "AAAAAAAA-000D": {"meta": {"filename": "same.docx"}, "data": docx},            # cache hit (same bytes)
    })


# ------------------------------------------------------------------ services
procs: dict[str, subprocess.Popen] = {}


def start_services():
    py_env = base_env("py")
    procs["py"] = subprocess.Popen(
        [str(PY), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "28003", "--proxy-headers",
         "--no-server-header", "--no-access-log", "--timeout-graceful-shutdown", "30"],
        cwd=DOCS_SRC, env=py_env, stdin=subprocess.DEVNULL, stdout=open(SC / "py.log", "w"), stderr=subprocess.STDOUT)
    rs_env = base_env("rs") | {"RUST_LOG": "info"}
    # socket activation: fd 3 is inherited without CLOEXEC, so this also proves tool runs don't get the socket
    procs["rs"] = subprocess.Popen(
        ["systemd-socket-activate", "-l", "127.0.0.1:18003", *[f"--setenv={k}={v}" for k, v in rs_env.items()], str(RUST_BIN)],
        cwd=DOCS_SRC, env=rs_env, stdin=subprocess.DEVNULL, stdout=open(SC / "rs.log", "w"), stderr=subprocess.STDOUT)
    for url in (PY_URL, RS_URL):
        for _ in range(100):
            try:
                if httpx.get(url + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        else:
            raise SystemExit(f"{url} did not start; see {SC}/*.log")


def stop_services():
    for p in procs.values():
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    for p in procs.values():
        try:
            p.wait(timeout=40)
        except subprocess.TimeoutExpired:
            p.kill()


def rss(tag: str) -> dict:
    st = Path(f"/proc/{procs[tag].pid}/status").read_text()
    return {k: int(re.search(rf"^{k}:\s+(\d+) kB", st, re.M).group(1)) for k in ("VmRSS", "VmHWM")}


# ------------------------------------------------------------------ comparison helpers
def both(method: str, path: str, **kw) -> tuple[httpx.Response, httpx.Response]:
    kw.setdefault("timeout", 300)
    out = []
    for base in (PY_URL, RS_URL):
        with httpx.Client(base_url=base, follow_redirects=False) as c:
            out.append(c.request(method, path, **kw))
    return out[0], out[1]


def pdf_info(data: bytes) -> tuple[int, str]:
    pdf = pypdfium2.PdfDocument(data)
    text = "\n".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))
    return len(pdf), text


def docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode()
    return re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", xml))


def same_headers(name: str, rp: httpx.Response, rr: httpx.Response, keys: list[str]):
    diff = {k: (rp.headers.get(k), rr.headers.get(k)) for k in keys if rp.headers.get(k) != rr.headers.get(k)}
    check(f"{name}: headers {keys}", not diff, f"{diff}")


def compare_basic(name: str, rp: httpx.Response, rr: httpx.Response, body: bool = True):
    ok = check(f"{name}: status {rp.status_code}", rp.status_code == rr.status_code, f"py={rp.status_code} rs={rr.status_code}")
    multipart = rp.headers.get("content-type", "").startswith("multipart/byteranges; boundary=")
    same_headers(name, rp, rr, ["allow", "location", "content-range", "accept-ranges"] + ([] if multipart else ["content-type"]))
    if body:
        check(f"{name}: body", rp.content == rr.content, f"py={rp.content[:300]!r}\n     rs={rr.content[:300]!r}")
    return ok


def compare_render(name: str, body=None, raw: bytes | None = None, headers: dict | None = None) -> dict | None:
    h = {"Authorization": f"Bearer {KEY}"} | (headers or {})
    if raw is not None:
        rp, rr = both("POST", "/render", content=raw, headers=h)
    else:
        rp, rr = both("POST", "/render", json=body, headers=h)
    if not check(f"{name}: status {rp.status_code}", rp.status_code == rr.status_code,
                 f"py={rp.status_code} {rp.text[:200]} rs={rr.status_code} {rr.text[:200]}"):
        return None
    same_headers(name, rp, rr, ["content-type"])
    if not rp.headers.get("content-type", "").startswith("application/json"):
        check(f"{name}: body", rp.content == rr.content, f"py={rp.text[:200]!r} rs={rr.text[:200]!r}")
        return None
    jp, jr = rp.json(), rr.json()
    check(f"{name}: JSON keys", list(jp) == list(jr), f"py={list(jp)} rs={list(jr)}")
    for k in jp:
        if k == "outputs":
            continue
        check(f"{name}: {k}", jp.get(k) == jr.get(k), f"\n--- py:\n{jp.get(k)}\n--- rs:\n{jr.get(k)}")
    op, orr = jp.get("outputs", []), jr.get("outputs", [])
    check(f"{name}: outputs", [(list(o), o["name"], o["mime"]) for o in op] == [(list(o), o["name"], o["mime"]) for o in orr],
          f"py={[(list(o), o['name']) for o in op]} rs={[(list(o), o['name']) for o in orr]}")
    for a, b in zip(op, orr):
        da, db = base64.b64decode(a["b64"]), base64.b64decode(b["b64"])
        if a["mime"] == "application/pdf":
            ia, ib = pdf_info(da), pdf_info(db)
            check(f"{name}: {a['name']} pages={ia[0]} + text", ia == ib, f"py={ia[0]} rs={ib[0]} pages; text equal={ia[1] == ib[1]}")
        elif a["mime"].endswith("wordprocessingml.document"):
            check(f"{name}: {a['name']} docx text", docx_text(da) == docx_text(db))
        else:
            check(f"{name}: {a['name']} bytes", da == db)
    return jp


# ------------------------------------------------------------------ tests
def simple(body: str) -> str:
    return "\\documentclass{article}\n\\begin{document}\n%s\n\\end{document}\n" % body


def test_health_panel_routing():
    rp, rr = both("GET", "/health")
    compare_basic("health", rp, rr)
    rp, rr = both("GET", "/docview/panel.js")
    compare_basic("panel.js", rp, rr)
    same_headers("panel.js", rp, rr, ["etag", "last-modified", "cache-control", "content-length"])
    for rng in ("bytes=0-9", "bytes=-20", "bytes=100-", "bytes=0-9,5-30,100-109", "items=1", "bytes=999999-",
                "bytes=5-2", "bytes=x-y", "bytes= 1_0 - 2_0", "Bytes =0-9", "bytes=+5-9", "bytes=0-0,-1", "nonsense"):
        rp, rr = both("GET", "/docview/panel.js", headers={"Range": rng})
        multipart = rp.headers.get("content-type", "").startswith("multipart/")
        compare_basic(f"panel.js Range {rng}", rp, rr, body=not multipart)
        if multipart:
            bp = rp.headers["content-type"].split("boundary=")[1]
            br = rr.headers["content-type"].split("boundary=")[1]
            check(f"panel.js Range {rng}: multipart body", rp.content.replace(bp.encode(), b"B") == rr.content.replace(br.encode(), b"B")
                  and rp.headers["content-length"] == rr.headers["content-length"])
    etag = rp.headers.get("etag")
    for ir in (etag, '"nope"', "W/" + (etag or "")):
        rp, rr = both("GET", "/docview/panel.js", headers={"Range": "bytes=0-9", "If-Range": ir or ""})
        compare_basic(f"panel.js If-Range {ir}", rp, rr)
    cases = [("GET", "/render"), ("POST", "/health"), ("HEAD", "/health"), ("PUT", "/docview/panel.js"),
             ("GET", "/nope"), ("GET", "/health/"), ("GET", "/render/"), ("GET", "/docview/preview/abc%2Fdef"),
             ("GET", "/health%0A"), ("GET", "/docview/preview/"), ("GET", "/docview/preview/abcdef12/?x=1"),
             ("DELETE", "/docview/preview/abcdef12"), ("GET", "/"), ("GET", "/docview/panel.js/")]
    for m, p in cases:
        rp, rr = both(m, p, headers={"Host": "docs.example.test"})
        compare_basic(f"{m} {p}", rp, rr)
    rp, rr = both("GET", "/health/", headers={"Host": "docs.example.test", "X-Forwarded-Proto": "https"})
    compare_basic("GET /health/ (X-Forwarded-Proto)", rp, rr)


def test_render_no_build():
    compare_render("auth: no header", {"kind": "markdown", "source": "x"}, headers={"Authorization": ""})
    compare_render("auth: wrong key", {"kind": "markdown", "source": "x"}, headers={"Authorization": "Bearer nope"})
    compare_render("auth: non-ASCII header", {"kind": "markdown", "source": "x"},
                   headers={"Authorization": "Bearer t\u00e9st".encode("latin-1")})
    compare_render("bad JSON", raw=b"notjson")
    compare_render("JSON list", raw=b"[1]")
    compare_render("empty object", {})
    compare_render("formats as string", {"kind": "latex", "source": "x", "formats": "pdf"})
    compare_render("formats as number", {"kind": "latex", "source": "x", "formats": 5})
    compare_render("filename as number", {"kind": "latex", "source": "x", "filename": 5})
    compare_render("source as list", {"kind": "latex", "source": ["x"]})
    compare_render("bad kind + source list", {"kind": "bad", "source": ["x"]})
    compare_render("blank source", {"kind": "latex", "source": " \t\n "})
    compare_render("oversize input", {"kind": "markdown", "source": "a" * 400_001})
    compare_render("oversize input (non-ASCII)", {"kind": "latex", "source": "é" * 400_001})
    compare_render("md only", {"kind": "markdown", "source": "# Hi\n", "formats": ["md", "bogus", "md"],
                               "filename": "../../etc/Résumé — v2.MD"})
    compare_render("formats as dict", {"kind": "markdown", "source": "x", "formats": {"md": 1}, "filename": "  ..  "})
    compare_render("UTF-16 body", raw=json.dumps({"kind": "markdown", "source": "ü", "formats": ["md"]}).encode("utf-16"))
    compare_render("UTF-8 BOM body", raw=b"\xef\xbb\xbf" + json.dumps({"kind": "markdown", "source": "x", "formats": ["md"]}).encode())


def test_render_builds():
    jp = compare_render("markdown pdf+docx+tex+md", {
        "kind": "markdown", "title": "Parity report", "filename": "Report.pdf", "formats": ["pdf", "docx", "tex", "md"],
        "source": "# Report\n\nSome **bold**, *italic*, `code`, a [link](https://example.org) and $e^{i\\pi}+1=0$.\n\n"
                  "| a | b |\n|---|---|\n| 1 | 2 |\n\n- café — naïve ✓\n"})
    if jp and jp.get("outputs"):
        FIXTURES["aaaaaaaa-0003"]["data"] = base64.b64decode(jp["outputs"][0]["b64"])
    compare_render("markdown docx, non-string title", {"kind": "markdown", "title": [1, "a", None, 2.5, True],
                                                       "source": "Body text.", "formats": ["docx"]})
    compare_render("markdown pdf error", {"kind": "markdown", "source": "Text \\undefinedfoo{x} here.\n", "formats": ["pdf"]})
    compare_render("valid LaTeX", {"kind": "latex", "source": simple("Hello \\textbf{world}. $\\int_0^1 x\\,dx$"),
                                   "formats": ["pdf", "tex"], "filename": "hello"})
    compare_render("jake_resume.tex", {"kind": "latex", "source": JAKE, "formats": ["pdf", "tex", "docx"], "filename": "jake.tex"})
    errs = {
        "typo": simple("Hello\n{\\footsizem small text}"),
        "missing package": "\\documentclass{article}\n\\usepackage{hyperef}\n\\begin{document}x\\end{document}\n",
        "custom class": JAKE.replace("{article}", "{resume}"),
        "unclosed brace": JAKE.replace(r"\resumeItem{Developed a REST API", r"\resumeItem{Developed a REST API {", 1),
        "too many braces": simple("Text}} more"),
        "color w/o xcolor": simple("{\\color{blue} blue}"),
        "undefined env": simple("\\begin{itemze}\\item x\\end{itemze}"),
        "internal macro": simple("\\@foo"),
        "unicode fallback": simple("Done ✓ — naïve café → résumé"),
    }
    for n, src in errs.items():
        compare_render(f"LaTeX {n}", {"kind": "latex", "source": src})
    compare_render("forbidden: \\input{/etc/passwd} + \\write18", {"kind": "latex", "source": simple(
        "\\immediate\\write18{touch /work/pwned}\\input{/etc/passwd}")})
    jp = compare_render("forbidden: shell-escape / home / passwd probes", {"kind": "latex", "formats": ["pdf"], "source": simple(
        "\\immediate\\write18{touch /work/pwned}\\IfFileExists{pwned}{SHELL}{noshell} "
        "\\IfFileExists{/home}{HOME}{nohome} \\IfFileExists{/etc/passwd}{PASSWD}{nopasswd} "
        "\\IfFileExists{/proc/1/environ}{\\input{/proc/1/environ}}{noenviron}")})
    if jp and jp.get("ok"):
        text = pdf_info(base64.b64decode(jp["outputs"][0]["b64"]))[1]
        check("sandbox probes (python == rust): noshell nohome nopasswd, no canary",
              all(w in text for w in ("noshell", "nohome", "nopasswd")) and "do-not-leak" not in text and "DOCS_API_KEY" not in text,
              text[:300])


def inspect_sandbox(tag: str) -> dict:
    """The bwrap process the service started for the running build: environment, open fds, session."""
    parent = procs[tag].pid
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            if int(fields[1]) != parent or b"bwrap" not in Path(f"/proc/{pid}/cmdline").read_bytes():
                continue
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            fds = sorted(int(f) for f in os.listdir(f"/proc/{pid}/fd"))
            targets = {f: os.readlink(f"/proc/{pid}/fd/{f}") for f in fds}
            sid, pgrp = int(fields[3]), int(fields[2])
            status = Path(f"/proc/{pid}/status").read_text()
            sig = {k: re.search(rf"^{k}:\s+(\S+)", status, re.M).group(1) for k in ("SigBlk", "SigIgn", "NoNewPrivs")}
            return {"env": sorted(e.decode() for e in env if e), "fds": fds, "targets": targets,
                    "fd_kinds": sorted({re.sub(r"\[\d+\]", "", t) for t in targets.values()}),
                    "own_session": sid == int(pid), "own_group": pgrp == int(pid), "sig": sig,
                    "cmdline": Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")}
        except (OSError, ValueError):
            continue
    return {}


def test_timeout_and_live_sandbox():
    body = {"kind": "latex", "source": simple("\\def\\x{\\x}\\x"), "formats": ["pdf"]}
    seen = {}
    out = {}
    for tag, url in (("py", PY_URL), ("rs", RS_URL)):
        def go():
            out[tag] = httpx.post(url + "/render", json=body, headers={"Authorization": f"Bearer {KEY}"}, timeout=300)
        t = threading.Thread(target=go)
        t0 = time.monotonic()
        t.start()
        time.sleep(3)
        seen[tag] = inspect_sandbox(tag)
        t.join()
        out[tag + "_s"] = time.monotonic() - t0
    rp, rr = out["py"], out["rs"]
    check("timeout: status", rp.status_code == rr.status_code == 200, f"{rp.status_code} {rr.status_code}")
    check("timeout: JSON equal", rp.json() == rr.json(), f"py={rp.json()}\n     rs={rr.json()}")
    check("timeout: took ~90 s on both", 85 < out["py_s"] < 110 and 85 < out["rs_s"] < 110, f"py={out['py_s']:.1f} rs={out['rs_s']:.1f}")
    py, rs = seen["py"], seen["rs"]
    print(f"     live sandbox py: env={py.get('env')} fds={py.get('fds')} {py.get('fd_kinds')}")
    print(f"     live sandbox rs: env={rs.get('env')} fds={rs.get('fds')} {rs.get('fd_kinds')}")
    check("live sandbox: found the bwrap process of both", bool(py) and bool(rs))
    check("live sandbox: bwrap env is exactly PATH+LANG on both", py.get("env") == rs.get("env") ==
          ["LANG=C.UTF-8", "PATH=/usr/bin:/bin"], f"py={py.get('env')} rs={rs.get('env')}")
    # 0 = /dev/null, 1-2 = output (asyncio uses a socketpair, Rust a pipe), 3-4 = bwrap's own eventfd/signalfd;
    # nothing else: the systemd listening socket (fd 3 of the Rust service here) and log files must not leak in
    kinds = lambda d: [re.sub(r"\[\d+\]", "", d.get("targets", {}).get(f, "")) for f in d.get("fds", [])]
    check("live sandbox: same fds, nothing inherited", py.get("fds") == rs.get("fds") == [0, 1, 2, 3, 4]
          and kinds(rs)[:3] == ["/dev/null", "pipe:", "pipe:"] and kinds(py)[:3] == ["/dev/null", "socket:", "socket:"]
          and sorted(kinds(rs)[3:]) == sorted(kinds(py)[3:]) == ["anon_inode:[eventfd]", "anon_inode:[signalfd]"],
          f"py={kinds(py)} rs={kinds(rs)}")
    check("live sandbox: own session + process group", py.get("own_session") and rs.get("own_session")
          and py.get("own_group") and rs.get("own_group"))
    check("live sandbox: same signal mask/ignored set", py.get("sig") == rs.get("sig"), f"py={py.get('sig')} rs={rs.get('sig')}")
    norm = lambda c: [re.sub(rb"/doc-[a-z0-9_]{8}", b"/doc-X", x).replace(b"env-py", b"env").replace(b"env-rs", b"env")
                      .replace(b"work-py", b"work").replace(b"work-rs", b"work") for x in (c or [])]
    check("live sandbox: identical bwrap command line", norm(py.get("cmdline")) == norm(rs.get("cmdline")),
          f"\npy={norm(py.get('cmdline'))}\nrs={norm(rs.get('cmdline'))}")


def test_preview():
    ck = {"Cookie": f"token={GOOD_TOKEN}"}
    for fid, name in [("aaaaaaaa-0003", "pdf passthrough"), ("aaaaaaaa-0001", "docx -> pdf"),
                      ("aaaaaaaa-0002", "pptx (upper-case ext) -> pdf"), ("aaaaaaaa-0009", "xlsx via meta.name -> pdf"),
                      ("AAAAAAAA-000D", "docx cache hit")]:
        rp, rr = both("GET", f"/docview/preview/{fid}", headers=ck)
        compare_basic(f"preview {name}", rp, rr, body=False)
        same_headers(f"preview {name}", rp, rr, ["cache-control", "x-content-type-options", "content-security-policy",
                                                 "cross-origin-resource-policy", "accept-ranges"])
        if rp.status_code == 200 and rr.status_code == 200:
            a, b = pdf_info(rp.content), pdf_info(rr.content)
            check(f"preview {name}: pages={a[0]} + text", a == b, f"py={a[0]} rs={b[0]}; text equal={a[1] == b[1]}")
            check(f"preview {name}: content-length header", int(rr.headers["content-length"]) == len(rr.content))
    rp, rr = both("GET", "/docview/preview/aaaaaaaa-0001", headers=ck | {"Range": "bytes=0-99"})
    compare_basic("preview range 0-99", rp, rr, body=False)
    check("preview range 0-99: length", len(rp.content) == len(rr.content) == 100)
    cp = sorted(p.name for p in (SC / "env-py" / "preview-cache").iterdir())
    cr = sorted(p.name for p in (SC / "env-rs" / "preview-cache").iterdir())
    check("preview cache: same entries", cp == cr and all(n.endswith(".pdf") for n in cr), f"py={cp} rs={cr}")
    cases = [("aaaaaaaa-0004", ck, "txt -> 415"), ("aaaaaaaa-0005", ck, "meta 403 -> 404"),
             ("aaaaaaaa-0006", ck, "meta 500 -> 502"), ("aaaaaaaa-0007", ck, "content 404"),
             ("aaaaaaaa-0008", ck, "too large -> 413"), ("aaaaaaaa-000a", ck, "meta not JSON -> 500"),
             ("aaaaaaaa-000b", ck, "empty filename -> 415"), ("aaaaaaaa-000c", ck, "numeric filename -> 500"),
             ("aaaaaaaa-0099", ck, "unknown -> 404"), ("aaaaaaaa-0001", {}, "no cookie -> 401"),
             ("aaaaaaaa-0001", {"Cookie": "token=sk-123"}, "sk- token -> 401"),
             ("aaaaaaaa-0001", {"Cookie": "token=llm_x"}, "llm_ token -> 401"),
             ("aaaaaaaa-0001", {"Cookie": "token=wrong"}, "wrong token -> 404"),
             ("aaaaaaaa-0003", {"Cookie": f'a=b; token="{GOOD_TOKEN}"'}, "quoted cookie"),
             ("aaaaaaaa-0003", {"Cookie": f"token=x; token={GOOD_TOKEN}"}, "last cookie wins"),
             ("aaaaaaaa-0003", {"Cookie": "token=t\u00e9".encode("latin-1")}, "non-ASCII token -> 500"),
             ("xyz", ck, "bad id -> 400"), ("abcdef12%0A", {}, "id + newline, no cookie -> 401"),
             ("abcdef12%0A", ck, "id + newline -> 500"), ("a" * 65, ck, "id too long -> 400")]
    for fid, h, name in cases:
        rp, rr = both("GET", f"/docview/preview/{fid}", headers=h)
        compare_basic(f"preview {name}", rp, rr, body=rp.headers.get("content-type") != "application/pdf")
    check("preview: session cookie forwarded as Bearer", f"Bearer {GOOD_TOKEN}" in SEEN_AUTH)


def test_sandbox_argv():
    """Every tool's bwrap command line: Python's sandbox._bwrap (run() intercepted) vs `llm-docs sandbox-argv`."""
    envd = SC / "env-argv"
    if envd.exists():
        shutil.rmtree(envd)
    envd.mkdir()
    (envd / "texlive").symlink_to(REAL_ENVS / "texlive")
    (envd / "bin").symlink_to(REAL_ENVS / "bin")
    work = SC / "work-argv"
    work.mkdir(exist_ok=True)
    code = r"""
import asyncio, json, sys
sys.path.insert(0, sys.argv[1])
import sandbox
plans = {}
async def fake_run(work, argv, timeout, net=False, rw_extra=None, env=None, ro_extra=None, overlay=None):
    plans[cur] = {"argv": sandbox._bwrap(work, argv, net, rw_extra or [], ro_extra, env, overlay), "timeout": timeout}
    return sandbox.Result(0, "")
sandbox.run = fake_run
from pathlib import Path
w = Path(sys.argv[2])
async def main():
    global cur
    for e in ("pdflatex", "xelatex", "lualatex"):
        cur = f"latexmk_{e}"; await sandbox.latexmk(w, "main.tex", e)
    cur = "tectonic"; await sandbox.tectonic(w, "main.tex")
    cur = "pandoc"; await sandbox.pandoc(w, ["main.md", "-o", "main.docx"])
    cur = "pandoc_pdf"; await sandbox.pandoc(w, ["main.md", "-o", "main.docx"], pdf=True)
    cur = "soffice"; await sandbox.soffice_to_pdf(w, "input.docx")
    cur = "texlive_setup"; await sandbox.texlive_setup()
asyncio.run(main())
print(json.dumps(plans))
"""
    env = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin", "DOCS_ENV": str(envd), "DOCS_WORK": str(work)}
    py = json.loads(subprocess.run([str(PY), "-c", code, str(DOCS_SRC), str(work)], env=env, capture_output=True,
                                   text=True, check=True).stdout)
    py_conf = (envd / "fontconfig" / "fonts.conf").read_text()
    (envd / "fontconfig" / "fonts.conf").unlink()
    rs = json.loads(subprocess.run([str(RUST_BIN), "sandbox-argv", str(work)], env=env, capture_output=True,
                                   text=True, check=True).stdout)
    def norm(p):
        fix = lambda a: "WORK" if a == str(work) or re.search(r"/doc-[a-z0-9_]{8}$", a) else a
        return {"argv": [fix(a) for a in p["argv"]], "timeout": p["timeout"]}
    for k in py:
        check(f"sandbox argv: {k}", norm(py[k]) == norm(rs.get(k, {"argv": [], "timeout": 0})),
              f"\npy={norm(py[k])}\nrs={rs.get(k)}")
    check("sandbox: Python wrote its fonts.conf template", "written by services/docs/sandbox.py" in py_conf)


def test_latex_corpus():
    """latex.py vs latex.rs on many sources/logs (mutated templates, real logs from failed builds, edge cases)."""
    sys.path.insert(0, str(DOCS_SRC))
    os.environ.setdefault("DOCS_API_KEY", KEY)
    import latex as L
    os.environ["DOCS_ENV"], os.environ["DOCS_WORK"] = str(SC / "env-py"), str(SC / "work-corpus")
    import app as A  # noqa: E402  (tex_errors, safe_name, installed_tex_files)
    rnd = random.Random(7)
    srcs = [JAKE, simple("x"), "", "%!TEX program = LuaLaTeX\n", "  % ! TEX TS-program = XeLaTeX\n\\usepackage{fontspec}",
            "\\usepackage[opt]{luatexja-fontspec}", "\\usepackage{xfontspec}", "\\usepackage{fontspec2}",
            "\\setotherlanguages{x}", "\\setotherlanguage", "\\directlua_", "\\directlua1", "\\directlua²",
            "\\documentclass[a4]{ltjsarticle}", "\\documentclass{ctexart}", "100\\% done % comment\n\\\\% c2\n\\\\\\%",
            "\\verb|{|\\verb*+}+\\lstinline!{!", "\\begin{verbatim}\n{\n\\end{verbatim}\n}", "a{\n" * 6,
            "}}}}}", "\\begin{filecontents*}{x}\n{\n\\end{filecontents*}\n{", "\\verb{x{", "\\verb*{a}*",
            "Ünïcödé {ç} \x1c{ \u2028 }\r\n{\x0b}", "\\newcommand{\\foo}{x}\\def\\barbaz{y}\\let\\qux=\\relax"]
    for _ in range(40):
        s = list(JAKE)
        for _ in range(rnd.randint(1, 6)):
            i = rnd.randrange(len(s))
            op = rnd.random()
            if op < 0.4:
                del s[i]
            elif op < 0.8:
                s.insert(i, rnd.choice("{}[]\\%$&#_^~\nxé✓"))
            else:
                s[i] = rnd.choice("{}\\%")
        srcs.append("".join(s))
    logs = [""]
    # real TeX logs: compile broken documents with the Python sandbox (one at a time, scratch dirs only)
    import sandbox as S
    broken = [simple("Hello\n{\\footsizem small text}"), simple("{\\color{blue} x}"), simple("Text}} more"),
              "\\documentclass{article}\n\\usepackage{hyperef}\n\\begin{document}x\\end{document}\n",
              JAKE.replace("{article}", "{resume}"), JAKE.replace("Developed a REST API", "Developed a REST API {", 1),
              simple("\\begin{itemze}\\item x\\end{itemze}"), simple("$x^2^3$ a_b & c # d \\\\"),
              simple("\\includegraphics{photo.png}"), simple("Done ✓"),
              "\\documentclass{article}\n\\usepackage{enumitem}\n\\begin{document}\n"
              "\\begin{itemize}[leftmargin=0.15in, label={]\n\n\\item one\n\\end{itemize}\n\\end{document}\n"]
    for src in broken:
        for eng in ("pdflatex", "xelatex"):
            w = S.work_dir()
            try:
                (w / "main.tex").write_text(src)
                r = asyncio.run(S.latexmk(w, "main.tex", eng))
                logs.append(((w / "main.log").read_text("utf-8", "replace") if (w / "main.log").exists() else "") + r.out)
                srcs.append(src)
            finally:
                S.cleanup(w)
    logs += [
        "./main.tex:3: Undefined control sequence.\nl.3 \\footsizem\n                   small text}\n",
        "! LaTeX Error: File `hyperef.sty' not found.\n\nType X to quit or <RETURN> to proceed,\n"
        "or enter new name. (Default extension: sty)\n\nEnter file name: \n! Emergency stop.\n<read *> \n",
        "./main.tex:8: LaTeX Error: File `resume.cls' not found.\n",
        "./main.tex:4: LaTeX Error: Environment itemze undefined.\n\nSee the LaTeX manual\n\nl.4 \\begin{itemze}\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\@foo\n\n",
        "./main.tex:3: Undefined control sequence.\n<argument> \\faGithubb\n\nl.3 x\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\resumeItem\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\pdfgentounicode\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\textcolor\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\mintinline\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\cellcolor\n",
        "./main.tex:3: Undefined control sequence.\nl.3 \\cventry\n",
        "./main.tex:9: Undefined control sequence.\n",
        "./main.tex:12: Undefined control sequence.\nl.12 x \\\\\n",
        "Runaway argument?\n{Developed a REST API {\n! File ended while scanning use of \\resumeItem.\n<inserted text> \n\\par \n",
        "./main.tex:4: Paragraph ended before \\enit@itemize was complete.\n<to be read again> \n\\par \nl.4 \n",
        "./main.tex:3: Argument of \\@sect has an extra }.\n",
        "./main.tex:3: Too many }'s.\nl.3 Text}\n} more\n",
        "/usr/share/texmf/tex/latex/foo/foo.sty:12: Package foo Error: broken.\n\nl.12 \n",
        "./tikzlibrarytopaths.code.tex:5: Missing $ inserted.\n",
        "./main.tex:5: Package fontspec Error: The font \"Fooo\" cannot be found.\n",
        "! Font \\x=foo at 10pt not loadable: Metric (TFM) file not found.\n",
        "./main.tex:2: LaTeX Error: Unicode character ✓ (U+2713)\n               not set up for use with LaTeX.\n",
        "! Package luacode Error: requires LuaTeX.\n", "This package requires either XeTeX or LuaTeX.\n",
        "Missing character: There is no ✓ (U+2713) in font lmroman10-regular!\n"
        "Missing character: There is no ✓ in font x!\nMissing character: There is no ab (U+0041) in font\n",
        "./main.tex:٣: Undefined control sequence.\nl.٣ \\foo\n", "! ==> Fatal error occurred\n",
        "./main.tex:7: LaTeX Error: Option clash for package xcolor.\n",
        "./main.tex:7: LaTeX Error: \\begin{itemize} on input line 3 ended by \\end{document}.\n",
        "./main.tex:7: LaTeX Error: Command \\foo already defined.\n               Or name \\end... illegal.\n",
        "x\n" * 60,
    ]
    for g in ("¹", "\u0301", "\u2003"):
        logs.append(f"./main.tex:3: Undefined control sequence.\nl.3 \\usepackage{{fontawesome5{g}}}\\faFoo\n")
    cases = []
    for i, log in enumerate(logs):
        for src in (srcs[i % len(srcs)], srcs[(i * 7 + 3) % len(srcs)], JAKE):
            for eng, tried in (("pdflatex", ["pdflatex"]), ("xelatex", ["pdflatex", "xelatex"])):
                cases.append({"src": src, "log": log, "engine": eng, "tried": tried})
    for src in srcs:
        cases.append({"src": src, "log": "", "engine": "pdflatex", "tried": []})
    inst = A.installed_tex_files()
    out = subprocess.run([str(RUST_BIN), "latex-check"], input="\n".join(json.dumps(c) for c in cases) + "\n",
                         env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "DOCS_ENV": str(SC / "env-py")},
                         capture_output=True, text=True, check=True).stdout.rstrip("\n").split("\n")
    bad = 0
    for c, line in zip(cases, out):
        r = json.loads(line)
        want = {"pick_engine": L.pick_engine(c["src"]), "fallback": L.fallback_engine(c["engine"], c["log"]),
                "brace": L.brace_problems(c["src"]), "missing": L.missing_chars(c["log"]),
                "strip": L.strip_comments(c["src"]),
                "explain": L.explain(c["log"], c["src"], c["engine"], inst, c["tried"]),
                "tex_errors": A.tex_errors(c["log"]), "safe_name": A.safe_name(c["src"])}
        for k, v in want.items():
            if r[k] != v:
                bad += 1
                if bad <= 5:
                    print(f"     mismatch {k}: src={c['src'][:60]!r} log={c['log'][:80]!r}\n     py={v!r}\n     rs={r[k]!r}")
    check(f"latex.py vs latex.rs: {len(cases)} cases x 8 functions", bad == 0 and len(out) == len(cases), f"{bad} mismatches")


def test_logs():
    def lines(tag):
        p = SC / f"root-{tag}" / "logs" / "docs.jsonl"
        raw = p.read_text().splitlines() if p.exists() else []
        return raw, [{k: v for k, v in json.loads(l).items() if k not in ("ms", "ts")} for l in raw]
    rp, jp = lines("py")
    rr, jr = lines("rs")
    check(f"docs.jsonl: {len(jp)} events, same fields/values (except ms, ts)", jp == jr, f"py={jp[:3]}\n     rs={jr[:3]}")
    fmt = lambda l: re.sub(r'"(ms|ts)": ("[^"]*"|\d+)', r'"\1": X', l)
    check("docs.jsonl: same formatting (json.dumps style)", [fmt(l) for l in rp] == [fmt(l) for l in rr],
          f"py={rp[:1]}\n     rs={rr[:1]}")
    ts = re.compile(r'"ts": "\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d{4}"\}$')
    check("docs.jsonl: ts format", all(ts.search(l) for l in rr))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-timeout", action="store_true", help="skip the 2 x 90 s timeout build")
    ap.add_argument("-k", default="")
    args = ap.parse_args()
    SC.mkdir(parents=True, exist_ok=True)
    if not RUST_BIN.exists():
        raise SystemExit(f"build first: cd rust && cargo build --release -p llm-docs ({RUST_BIN})")
    make_fixtures()
    mock = start_mock()
    start_services()
    mem0 = {t: rss(t) for t in procs}
    try:
        tests = [test_health_panel_routing, test_render_no_build, test_render_builds, test_preview, test_logs,
                 test_sandbox_argv, test_latex_corpus]
        if not args.skip_timeout:
            tests.insert(3, test_timeout_and_live_sandbox)
        for t in tests:
            if args.k in t.__name__:
                print(f"--- {t.__name__}", flush=True)
                try:
                    t()
                except Exception as e:  # a crash in one group must not hide the others
                    import traceback
                    check(f"{t.__name__} crashed", False, traceback.format_exc())
        mem1 = {t: rss(t) for t in procs}
    finally:
        stop_services()
        mock.shutdown()
    print(f"RSS idle after start (kB): python={mem0['py']['VmRSS']} rust={mem0['rs']['VmRSS']}")
    print(f"RSS after the run (kB):    python={mem1['py']['VmRSS']} rust={mem1['rs']['VmRSS']}")
    print(f"RSS peak (VmHWM, kB):      python={mem1['py']['VmHWM']} rust={mem1['rs']['VmHWM']}")
    fails = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(fails)} passed, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
