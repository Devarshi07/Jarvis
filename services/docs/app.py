"""Document service for the private LLM (127.0.0.1:8003).

  POST /render                 (internal; DOCS_API_KEY) build documents for the Open WebUI "Documents" tool:
                               Markdown -> PDF / DOCX, LaTeX -> PDF (+ DOCX). Returns the files base64-encoded;
                               the tool stores them as the user's own Open WebUI files.
  GET  /docview/preview/<id>   (public via Funnel) the user's Open WebUI file as a PDF for the side panel.
                               Word/PowerPoint/Excel/ODF/RTF are converted with LibreOffice (cached); PDFs pass
                               through. The user's own session cookie is forwarded to Open WebUI, which checks
                               that the file is theirs, so this service never decides access itself.
  GET  /docview/panel.js       the right-hand file panel, loaded into Open WebUI by /static/loader.js

All conversions run in a bubblewrap sandbox (see sandbox.py).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

import latex
import sandbox

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
WEBUI = os.environ.get("OPENWEBUI_URL", "http://127.0.0.1:8080")
API_KEY = os.environ["DOCS_API_KEY"]
STATIC = Path(__file__).parent / "static"
CACHE = sandbox.ENVS / "preview-cache"
CACHE_MAX_BYTES = 500_000_000
LOG = ROOT / "logs" / "docs.jsonl"
MAX_SOURCE = 400_000                    # characters of Markdown/LaTeX per request
MAX_FILE = 30_000_000                   # bytes of an uploaded file to preview
OFFICE = {".docx", ".doc", ".odt", ".rtf", ".pptx", ".ppt", ".odp", ".xlsx", ".xls", ".ods"}
FILE_ID = re.compile(r"^[0-9a-fA-F-]{8,64}$")

webui: httpx.AsyncClient
tex_slots = asyncio.Semaphore(2)        # TeX / Pandoc runs at once
LATEX_BUDGET = 150                      # seconds for all engine attempts of one compile_latex call
lo_slot = asyncio.Semaphore(1)          # LibreOffice shares one profile directory


@asynccontextmanager
async def lifespan(app: FastAPI):
    global webui
    CACHE.mkdir(parents=True, exist_ok=True)
    webui = httpx.AsyncClient(base_url=WEBUI, timeout=httpx.Timeout(10, read=60))
    yield
    await webui.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def log(event: dict) -> None:
    event["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        with LOG.open("a") as f:
            f.write(json.dumps(event) + "\n")
    except OSError:
        pass


def safe_name(name: str, default: str = "document") -> str:
    stem = re.sub(r"\.(pdf|docx|tex|md|markdown)$", "", (name or "").strip(), flags=re.I)
    stem = re.sub(r"[^\w\-. ]+", "", stem, flags=re.UNICODE).strip(" .")[:80]
    return stem or default


def tex_errors(log_text: str, limit: int = 3500) -> str:
    """The useful part of a TeX log: error lines with a little context, for the model to fix its source."""
    lines = log_text.splitlines()
    keep: list[str] = []
    for i, ln in enumerate(lines):
        if ln.startswith("!") or "error:" in ln.lower() or "Undefined control sequence" in ln or ln.startswith("l."):
            keep.extend(lines[max(0, i - 1): i + 3])
    text = "\n".join(dict.fromkeys(keep)) or "\n".join(lines[-40:])
    return text[-limit:]


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


_installed: set[str] | None = None


def installed_tex_files() -> set[str]:
    """Names of the installed .sty/.cls files (from TeX Live's ls-R), for "did you mean" hints."""
    global _installed
    if _installed is None:
        year = sandbox.texlive_year()
        names: set[str] = set()
        if year:
            try:
                text = (sandbox.TEXLIVE / year / "texmf-dist" / "ls-R").read_text("utf-8", "replace")
                names = set(re.findall(r"^([\w.+-]+\.(?:sty|cls))$", text, re.M))
            except OSError:
                pass
        _installed = names
    return _installed


async def build_latex(work: Path, source: str) -> tuple[bool, str, list[str]]:
    """Compile work/main.tex with TeX Live. Returns (ok, engine, messages): on failure the messages hold the
    explained error for the model, on success any warnings worth passing on (e.g. characters the font lacks)."""
    engine = latex.pick_engine(source)
    tried: list[str] = []
    deadline = time.monotonic() + LATEX_BUDGET
    while True:
        tried.append(engine)
        for f in work.iterdir():                    # a retry must not see the other engine's aux files
            if f.name != "main.tex":
                shutil.rmtree(f) if f.is_dir() else f.unlink()
        left = deadline - time.monotonic()
        r = await sandbox.latexmk(work, "main.tex", engine, timeout=max(10, min(90, left)))
        logf = work / "main.log"
        logtxt = logf.read_text("utf-8", "replace") if logf.exists() else ""
        if r.code == 0 and (work / "main.pdf").exists():
            warn = []
            missing = latex.missing_chars(logtxt)
            if missing:
                warn.append(f"The font has no glyph for {' '.join(missing)}; those characters are missing from the "
                            "PDF. Use LaTeX commands for symbols (e.g. \\checkmark from amssymb, \\faStar from "
                            "fontawesome5) or a font that has them.")
            return True, engine, warn
        if r.timed_out:
            return False, engine, [f"LaTeX did not compile with {latex.ENGINES[engine]}: it timed out (an endless "
                                   "loop or a very large document)."]
        nxt = latex.fallback_engine(engine, logtxt + "\n" + r.out)
        if nxt and nxt not in tried and deadline - time.monotonic() > 15:
            engine = nxt
            continue
        return False, engine, [latex.explain(logtxt or r.out, source, engine, installed_tex_files(), tried)]


# ------------------------------------------------------------------ /render (internal)
@app.post("/render")
async def render(request: Request):
    if not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {API_KEY}"):
        raise HTTPException(401, "bad key")
    body = await request.json()
    kind = body.get("kind")
    source = body.get("source") or ""
    formats = [f for f in body.get("formats") or ["pdf"] if f in ("pdf", "docx", "tex", "md")]
    name = safe_name(body.get("filename", ""))
    if kind not in ("markdown", "latex") or not source.strip() or not formats:
        raise HTTPException(400, "need kind=markdown|latex, source and formats")
    if len(source) > MAX_SOURCE:
        return JSONResponse({"ok": False, "error": f"source is too long ({len(source)} chars, max {MAX_SOURCE})"})

    work = sandbox.work_dir()
    t0 = time.monotonic()
    outputs, errors, warnings = [], [], []
    engine = None
    try:
        async with tex_slots:
            if kind == "latex":
                (work / "main.tex").write_text(source)
                if "pdf" in formats and sandbox.texlive_year():
                    ok, engine, msgs = await build_latex(work, source)
                    if ok:
                        outputs.append({"name": f"{name}.pdf", "mime": "application/pdf", "b64": b64(work / "main.pdf")})
                        warnings += msgs
                    else:
                        errors += msgs
                elif "pdf" in formats:
                    engine = "tectonic"
                    r = await sandbox.tectonic(work, "main.tex")
                    if (work / "main.pdf").exists() and r.code == 0:
                        outputs.append({"name": f"{name}.pdf", "mime": "application/pdf", "b64": b64(work / "main.pdf")})
                    else:
                        logtxt = (work / "main.log").read_text("utf-8", "replace") if (work / "main.log").exists() else ""
                        errors.append("LaTeX did not compile" + (" (timed out after 90 s)" if r.timed_out else "") +
                                      ":\n" + tex_errors(logtxt + "\n" + r.out))
                if "docx" in formats:
                    r = await sandbox.pandoc(work, ["main.tex", "-f", "latex", "-o", "main.docx"])
                    if (work / "main.docx").exists():
                        outputs.append({"name": f"{name}.docx", "b64": b64(work / "main.docx"),
                                        "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"})
                    else:
                        errors.append("Word conversion failed: " + r.out[-1500:])
                if "tex" in formats:
                    outputs.append({"name": f"{name}.tex", "mime": "text/x-tex", "b64": b64(work / "main.tex")})
            else:
                (work / "main.md").write_text(source)
                md_in = ["main.md", "-f", "markdown+tex_math_dollars+pipe_tables+raw_tex", "--standalone"]
                title = body.get("title")
                meta = ["-M", f"title={title}"] if title else []
                if "pdf" in formats:
                    r = await sandbox.pandoc(work, md_in + meta + [
                        "-o", "main.pdf", f"--pdf-engine={sandbox.pdf_engine()}", "-V", "geometry:margin=1in",
                        "-V", "colorlinks=true", "-V", "mainfont=DejaVu Serif", "-V", "sansfont=DejaVu Sans",
                        "-V", "monofont=DejaVu Sans Mono", "-V", "fontsize=11pt"], pdf=True)
                    if (work / "main.pdf").exists():
                        outputs.append({"name": f"{name}.pdf", "mime": "application/pdf", "b64": b64(work / "main.pdf")})
                    else:
                        errors.append("PDF build failed" + (" (timed out)" if r.timed_out else "") + ":\n" +
                                      tex_errors(r.out))
                if "docx" in formats:
                    r = await sandbox.pandoc(work, md_in + meta + ["-o", "main.docx"])
                    if (work / "main.docx").exists():
                        outputs.append({"name": f"{name}.docx", "b64": b64(work / "main.docx"),
                                        "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"})
                    else:
                        errors.append("Word build failed: " + r.out[-1500:])
                if "tex" in formats:
                    r = await sandbox.pandoc(work, md_in + meta + ["-t", "latex", "-o", "main.tex"])
                    if (work / "main.tex").exists():
                        outputs.append({"name": f"{name}.tex", "mime": "text/x-tex", "b64": b64(work / "main.tex")})
                if "md" in formats:
                    outputs.append({"name": f"{name}.md", "mime": "text/markdown", "b64": b64(work / "main.md")})
        log({"event": "render", "kind": kind, "formats": formats, "ok": not errors, "outputs": len(outputs),
             "chars": len(source), "engine": engine, "ms": int((time.monotonic() - t0) * 1000)})
        return {"ok": not errors, "outputs": outputs, "error": "\n\n".join(errors) or None,
                "engine": latex.ENGINES.get(engine, engine), "warning": "\n".join(warnings) or None}
    finally:
        sandbox.cleanup(work)


# ------------------------------------------------------------------ /docview (public)
def _token(request: Request) -> str:
    token = request.cookies.get("token", "")
    if not token or token.startswith(("sk-", "llm_")):
        raise HTTPException(401, "sign in to Open WebUI first")
    return token


def _trim_cache() -> None:
    files = sorted(CACHE.glob("*.pdf"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files)
    while files and total > CACHE_MAX_BYTES:
        p = files.pop(0)
        total -= p.stat().st_size
        p.unlink(missing_ok=True)


PREVIEW_HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                   "Content-Security-Policy": "frame-ancestors 'self' http://localhost:8080 http://127.0.0.1:8080", "Cross-Origin-Resource-Policy": "same-origin"}


@app.get("/docview/preview/{file_id}")
async def preview(file_id: str, request: Request):
    if not FILE_ID.match(file_id):
        raise HTTPException(400, "bad file id")
    auth = {"Authorization": f"Bearer {_token(request)}"}
    meta = await webui.get(f"/api/v1/files/{file_id}", headers=auth)
    if meta.status_code != 200:
        raise HTTPException(404 if meta.status_code in (401, 403, 404) else 502, "file not found")
    info = meta.json()
    filename = info.get("filename") or info.get("meta", {}).get("name") or "file"
    ext = Path(filename).suffix.lower()
    if ext != ".pdf" and ext not in OFFICE:
        raise HTTPException(415, "no PDF preview for this file type")

    r = await webui.get(f"/api/v1/files/{file_id}/content", headers=auth)
    if r.status_code != 200:
        raise HTTPException(404, "file not found")
    data = r.content
    if len(data) > MAX_FILE:
        raise HTTPException(413, "file too large to preview")
    if ext == ".pdf":
        return Response(data, media_type="application/pdf", headers=PREVIEW_HEADERS)

    digest = hashlib.sha256(data).hexdigest()
    cached = CACHE / f"{digest}.pdf"
    if not cached.exists():
        work = sandbox.work_dir()
        try:
            (work / "out").mkdir()
            src = work / f"input{ext}"
            src.write_bytes(data)
            async with lo_slot:
                res = await sandbox.soffice_to_pdf(work, src.name)
            out = work / "out" / "input.pdf"
            log({"event": "preview", "ext": ext, "ok": out.exists(), "bytes": len(data), "timed_out": res.timed_out})
            if not out.exists():
                raise HTTPException(422, "could not convert this file")
            tmp = cached.with_suffix(".part")
            shutil.copyfile(out, tmp)          # work dir is on /tmp (another filesystem): copy, then atomic rename
            tmp.replace(cached)
            _trim_cache()
        finally:
            sandbox.cleanup(work)
    else:
        os.utime(cached)
    return FileResponse(cached, media_type="application/pdf", headers=PREVIEW_HEADERS)


@app.get("/docview/panel.js")
async def panel_js():
    return FileResponse(STATIC / "panel.js", media_type="application/javascript",
                        headers={"Cache-Control": "no-cache"})


@app.get("/health")
async def health():
    return {"ok": True, "texlive": sandbox.texlive_year(), "tectonic": (sandbox.BIN / "tectonic").exists(),
            "pandoc": (sandbox.BIN / "pandoc").exists()}
