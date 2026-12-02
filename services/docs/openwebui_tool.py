"""
title: Documents
description: Create PDF and Word files from Markdown, and compile LaTeX to PDF. Results open in the side panel.
version: 1.1.0
"""
# Installed into Open WebUI's database as tool id "documents" by scripts/install_docs_tool.py.
# Source of truth is this file (services/docs/openwebui_tool.py); edit here and re-run the installer.
# The heavy lifting (sandboxed Pandoc / TeX Live) happens in services/docs (llm-docs.service, 127.0.0.1:8003).
# The finished files are stored as the user's own Open WebUI files, so only they (and admins) can open them.

import asyncio
import base64
import hashlib
import html
import io
import json
import os
import time
import uuid

import httpx
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from open_webui.models.files import FileForm, Files
from open_webui.storage.provider import Storage

ICONS = {"pdf": "PDF", "docx": "DOCX", "tex": "TEX", "md": "MD"}


class Tools:
    class Valves(BaseModel):
        docs_url: str = Field("http://127.0.0.1:8003", description="Document service (services/docs)")
        timeout: int = Field(240, description="Seconds to wait for a build")

    def __init__(self):
        self.valves = self.Valves()

    # ------------------------------------------------------------------ helpers
    async def _status(self, emitter, text: str, done: bool = False):
        if emitter:
            await emitter({"type": "status", "data": {"description": text, "done": done}})

    async def _render(self, payload: dict) -> dict:
        key = os.environ.get("DOCS_API_KEY", "")
        async with httpx.AsyncClient(timeout=self.valves.timeout) as c:
            r = await c.post(f"{self.valves.docs_url}/render", json=payload,
                             headers={"Authorization": f"Bearer {key}"})
        if r.status_code != 200:
            return {"ok": False, "outputs": [], "error": f"document service error {r.status_code}"}
        return r.json()

    async def _store(self, user: dict, out: dict) -> dict:
        data = base64.b64decode(out["b64"])
        fid = str(uuid.uuid4())
        name = out["name"]
        tags = {"OpenWebUI-User-Email": user.get("email", ""), "OpenWebUI-User-Id": user["id"],
                "OpenWebUI-User-Name": user.get("name", ""), "OpenWebUI-File-Id": fid}
        _, path = await asyncio.to_thread(Storage.upload_file, io.BytesIO(data), f"{fid}_{name}", tags)
        await Files.insert_new_file(user["id"], FileForm(
            id=fid, filename=name, path=path, data={"status": "completed"},
            meta={"name": name, "content_type": out["mime"], "size": len(data),
                  "file_hash": hashlib.sha256(data).hexdigest(), "data": {"source": "documents-tool"}}))
        return {"id": fid, "name": name, "mime": out["mime"], "size": len(data)}

    def _card(self, files: list[dict]) -> str:
        items = json.dumps(files)
        rows = "".join(
            f'<div class="row"><span class="badge">{ICONS.get(f["name"].rsplit(".", 1)[-1].lower(), "FILE")}</span>'
            f'<span class="name" title="{html.escape(f["name"])}">{html.escape(f["name"])}</span>'
            f'<span class="size">{max(1, f["size"] // 1024)} KB</span>'
            f'<button data-i="{i}" data-a="open">Open</button><button data-i="{i}" data-a="download">Download</button></div>'
            for i, f in enumerate(files))
        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
:root{{--fg:#151821;--mut:#6b7280;--bd:rgba(128,128,128,.28);--bg:rgba(128,128,128,.07);--btn:rgba(128,128,128,.16)}}
:root.dark{{--fg:#e8eaf0;--mut:#9aa1ad}}
html,body{{margin:0;overflow:hidden;background:transparent;color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
.wrap{{display:flex;flex-direction:column;gap:6px;padding:2px}}
.row{{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;border:1px solid var(--bd);background:var(--bg);border-radius:12px;padding:8px 10px}}
.badge{{font-size:10.5px;font-weight:700;letter-spacing:.04em;padding:4px 6px;border-radius:6px;background:#e5484d;color:#fff;min-width:30px;text-align:center}}
.name{{flex:1 1 140px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600}}
.size{{color:var(--mut);font-size:12px;white-space:nowrap}}
button{{flex:0 0 auto;border:0;border-radius:8px;padding:6px 11px;background:var(--btn);color:inherit;font:inherit;font-size:13px;cursor:pointer}}
button:hover{{filter:brightness(1.15)}}
</style></head><body><div class="wrap">{rows}</div><script>
const FILES={items}, CREATED={int(time.time())};
document.querySelectorAll(".badge").forEach(b=>{{const t=b.textContent;b.style.background=t==="DOCX"?"#2b6cd8":t==="TEX"?"#0f8a5f":t==="MD"?"#6b7280":"#e5484d"}});
const send=(action,f)=>parent.postMessage({{source:"llm-docs",action,file:f,created:CREATED}},"*");
document.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>send(b.dataset.a,FILES[+b.dataset.i])));
window.addEventListener("message",e=>{{if(e.source===parent&&e.data&&e.data.source==="llm-docs-host"){{document.documentElement.classList.toggle("dark",!!e.data.dark);}}}});
// Open WebUI sizes the frame from these messages. Never report 0 (a not-yet-laid-out frame would collapse to
// nothing) and keep reporting as the layout settles, because its listener may attach after our first message.
let last=0;const h=()=>{{const v=Math.ceil(document.querySelector(".wrap").getBoundingClientRect().height)+6;
if(v>20&&v!==last){{last=v;parent.postMessage({{type:"iframe:height",height:v}},"*");}}}};
new ResizeObserver(()=>{{last=0;h();}}).observe(document.querySelector(".wrap"));
window.addEventListener("load",h);[0,100,400,1000,2500,5000].forEach(t=>setTimeout(()=>{{last=0;h();}},t));
send("hello",FILES[0]);
</script></body></html>"""

    async def _finish(self, user, emitter, res: dict, what: str):
        if not res.get("outputs"):
            await self._status(emitter, f"{what} failed", True)
            return {"status": "error", "message": res.get("error") or "build failed",
                    "hint": "Fix the source using the error above and call the tool again."}
        files = [await self._store(user, o) for o in res["outputs"]]
        await self._status(emitter, f"{what} ready", True)
        names = ", ".join(f["name"] for f in files)
        context = {"status": "success" if res.get("ok") else "partial",
                   "files": names,
                   "message": (f"Created {names}. The user sees it as a card with Open and Download buttons and it "
                               "opens in their side panel. Do not paste the document again or make up links; "
                               "briefly say what you created.")}
        warning = "\n".join(w for w in (res.get("error"), res.get("warning")) if w)
        if warning:
            context["warning"] = warning
        return (HTMLResponse(self._card(files), headers={"Content-Disposition": "inline"}), json.dumps(context))

    # ------------------------------------------------------------------ tools
    async def create_pdf(self, filename: str, markdown: str, title: str = "",
                         __user__: dict = None, __event_emitter__=None):
        """
        Create a PDF file from Markdown and show it to the user with a preview and a download button.
        Use this whenever the user asks for a PDF, report, handout, letter, resume or other printable
        document (use compile_latex only when they ask for LaTeX). Supports headings, bold/italic, lists,
        tables, code blocks, links and LaTeX math in $...$ and $$...$$. Write the complete document.
        :param filename: short file name without extension, e.g. "quarterly-report"
        :param markdown: the complete document content in Markdown
        :param title: optional title printed at the top of the first page (leave empty if the Markdown starts with a # heading)
        """
        await self._status(__event_emitter__, "Building PDF…")
        res = await self._render({"kind": "markdown", "source": markdown, "formats": ["pdf"],
                                  "filename": filename, "title": title or None})
        return await self._finish(__user__, __event_emitter__, res, "PDF")

    async def create_word_document(self, filename: str, markdown: str, title: str = "",
                                   __user__: dict = None, __event_emitter__=None):
        """
        Create a Microsoft Word (.docx) file from Markdown and show it to the user with a preview and a
        download button. Use this when the user asks for a Word document, .docx, or an editable document.
        Supports headings, bold/italic, lists, tables, code blocks, links and math in $...$.
        :param filename: short file name without extension, e.g. "meeting-notes"
        :param markdown: the complete document content in Markdown
        :param title: optional document title (leave empty if the Markdown starts with a # heading)
        """
        await self._status(__event_emitter__, "Building Word document…")
        res = await self._render({"kind": "markdown", "source": markdown, "formats": ["docx"],
                                  "filename": filename, "title": title or None})
        return await self._finish(__user__, __event_emitter__, res, "Word document")

    async def compile_latex(self, filename: str, latex: str, also_word: bool = False,
                            __user__: dict = None, __event_emitter__=None):
        """
        Compile a complete LaTeX document to PDF with TeX Live and show the PDF and the .tex source to the user.
        Uses pdfLaTeX, or XeLaTeX/LuaLaTeX automatically when the document loads fontspec, polyglossia or luacode.
        Use this when the user asks for LaTeX, a LaTeX resume/CV (e.g. Jake's Resume), a paper, math-heavy notes,
        a Beamer presentation or TikZ drawings. Send one complete file from \\documentclass to \\end{document}.
        Every CTAN package and font is installed (xcolor, titlesec, enumitem, fontawesome5, tikz, moderncv, ...),
        but custom .cls/.sty files, \\input of other files, images and shell-escape are not available: use a
        standard class such as article and define your macros in the preamble. If it fails you get the first
        error with its line number and a hint: fix that and call again.
        :param filename: short file name without extension, e.g. "lecture-notes"
        :param latex: the complete LaTeX source
        :param also_word: also convert the document to a Word (.docx) file
        """
        await self._status(__event_emitter__, "Compiling LaTeX…")
        formats = ["pdf", "tex"] + (["docx"] if also_word else [])
        res = await self._render({"kind": "latex", "source": latex, "formats": formats, "filename": filename})
        if not res.get("ok") and not any(o["mime"] == "application/pdf" for o in res.get("outputs", [])):
            await self._status(__event_emitter__, "LaTeX did not compile", True)
            return {"status": "error", "message": res.get("error") or "compile failed",
                    "hint": "Fix what the error report points to (keep the rest of the document as it is) and "
                            "call compile_latex again with the complete document."}
        return await self._finish(__user__, __event_emitter__, res, "PDF")
