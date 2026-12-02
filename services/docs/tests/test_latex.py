#!/usr/bin/env python3
"""Regression tests for compile_latex (and the Markdown -> PDF path) of the Documents service.

Compiles real resume templates through the same sandboxed code path as POST /render, and checks that broken
LaTeX comes back with an error report the model can act on (line, offending source, hint).

Usage (no pytest needed; runs in a few seconds per document):
  envs/gateway/bin/python services/docs/tests/test_latex.py            # in-process, through app.render
  envs/gateway/bin/python services/docs/tests/test_latex.py --live     # also POST to the running llm-docs :8003
  envs/gateway/bin/python services/docs/tests/test_latex.py -k jake    # only tests whose name contains "jake"
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import os
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
ROOT = DOCS.parent.parent
sys.path.insert(0, str(DOCS))
os.environ.setdefault("DOCS_API_KEY", "test-key")
os.environ.setdefault("DOCS_WORK", f"/tmp/llm-docs-test-{os.getuid()}")

import shutil  # noqa: E402
import subprocess  # noqa: E402

import httpx  # noqa: E402

import app  # noqa: E402
import latex  # noqa: E402

app.LOG = Path(os.environ["DOCS_WORK"]) / "docs-test.jsonl"     # keep test builds out of logs/docs.jsonl

JAKE = (HERE / "jake_resume.tex").read_text()

# Jake's Resume as people usually adapt it: FontAwesome icons and xcolor in the heading
JAKE_ICONS = JAKE.replace(r"\input{glyphtounicode}", "\\usepackage{fontawesome5}\n\\usepackage[dvipsnames]{xcolor}\n"
                                                    "\\input{glyphtounicode}").replace(
    r"\small 123-456-7890 $|$", r"\small \faPhone\ 123-456-7890 $|$ {\color{NavyBlue}\faGithub} $|$")

MODERNCV = r"""\documentclass[11pt,a4paper,sans]{moderncv}
\moderncvstyle{classic}
\moderncvcolor{blue}
\usepackage[scale=0.75]{geometry}
\name{Ada}{Lovelace}
\title{Analyst}
\address{12 St James's Square}{London}{UK}
\phone[mobile]{+44~20~7946~0000}
\email{ada@example.org}
\social[github]{ada}
\social[linkedin]{ada-lovelace}
\begin{document}
\makecvtitle
\section{Education}
\cventry{1832--1835}{Mathematics}{Private tutoring}{London}{}{Studied with Augustus De Morgan.}
\section{Experience}
\cventry{1842--1843}{Translator and author}{Scientific Memoirs}{London}{}{%
\begin{itemize}
\item Translated Menabrea's paper on the Analytical Engine
\item Added Notes A--G, including the first published algorithm
\end{itemize}}
\section{Skills}
\cvitem{Languages}{English, French, Italian}
\end{document}
"""

# a typical XeLaTeX CV: fontspec with an installed font by name, FontAwesome icons, colored rules
XELATEX_CV = r"""\documentclass[11pt]{article}
\usepackage[margin=0.7in]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Heros}
\usepackage{fontawesome5}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\definecolor{accent}{HTML}{1F4E79}
\titleformat{\section}{\large\bfseries\color{accent}}{}{0em}{}[\titlerule]
\pagestyle{empty}
\begin{document}
{\Huge Zoë Ångström}\\[4pt]
\faEnvelope\ zoe@example.org \quad \faGithub\ zoe \quad \faMapMarker*\ Zürich
\section{Experience}
\begin{itemize}[leftmargin=*]
\item Built a café-ordering service — 40\% faster checkout
\end{itemize}
\end{document}
"""

SIMPLE = r"""\documentclass{article}
\begin{document}
%s
\end{document}
"""


# ------------------------------------------------------------------ helpers
async def render(source: str, kind: str = "latex", formats=("pdf", "tex"), live: bool = False) -> dict:
    body = {"kind": kind, "source": source, "formats": list(formats), "filename": "test"}
    if live:
        key = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines()
                   if l.startswith("DOCS_API_KEY="))
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8003", timeout=240) as c:
            r = await c.post("/render", json=body, headers={"Authorization": f"Bearer {key}"})
    else:
        transport = httpx.ASGITransport(app=app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://docs", timeout=240) as c:
            r = await c.post("/render", json=body, headers={"Authorization": f"Bearer {app.API_KEY}"})
    assert r.status_code == 200, r.text[:500]
    return r.json()


def pdf_of(res: dict) -> bytes:
    pdfs = [o for o in res.get("outputs", []) if o["mime"] == "application/pdf"]
    assert res.get("ok"), f"expected a PDF, got error:\n{res.get('error')}"
    assert pdfs, "no PDF in outputs"
    data = base64.b64decode(pdfs[0]["b64"])
    assert data.startswith(b"%PDF-") and len(data) > 3000, f"not a real PDF ({len(data)} bytes)"
    return data


def pdf_text(data: bytes) -> str:
    """Text of a PDF via poppler's pdftotext (also proves the text is extractable, e.g. for ATS parsers)."""
    if not shutil.which("pdftotext"):
        return ""
    return subprocess.run(["pdftotext", "-layout", "-", "-"], input=data, capture_output=True).stdout.decode()


def failed(res: dict) -> str:
    assert not res.get("ok"), "expected the build to fail"
    assert not any(o["mime"] == "application/pdf" for o in res.get("outputs", [])), "failed build returned a PDF"
    err = res.get("error") or ""
    assert len(err) < 2600, f"error report too long ({len(err)} chars)"
    return err


def has(text: str, *needles: str) -> None:
    for n in needles:
        assert n in text, f"missing {n!r} in:\n{text}"


# ------------------------------------------------------------------ tests: templates that must compile
async def test_jake_resume_unmodified(live):
    res = await render(JAKE, live=live)
    text = pdf_text(pdf_of(res))
    assert res["engine"] == "pdfLaTeX", res["engine"]
    if text:
        has(text, "Jake Ryan", "Southwestern University", "Texas A&M University")


async def test_jake_resume_with_fontawesome_and_xcolor(live):
    res = await render(JAKE_ICONS, live=live)
    pdf_of(res)
    assert res["engine"] == "pdfLaTeX", res["engine"]


async def test_moderncv(live):
    pdf_of(await render(MODERNCV, live=live))


async def test_xelatex_cv_autodetected(live):
    res = await render(XELATEX_CV, live=live)
    pdf_of(res)
    assert res["engine"] == "XeLaTeX", res["engine"]
    assert not res.get("warning"), res.get("warning")


async def test_magic_comment_lualatex(live):
    res = await render("% !TEX program = lualatex\n" + SIMPLE % r"Lua\TeX: \directlua{tex.print(6*7)}", live=live)
    pdf_of(res)
    assert res["engine"] == "LuaLaTeX", res["engine"]


async def test_unicode_falls_back_to_xelatex(live):
    res = await render(SIMPLE % "Done ✓ — naïve café → résumé", live=live)
    pdf_of(res)
    assert res["engine"] == "XeLaTeX", res["engine"]
    has(res.get("warning") or "", "✓")          # Latin Modern has no check mark: the model is told


async def test_word_output_still_works(live):
    res = await render(JAKE, formats=("pdf", "tex", "docx"), live=live)
    names = sorted(o["name"] for o in res["outputs"])
    assert names == ["test.docx", "test.pdf", "test.tex"], names


async def test_markdown_pdf_unchanged(live):
    md = ("# Report\n\nSome **bold**, *italic*, `code`, a [link](https://example.org) and math $e^{i\\pi}+1=0$.\n\n"
          "| a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nprint('hi')\n```\n\n- café — naïve ✓\n")
    pdf_of(await render(md, kind="markdown", formats=("pdf",), live=live))


# ------------------------------------------------------------------ tests: errors the model can fix
async def test_error_custom_class(live):
    err = failed(await render(JAKE.replace("{article}", "{resume}"), live=live))
    has(err, "line 8", "resume", "article", "\\documentclass")


async def test_error_typo_suggests_command(live):
    src = SIMPLE % "Hello\n{\\footsizem small text}"
    err = failed(await render(src, live=live))
    has(err, "line 4", "\\footsizem", "Did you mean \\footnotesize", ">>    4 |")


async def test_error_color_without_xcolor(live):
    err = failed(await render(SIMPLE % "{\\color{blue} blue}", live=live))
    has(err, "line 3", "\\color", "\\usepackage{xcolor}")


async def test_error_unclosed_brace_in_macro_argument(live):
    # like the model's broken \resumeItem: the closing } is missing, so the argument runs to the end of file
    src = JAKE.replace(r"\resumeItem{Developed a REST API", r"\resumeItem{Developed a REST API {", 1)
    assert src != JAKE
    err = failed(await render(src, live=live))
    has(err, "Brace check", "never closed", "Hint:")
    bad_line = next(i for i, l in enumerate(src.splitlines(), 1) if "Developed a REST API {" in l)
    has(err, f"line {bad_line}")


async def test_error_too_many_closing_braces(live):
    src = SIMPLE % "Text}} more"
    err = failed(await render(src, live=live))
    has(err, "line 3", "Too many }'s", "no matching {")


async def test_error_paragraph_ended_in_list_options(live):
    src = ("\\documentclass{article}\n\\usepackage{enumitem}\n\\begin{document}\n"
        "\\begin{itemize}[leftmargin=0.15in, label={]\n\n\\item one\n\\end{itemize}\n\\end{document}\n")
    err = failed(await render(src, live=live))
    has(err, "Hint:", "Brace", "line 4")


async def test_error_missing_package_suggests_name(live):
    err = failed(await render("\\documentclass{article}\n\\usepackage{hyperef}\n\\begin{document}x\\end{document}\n",
                              live=live))
    has(err, "line 2", "hyperref")


async def test_jake_with_fontspec_compiles_with_xelatex(live):
    # the LaTeX kernel (2025+) defines \pdfglyphtounicode/\pdfgentounicode for XeTeX too, so the pdfTeX lines of
    # Jake's preamble no longer break a fontspec build (they did under Tectonic's 2022 bundle)
    src = JAKE.replace(r"\usepackage{latexsym}", "\\usepackage{latexsym}\n\\usepackage{fontspec}")
    res = await render(src, live=live)
    pdf_of(res)
    assert res["engine"] == "XeLaTeX", res["engine"]


async def test_sandbox_blocks_shell_escape_and_home(live):
    src = SIMPLE % ("\\immediate\\write18{touch /work/pwned}\\IfFileExists{pwned}{SHELL}{noshell} "
                    "\\IfFileExists{/home}{HOME}{nohome} \\IfFileExists{/etc/passwd}{PASSWD}{nopasswd}")
    text = pdf_text(pdf_of(await render(src, formats=("pdf",), live=live)))
    if text:
        has(text, "noshell", "nohome", "nopasswd")


def unit_tests() -> None:
    """Fast checks of the pure helpers (no TeX run)."""
    assert latex.pick_engine(JAKE) == "pdflatex"
    assert latex.pick_engine(XELATEX_CV) == "xelatex"
    assert latex.pick_engine("% \\usepackage{fontspec}\n\\documentclass{article}") == "pdflatex"   # commented out
    assert latex.pick_engine("%!TEX program = xelatex\n\\documentclass{article}") == "xelatex"
    assert latex.pick_engine("\\documentclass{article}\\usepackage{luacode}") == "lualatex"
    assert latex.fallback_engine("pdflatex", "! LaTeX Error: Unicode character ✓ (U+2713)\n"
                                             "               not set up for use with LaTeX.") == "xelatex"
    assert latex.fallback_engine("pdflatex", "./main.tex:3: Undefined control sequence.") is None
    assert latex.brace_problems("a {b\n c}\n d {e\n") == ["the { on line 3 is never closed:  d {e"]
    assert latex.brace_problems("x \\{ y \\} % {\n\\verb|{|\n") == []
    assert latex.brace_problems("ok}\n")[0].startswith("line 1 has a }")


# ------------------------------------------------------------------ runner
async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="also run every test against the running service")
    ap.add_argument("-k", default="", help="only tests whose name contains this")
    args = ap.parse_args()
    if not app.sandbox.texlive_year():
        print("TeX Live is not installed (scripts/install_texlive.sh)")
        return 1
    unit_tests()
    print("ok   unit tests")
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and args.k in n]
    modes = [False, True] if args.live else [False]
    fails = 0
    for live in modes:
        for n, f in tests:
            t0 = time.monotonic()
            try:
                await f(live)
                print(f"ok   {n}{' [live]' if live else ''}  ({time.monotonic() - t0:.1f}s)")
            except Exception:
                fails += 1
                print(f"FAIL {n}{' [live]' if live else ''}\n{traceback.format_exc()}")
    print(f"{len(tests) * len(modes) - fails} passed, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
