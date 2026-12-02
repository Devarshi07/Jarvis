"""Run document tools (Tectonic, Pandoc, LibreOffice) inside a bubblewrap sandbox.

Model output and user uploads are untrusted: TeX can \\input any readable file, Pandoc can embed local images and
LibreOffice follows links in documents. Each run sees only /usr, a few font/TLS files from /etc, the tool binaries,
TeX Live (read-only) and a fresh work directory. Home (with .env and the databases) is not mounted and all namespaces
are unshared, including the network: TeX Live has every package and font locally and runs with shell escape off.
Only the old Tectonic fallback (used if TeX Live is missing) gets the network, to fetch packages it has not cached.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

ENVS = Path(os.environ.get("DOCS_ENV", Path.home() / "llm-envs" / "docs"))
BIN = ENVS / "bin"
TEX_CACHE = ENVS / "cache"
LO_PROFILE = ENVS / "lo-profile"
WORK_ROOT = Path(os.environ.get("DOCS_WORK", tempfile.gettempdir()))

ETC_RO = ["/etc/fonts", "/etc/ssl", "/etc/ca-certificates", "/etc/pki", "/etc/hosts", "/etc/nsswitch.conf",
          "/etc/ld.so.cache", "/etc/localtime", "/etc/resolv.conf", "/run/systemd/resolve", "/etc/libreoffice"]


@dataclass
class Result:
    code: int
    out: str
    timed_out: bool = False


def work_dir() -> Path:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="doc-", dir=WORK_ROOT))


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _bwrap(work: Path, argv: list[str], net: bool, rw_extra: list[tuple[Path, str]],
           ro_extra: list[tuple[Path, str]] | None = None, env: dict[str, str] | None = None,
           overlay: list[tuple[Path, str]] | None = None) -> list[str]:
    cmd = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", str(BIN), "/opt/docs/bin",
           "--bind", str(work), "/work", "--chdir", "/work",
           "--setenv", "HOME", "/work", "--setenv", "PATH", "/opt/docs/bin:/usr/bin",
           "--setenv", "LANG", "C.UTF-8", "--setenv", "TMPDIR", "/tmp"]
    for p in ETC_RO:
        cmd += ["--ro-bind-try", p, p]
    for src, dst in ro_extra or []:
        cmd += ["--ro-bind", str(src), dst]
    for src, dst in rw_extra:
        cmd += ["--bind", str(src), dst]
    for src, dst in overlay or []:        # writable copy-on-write view of src; writes are discarded after the run
        cmd += ["--overlay-src", str(src), "--tmp-overlay", dst]
    for k, v in (env or {}).items():      # after the defaults above, so env can override PATH
        cmd += ["--setenv", k, v]
    if net:
        cmd.append("--share-net")
    return cmd + argv


async def run(work: Path, argv: list[str], timeout: float, net: bool = False,
              rw_extra: list[tuple[Path, str]] | None = None, env: dict[str, str] | None = None,
              ro_extra: list[tuple[Path, str]] | None = None, overlay: list[tuple[Path, str]] | None = None) -> Result:
    full = _bwrap(work, argv, net, rw_extra or [], ro_extra, env, overlay)
    # bwrap itself is PID 1 inside the sandbox and its /proc/1/environ is readable there, so it must not inherit
    # the service's environment (which holds the .env secrets). --clearenv only covers the child.
    proc = await asyncio.create_subprocess_exec(*full, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT, start_new_session=True,
                                                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
        return Result(proc.returncode or 0, out.decode("utf-8", "replace"))
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        await proc.wait()
        return Result(-9, "", timed_out=True)


# ------------------------------------------------------------------ TeX Live (offline; scripts/install_texlive.sh)
TEXLIVE = ENVS / "texlive"          # mounted read-only at /opt/texlive
FONTCONF = ENVS / "fontconfig"      # fonts.conf + prebuilt cache (TeX Live fonts by name for XeLaTeX)
TL_VAR = ENVS / "texmf-var"         # prebuilt LuaTeX font caches, overlaid copy-on-write at /tmp/texmf-var
TL_MOUNT = "/opt/texlive"


def texlive_year() -> str | None:
    """Newest installed TeX Live year directory that has latexmk, or None (then Tectonic is used)."""
    if not TEXLIVE.is_dir():
        return None
    for d in sorted(TEXLIVE.glob("[0-9][0-9][0-9][0-9]"), reverse=True):
        if (d / "bin/x86_64-linux/latexmk").exists() and (d / "bin/x86_64-linux/pdflatex").exists():
            return d.name
    return None


def _tl(year: str, setup: bool = False) -> dict:
    """run() keyword arguments for a TeX Live run. TeX Live is read-only. luaotfload only reads its font-name
    database from the writable TEXMFVAR, so each run gets a copy-on-write overlay of the prebuilt caches: fast
    startup, and one build can't change what the next one sees. setup=True writes the prebuilt caches instead."""
    bin_dir = f"{TL_MOUNT}/{year}/bin/x86_64-linux"
    env = {"PATH": f"{bin_dir}:/opt/docs/bin:/usr/bin",
           "TEXMFVAR": "/tmp/texmf-var", "TEXMFCONFIG": "/tmp/texmf-config", "TEXMFHOME": "/tmp/texmf-home",
           # kpathsea settings (environment overrides texmf.cnf): no shell escape at all, write only below cwd,
           # unwrapped log lines and longer error context so errors can be parsed and shown to the model
           "shell_escape": "f", "openout_any": "p", "max_print_line": "10000", "error_line": "254",
           "half_error_line": "238", "FONTCONFIG_FILE": "/opt/docs/fontconfig/fonts.conf"}
    if setup:
        return {"ro_extra": [(TEXLIVE, TL_MOUNT)], "env": env,
                "rw_extra": [(FONTCONF, "/opt/docs/fontconfig"), (TL_VAR, "/tmp/texmf-var")]}
    TL_VAR.mkdir(parents=True, exist_ok=True)
    return {"ro_extra": [(TEXLIVE, TL_MOUNT), (FONTCONF, "/opt/docs/fontconfig")], "env": env,
            "overlay": [(TL_VAR, "/tmp/texmf-var")]}


def _fonts_conf(year: str) -> None:
    """fontconfig file for the sandbox: system fonts + TeX Live's OpenType/TrueType fonts, prebuilt cache first."""
    FONTCONF.mkdir(parents=True, exist_ok=True)
    (FONTCONF / "cache").mkdir(exist_ok=True)
    conf = f"""<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<!-- written by services/docs/sandbox.py: fonts for sandboxed XeLaTeX/LuaLaTeX/pandoc builds -->
<fontconfig>
  <cachedir>/opt/docs/fontconfig/cache</cachedir>
  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>
  <dir>{TL_MOUNT}/{year}/texmf-dist/fonts/opentype</dir>
  <dir>{TL_MOUNT}/{year}/texmf-dist/fonts/truetype</dir>
  <cachedir>/tmp/fontconfig</cachedir>
</fontconfig>
"""
    (FONTCONF / "fonts.conf").write_text(conf)


async def texlive_setup(timeout: float = 1800) -> Result:
    """One-time (re)build of the font databases inside the sandbox layout: fontconfig cache for XeTeX and
    luaotfload's name database for LuaTeX, plus a warm-up of the common fonts. Run by scripts/install_texlive.sh."""
    year = texlive_year()
    if not year:
        return Result(1, "TeX Live is not installed (run scripts/install_texlive.sh)")
    _fonts_conf(year)
    TL_VAR.mkdir(parents=True, exist_ok=True)
    work = work_dir()
    try:
        (work / "warm.tex").write_text(
            "\\documentclass{article}\\usepackage{fontspec}\\usepackage{fontawesome5}\\usepackage{xcolor}"
            "\\setsansfont{TeX Gyre Heros}\\begin{document}Warm-up \\textsf{fonts} \\faGithub\\ "
            "{\\color{blue}ok}\\end{document}\n")
        script = ("fc-cache -f >/dev/null 2>&1; echo fc-cache $?; luaotfload-tool --update --force -q; "
                  "echo luaotfload $?; lualatex -interaction=nonstopmode warm.tex >/dev/null; echo lualatex $?; "
                  "xelatex -interaction=nonstopmode warm.tex >/dev/null; echo xelatex $?")
        return await run(work, ["/bin/sh", "-c", script], timeout, **_tl(year, setup=True))
    finally:
        cleanup(work)


async def latexmk(work: Path, main: str, engine: str, timeout: float = 90) -> Result:
    """Compile with TeX Live's latexmk (reruns for references/TOC, runs BibTeX/Biber when needed). No network,
    no shell escape, no rc files (a document could write a latexmkrc for a later run)."""
    year = texlive_year()
    if not year:
        return Result(127, "TeX Live is not installed")
    flag = {"pdflatex": "-pdf", "xelatex": "-pdfxe", "lualatex": "-pdflua"}[engine]
    argv = ["latexmk", "-norc", flag, "-interaction=nonstopmode", "-file-line-error", "-no-shell-escape", main]
    return await run(work, argv, timeout, **_tl(year))


# ------------------------------------------------------------------ tools
TEX_ENV = {"TECTONIC_CACHE_DIR": "/opt/docs/cache"}
TEX_RW = [(TEX_CACHE, "/opt/docs/cache")]


async def tectonic(work: Path, main: str, timeout: float = 90) -> Result:
    TEX_CACHE.mkdir(parents=True, exist_ok=True)
    return await run(work, ["tectonic", "-X", "compile", "--untrusted", "--keep-logs", main],
                     timeout, net=True, rw_extra=TEX_RW, env=TEX_ENV)


def pdf_engine() -> str:
    """PDF engine for Markdown -> PDF: TeX Live's XeLaTeX (offline) when installed, else Tectonic."""
    return "xelatex" if texlive_year() else "tectonic"


async def pandoc(work: Path, args: list[str], timeout: float = 90, pdf: bool = False) -> Result:
    argv = ["pandoc", "--sandbox"] + args if not pdf else ["pandoc"] + args
    # --sandbox stops pandoc reading files itself, but it must run the PDF engine, so PDF runs rely on bwrap alone
    if pdf:
        year = texlive_year()
        if year:
            return await run(work, argv, timeout, **_tl(year))
        TEX_CACHE.mkdir(parents=True, exist_ok=True)
        return await run(work, argv, timeout, net=True, rw_extra=TEX_RW, env=TEX_ENV)
    return await run(work, argv, timeout)


async def soffice_to_pdf(work: Path, name: str, timeout: float = 90) -> Result:
    LO_PROFILE.mkdir(parents=True, exist_ok=True)
    return await run(work, ["soffice", "-env:UserInstallation=file:///opt/docs/lo", "--headless", "--norestore",
                            "--nolockcheck", "--convert-to", "pdf", "--outdir", "/work/out", name],
                     timeout, rw_extra=[(LO_PROFILE, "/opt/docs/lo")])
