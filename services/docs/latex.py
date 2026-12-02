"""LaTeX helpers for compile_latex: pick the TeX engine and turn a TeX log into a short, fixable error report.

The model writes the LaTeX, so a failed build must tell it exactly what to change: the first error, the source
line it points at, and a one-line hint (missing package, typo with a close match, unbalanced brace, ...).
Pure functions only (no I/O), so tests can call them directly.
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field

ENGINES = {"pdflatex": "pdfLaTeX", "xelatex": "XeLaTeX", "lualatex": "LuaLaTeX"}

# ------------------------------------------------------------------ engine choice
_MAGIC = re.compile(r"^\s*%\s*!\s*TEX\s+(?:TS-)?program\s*=\s*(pdflatex|xelatex|lualatex)\b", re.I | re.M)
_PKG = r"\\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{[^}]*\b(?:{names})\b[^}]*\}"
_LUA = re.compile(r"\\directlua\b|\\luaexec\b|\\documentclass\s*(?:\[[^\]]*\])?\s*\{ltj\w*\}|"
                  + _PKG.replace("{names}", r"luacode|luatexja|luatexja-fontspec|luaotfload|lua-ul|lua-visual-debug|"
                                         r"luatextra|selnolig|pyluatex|luamplib"))
_UNICODE = re.compile(r"\\(?:setmainfont|setsansfont|setmonofont|newfontfamily|newfontface|setmathfont|"
                      r"setCJKmainfont|setCJKsansfont|setCJKmonofont|defaultfontfeatures|setmainlanguage|"
                      r"setotherlanguages?)\b|\\documentclass\s*(?:\[[^\]]*\])?\s*\{ctex\w*\}|"
                      + _PKG.replace("{names}", r"fontspec|unicode-math|polyglossia|xeCJK|xltxtra|xunicode|mathspec|"
                                             r"realscripts|ctex|xepersian|bidi|arabxetex"))


def strip_comments(src: str) -> str:
    """Drop %-comments (keeping \\% and line structure), so commented-out template lines don't count."""
    return re.sub(r"(?<!\\)((?:\\\\)*)%.*", r"\1", src)


def pick_engine(src: str) -> str:
    """pdflatex unless the document asks for another engine or needs one (fontspec & co. need XeTeX/LuaTeX).

    Most templates (Jake's Resume, moderncv, journal classes) are written for pdfLaTeX and use pdfTeX-only
    primitives such as \\pdfgentounicode, so pdfLaTeX is the default."""
    m = _MAGIC.search(src[:2000])
    if m:
        return m.group(1).lower()
    body = strip_comments(src)
    if _LUA.search(body):
        return "lualatex"
    if _UNICODE.search(body):
        return "xelatex"
    return "pdflatex"


def fallback_engine(engine: str, log: str) -> str | None:
    """Engine to retry with when a build failed only because of the engine choice."""
    if re.search(r"requires? (?:the )?Lua(?:La)?TeX|LuaTeX is required|only works with LuaTeX|"
                 r"compile (?:it|this document) with LuaLaTeX", log, re.I):
        return "lualatex"
    if engine == "pdflatex" and re.search(
            r"Unicode character .{1,4} \(U\+[0-9A-F]+\)\s*not set up for use with LaTeX|"
            r"requires either XeTeX or LuaTeX|fontspec Error|Fatal Package fontspec Error|"
            r"(?:XeTeX|XeLaTeX) is required|requires XeTeX", log, re.I | re.S):
        return "xelatex"
    return None


# ------------------------------------------------------------------ log parsing
@dataclass
class TexError:
    message: str                 # e.g. "Undefined control sequence."
    file: str = "main.tex"       # file TeX was reading ("main.tex" or a package file)
    line: int | None = None      # line in that file
    context: list[str] = field(default_factory=list)   # TeX's context lines ("l.42 ...", "<argument> ...")


_FLE = re.compile(r"^(\.?/?[^\s:][^:\n]*?\.(?:tex|sty|cls|def|cfg|fd|ldf|clo|ltx|dtx|bbl|aux|toc)):(\d+): (.*)$")


def parse_log(log: str) -> list[TexError]:
    """All errors in a TeX log written with -file-line-error (also understands plain '! ...' errors)."""
    lines = log.splitlines()
    errors: list[TexError] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = _FLE.match(ln)
        if m:
            err = TexError(m.group(3).strip(), _short(m.group(1)), int(m.group(2)))
        elif ln.startswith("! ") and not ln.startswith(("! Emergency stop", "!  ==> Fatal error", "! ==> Fatal")):
            err = TexError(ln[2:].strip())
        else:
            i += 1
            continue
        # message continuation (LaTeX errors wrap onto following lines up to a blank line or "See the ...")
        j = i + 1
        while j < len(lines) and lines[j].strip() and not lines[j].startswith(("l.", "<", "See the", "Type  H",
                                                                                 "! ", "./", "...")) \
                and not _FLE.match(lines[j]) and j - i < 4 and not err.message.endswith("."):
            err.message += " " + lines[j].strip()
            j += 1
        # context: up to the "l.<n>" line and the one after it
        k = j
        while k < len(lines) and k - j < 12:
            c = lines[k]
            if c.startswith(("l.", "<", "\\")) or re.match(r"^\S.*->", c) or (err.context and c.startswith(" ")):
                err.context.append(c.rstrip())
                if c.startswith("l."):
                    if k + 1 < len(lines) and lines[k + 1].strip():
                        err.context.append(lines[k + 1].rstrip())
                    if err.line is None:
                        lm = re.match(r"l\.(\d+)", c)
                        err.line = int(lm.group(1)) if lm else None
                    break
            elif c.strip() == "" and err.context:
                pass
            elif c.startswith(("See the", "Type  H", "You're in trouble", "(That was another")):
                pass
            elif err.context or k - j > 3:
                break
            k += 1
        errors.append(err)
        i = max(k, i + 1)
    return errors


def _short(path: str) -> str:
    p = path[2:] if path.startswith("./") else path
    return p.rsplit("/", 1)[-1] if p.startswith("/") else p


def undefined_cs(err: TexError) -> str | None:
    """The undefined command named in an 'Undefined control sequence' error (last token before the break)."""
    for c in err.context:
        c2 = re.sub(r"^(l\.\d+|<[^>]*>)\s?", "", c).rstrip()
        m = re.search(r"(\\(?:[A-Za-z@]+|.))\s*$", c2)
        if m:
            return m.group(1)
    m = re.search(r"(\\[A-Za-z@]+)", err.message)
    return m.group(1) if m else None


# ------------------------------------------------------------------ static source checks
_VERB_ENVS = "verbatim|Verbatim|lstlisting|minted|comment|filecontents\\*?|BVerbatim|LVerbatim"


def brace_problems(src: str) -> list[str]:
    """Unbalanced { } in the source (ignores comments, \\{ \\}, \\verb and verbatim-like environments)."""
    out: list[str] = []
    stack: list[tuple[int, str]] = []
    lines = src.splitlines()
    in_verb: str | None = None
    for n, raw in enumerate(lines, 1):
        if in_verb:
            if re.search(r"\\end\{" + re.escape(in_verb) + r"\}", raw):
                in_verb = None
            continue
        vm = re.search(r"\\begin\{(" + _VERB_ENVS + r")\}", raw)
        if vm and not re.search(r"\\end\{" + re.escape(vm.group(1)) + r"\}", raw):
            in_verb = vm.group(1)
            raw = raw[:vm.start()]
        ln = re.sub(r"\\(?:verb|lstinline)\*?([^\sA-Za-z{]).*?\1", "", raw)
        i = 0
        while i < len(ln):
            ch = ln[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                break
            if ch == "{":
                stack.append((n, raw.strip()))
            elif ch == "}":
                if stack:
                    stack.pop()
                else:
                    out.append(f"line {n} has a }} with no matching {{:  {_clip(raw.strip())}")
            i += 1
    for n, text in stack[:3]:
        out.append(f"the {{ on line {n} is never closed:  {_clip(text)}")
    return out[:4]


def _clip(s: str, n: int = 90) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def defined_commands(src: str) -> set[str]:
    names = set(re.findall(r"\\(?:re)?newcommand\*?\s*\{?\s*\\([A-Za-z@]+)", src))
    names |= set(re.findall(r"\\(?:def|gdef|edef|let|DeclareMathOperator\*?\s*\{?|NewDocumentCommand\s*\{?|"
                            r"DeclareRobustCommand\*?\s*\{?|providecommand\*?\s*\{?)\s*\\([A-Za-z@]+)", src))
    return names


# ------------------------------------------------------------------ hints
# command -> package that defines it (the usual cause of "Undefined control sequence" besides typos)
CMD_PKG = {
    **dict.fromkeys("color textcolor definecolor colorbox fcolorbox pagecolor colorlet".split(), "xcolor"),
    **dict.fromkeys("cellcolor rowcolor rowcolors columncolor".split(), "xcolor (with the [table] option)"),
    "includegraphics": "graphicx", "graphicspath": "graphicx", "rotatebox": "graphicx", "scalebox": "graphicx",
    "resizebox": "graphicx",
    **dict.fromkeys("href url hypersetup hyperlink hypertarget autoref".split(), "hyperref"),
    **dict.fromkeys("text DeclareMathOperator operatorname eqref align boldsymbol dfrac tfrac binom".split(), "amsmath"),
    **dict.fromkeys("mathbb mathfrak checkmark leqslant geqslant varnothing blacksquare".split(), "amssymb"),
    **dict.fromkeys("titleformat titlespacing titlerule titlelabel".split(), "titlesec"),
    **dict.fromkeys("setlist newlist setlistdepth".split(), "enumitem"),
    **dict.fromkeys("toprule midrule bottomrule cmidrule addlinespace".split(), "booktabs"),
    **dict.fromkeys("fancyhf fancyhead fancyfoot lhead chead rhead lfoot cfoot rfoot".split(), "fancyhdr"),
    "multirow": "multirow", "newgeometry": "geometry", "geometry": "geometry", "lipsum": "lipsum",
    **dict.fromkeys("SI si qty unit num ang".split(), "siunitx"),
    **dict.fromkeys("tikz draw node fill path usetikzlibrary tikzset".split(), "tikz"),
    "hl": "soul", "sout": "ulem", "uline": "ulem", "ding": "pifont", "euro": "eurosym", "degree": "gensymb",
    "cancel": "cancel", "bm": "bm", "xspace": "xspace", "ifthenelse": "ifthen", "FloatBarrier": "placeins",
    "captionof": "caption", "captionsetup": "caption", "newcolumntype": "array", "arrayrulecolor": "colortbl",
    **dict.fromkeys("lstinline lstset lstinputlisting lstdefinestyle".split(), "listings"),
    **dict.fromkeys("Letter Email Mobilefone Telefon Mundus Mail Phone".split(), "marvosym"),
    **dict.fromkeys("faIcon faGithub faLinkedin faEnvelope faPhone faGlobe faMapMarker faMapMarker* faTwitter "
                    "faGitlab faStackOverflow faCode faLink faMobile faHome faUser faCalendar".split(), "fontawesome5"),
    "multicols": "multicol", "columnbreak": "multicol", "wrapfigure": "wrapfig", "subcaption": "subcaption",
    "lettrine": "lettrine", "tcbset": "tcolorbox", "newtcolorbox": "tcolorbox",
    "cventry": "the moderncv class", "cvitem": "the moderncv class", "moderncvstyle": "the moderncv class",
    "mintinline": "minted (not available: it needs shell-escape; use listings)",
    "pdfgentounicode": "pdfLaTeX", "pdfglyphtounicode": "pdfLaTeX",
}
ENV_PKG = {"tabularx": "tabularx", "longtable": "longtable", "align": "amsmath", "align*": "amsmath",
           "gather": "amsmath", "multline": "amsmath", "split": "amsmath", "pmatrix": "amsmath", "bmatrix": "amsmath",
           "cases": "amsmath", "tikzpicture": "tikz", "axis": "pgfplots", "multicols": "multicol",
           "wrapfigure": "wrapfig", "subfigure": "subcaption", "lstlisting": "listings", "adjustwidth": "changepage",
           "tcolorbox": "tcolorbox", "minted": "minted (not available here: use listings)", "comment": "comment",
           "landscape": "pdflscape", "spacing": "setspace", "onehalfspace": "setspace", "tabulary": "tabulary",
           "Verbatim": "fancyvrb", "mdframed": "mdframed", "framed": "framed", "theorem": None, "proof": "amsthm"}
JAKE_MACROS = {"resumeItem", "resumeSubheading", "resumeSubSubheading", "resumeProjectHeading", "resumeSubItem",
               "resumeSubHeadingListStart", "resumeSubHeadingListEnd", "resumeItemListStart", "resumeItemListEnd"}
COMMON_CMDS = """tiny scriptsize footnotesize small normalsize large Large LARGE huge Huge textbf textit texttt textsc
textsf textrm textup textmd emph underline bfseries itshape scshape ttfamily sffamily rmfamily mdseries upshape
normalfont vspace hspace vfill hfill newline linebreak pagebreak newpage clearpage smallskip medskip bigskip noindent
indent par quad qquad section subsection subsubsection paragraph subparagraph chapter part maketitle title author date
tableofcontents item label ref pageref cite footnote caption centering raggedright raggedleft textwidth linewidth
textheight columnwidth hline cline multicolumn newcommand renewcommand providecommand setlength addtolength
usepackage documentclass begin end input include href url textcolor color includegraphics textbullet cdot ldots dots
textendash textemdash textbar textasciitilde textbackslash LaTeX TeX today frac sqrt sum int prod infty alpha beta
gamma delta epsilon theta lambda mu pi sigma omega rightarrow leftarrow Rightarrow times leq geq neq approx pm
mathbf mathit mathrm mathcal left right hfil vskip hskip baselineskip parskip parindent tabcolsep arraystretch
pagestyle thispagestyle fancyhf fancyhead fancyfoot titleformat titlerule titlespacing setlist resizebox makebox
mbox fbox parbox raisebox minipage small textsuperscript textsubscript enspace thinspace nobreak hyphenation
selectfont fontsize usefont faGithub faLinkedin faEnvelope faPhone faGlobe faMapMarker* vphantom hphantom
phantom strut rule centerline underbar overline widehat widetilde emptyset""".split()

GENERIC_HINTS: list[tuple[str, str]] = [
    (r"Missing \$ inserted", "A math-only command, _ or ^ is used outside math. Write _ and ^ in text as \\_ and "
                             "\\^{}, and put math inside $...$."),
    (r"Misplaced alignment tab character &", "Write a literal & in text as \\& (unescaped & only works in tables)."),
    (r"Extra alignment tab has been changed", "A table row has more & cells than the tabular column spec allows."),
    (r"Illegal parameter number in definition|You can't use `macro parameter character #'",
     "Write a literal # in text as \\#."),
    (r"There's no line here to end", "Remove the \\\\ that starts a paragraph or follows a blank line "
                                     "(use \\vspace{...} for space)."),
    (r"Missing \\begin\{document\}", "Text or a stray character appears in the preamble (before "
                                     "\\begin{document}), or a package option is malformed."),
    (r"Option clash for package (\S+)", "This package is loaded twice with different options: load it once with "
                                        "all options."),
    (r"Command \S+ already defined", "Use \\renewcommand instead of \\newcommand, or choose another name."),
    (r"\\begin\{[^}]+\} on input line \d+ ended by \\end\{",
     "Environments are mismatched: each \\begin{X} needs its own \\end{X} in the right order."),
    (r"\\begin\{[^}]+\} ended by \\end\{document\}|ended by \\end\{document\}",
     "An environment is never closed: add the missing \\end{...} before \\end{document}."),
    (r"Can be used only in preamble", "Move \\usepackage (and similar setup commands) above \\begin{document}."),
    (r"Undefined color `([^']+)'", "Use a defined color name (black, blue, red, gray, ...; "
                                   "\\usepackage[dvipsnames]{xcolor} adds names like NavyBlue) or define it with "
                                   "\\definecolor{name}{HTML}{1F4E79}."),
    (r"Illegal unit of measure|Missing number, treated as zero",
     "A length needs a number and a unit, e.g. 0.5in, 10pt, 1em or 0.5\\textwidth."),
    (r"Lonely \\item|perhaps a missing \\item",
     "\\item is used outside a list, or there is text before the first \\item of a list."),
    (r"Not in outer par mode", "A float (figure/table) or \\marginpar is inside a box, minipage or table cell."),
    (r"Double (?:superscript|subscript)", "Group nested scripts with braces, e.g. x^{a^{b}}."),
    (r"Display math should end with \$\$|Bad math environment delimiter",
     "Math delimiters don't match: close \\[ with \\], $$ with $$, $ with $."),
    (r"TeX capacity exceeded", "Probably endless recursion: a command that calls itself, e.g. "
                               "\\renewcommand{\\x}{...\\x...}."),
    (r"I can't write on file", "Writing files outside the build directory is not allowed."),
    (r"Font .* not loadable|Metric \(TFM\) file", "That font is not available for this engine; remove the font "
                                                  "command or use a font package such as \\usepackage{lmodern}."),
    (r"No pages of output", "The document body is empty: put the content between \\begin{document} and "
                            "\\end{document}."),
    (r"Unicode character (.{1,4}) \(U\+([0-9A-F]+)\)", "Replace this character with a LaTeX command or plain "
                                                       "text, or add % !TEX program = xelatex as the first line."),
]
BRACE_ERR = re.compile(r"Too many \}'s|Extra \}|Missing \} inserted|File ended while scanning|Runaway argument|"
                       r"Paragraph ended before|Argument of \S+ has an extra \}|Missing \{ inserted|"
                       r"Extra \\else|Extra \\fi|Incomplete \\if")


# LaTeX internals that show up in brace errors, named the way the document wrote them
_INTERNALS = [(r"\\@[xy]?argdef|\\@newcommand|\\@xargdef", "\\newcommand"), (r"\\@s?sect", "\\section"),
              (r"\\@item", "\\item"), (r"\\enit@(itemize|enumerate|description)", r"\\begin{\1}[...] (its options)"),
              (r"\\enit@", "an itemize/enumerate list"), (r"\\@tabular|\\@array", "a tabular"),
              (r"\\@begin|\\begin ", "\\begin"), (r"\\hyper@", "\\href")]


def _public(cs: str) -> str:
    """\\@argdef -> \\newcommand etc.; other names unchanged."""
    for pat, name in _INTERNALS:
        m = re.match(pat, cs)
        if m:
            return m.expand(name) if "\\1" in name else name
    return cs


def hint_for(err: TexError, src: str, engine: str, installed: set[str] | None = None) -> str:
    msg = err.message
    # missing files: custom classes/packages, \input'ed files and images
    m = re.search(r"File [`']([^']+)' not found", msg)
    if m:
        name = m.group(1)
        stem, _, ext = name.rpartition(".")
        stem = stem or name
        alt = _close_file(stem, {n.rsplit(".", 1)[0] for n in installed or () if n.endswith("." + ext)})
        if ext == "cls":
            return (f"There is no document class \"{stem}\"" + (f" (did you mean {alt[0]}?)" if alt else "") +
                    ". Only the single main .tex file is sent, so custom .cls/.sty files can't be used. Use a "
                    "standard class: \\documentclass[letterpaper,11pt]{article} (what Jake's Resume uses, with its "
                    "macros defined in the preamble) or a CTAN class such as moderncv.")
        if ext == "sty":
            return (f"There is no package \"{stem}\"" + (f"; did you mean \\usepackage{{{alt[0]}}}?" if alt else
                    ". Custom .sty files can't be uploaded: put its \\newcommand definitions in the preamble, or "
                    "remove the \\usepackage line."))
        return (f"\"{name}\" is not available: only the single .tex source is compiled, so \\input/\\include of "
                "other files and image files can't be used. Put that content directly in the document, or remove "
                "the \\includegraphics.")
    if "Undefined control sequence" in msg:
        cs = undefined_cs(err)
        if not cs:
            return "A command is misspelled or its package is not loaded."
        name = cs[1:]
        if name.startswith("pdf") and engine != "pdflatex":
            return (f"{cs} is a pdfTeX primitive and this document is compiled with {ENGINES[engine]} (it uses "
                    "fontspec or similar). Remove \\input{glyphtounicode} and \\pdfgentounicode=1, or drop fontspec "
                    "so it compiles with pdfLaTeX.")
        if name in JAKE_MACROS:
            return (f"{cs} is one of Jake's Resume's own macros: define it in the preamble with \\newcommand (the "
                    "template defines \\resumeItem, \\resumeSubheading, \\resumeItemListStart, etc.), exactly once.")
        pkg = CMD_PKG.get(name)
        if pkg is None and re.fullmatch(r"fa[A-Z]\w*", name):
            pkg = "fontawesome5"
        if pkg:
            if pkg == "pdfLaTeX":
                return f"{cs} only works with pdfLaTeX."
            loaded = re.search(r"\\usepackage\s*(\[[^\]]*\])?\s*\{[^}]*\b" + re.escape(pkg.split()[0]) + r"\b",
                               strip_comments(src))
            if pkg.startswith("the "):
                return f"{cs} comes from {pkg}."
            if loaded:
                return (f"{cs} is from {pkg}, which is loaded; check the command's spelling and arguments"
                        + (" (FontAwesome 5 names: \\faGithub, \\faLinkedin, \\faEnvelope, \\faPhone*, \\faGlobe)"
                           if pkg == "fontawesome5" else "") + ".")
            return f"{cs} needs \\usepackage{{{pkg.split()[0]}}}" + (f" {pkg.split(' ', 1)[1]}" if " " in pkg else "") \
                + " in the preamble."
        alt = _close(name, set(COMMON_CMDS) | defined_commands(src), n=2)
        if alt:
            return f"{cs} is not defined. Did you mean \\{alt[0]}" + (f" (or \\{alt[1]})" if len(alt) > 1 else "") + "?"
        if "@" in name:
            return (f"{cs} is an internal macro; \\makeatletter is missing, or this code belongs in a package.")
        return f"{cs} is not defined: check its spelling, load the package that provides it, or define it."
    m = re.search(r"Environment (\S+) undefined", msg)
    if m:
        env = m.group(1)
        pkg = ENV_PKG.get(env)
        if pkg:
            return f"Environment {env} needs \\usepackage{{{pkg.split()[0]}}}" + \
                   (f" {pkg.split(' ', 1)[1]}" if " " in pkg else "") + "."
        alt = _close(env, set(ENV_PKG) | {"itemize", "enumerate", "description", "tabular", "table", "figure",
                                          "center", "flushleft", "flushright", "minipage", "quote", "abstract",
                                          "equation", "array", "document", "verbatim"})
        return f"Environment {env} is not defined" + (f"; did you mean {alt[0]}?" if alt else
                                                      ": check the name or load its package.")
    m = re.search(r"fontspec Error.*?The font \"([^\"]+)\" cannot be found", msg, re.S)
    if m or "cannot be found" in msg and "font" in msg.lower():
        return ("That font is not installed. Use one that is, e.g. TeX Gyre Termes/Heros/Pagella, Latin Modern Roman, "
                "DejaVu Serif/Sans, Liberation Serif/Sans (Times/Arial metrics), Carlito (Calibri), Fira Sans, "
                "Roboto, Source Sans Pro, Noto Serif.")
    if BRACE_ERR.search(msg):
        what = ""
        pm = re.search(r"(?:Paragraph ended before|scanning use of|Argument of) (\\\S+)", msg)
        if pm:
            what = " " + _public(pm.group(1).rstrip("."))
        return ("Braces are unbalanced" + (f" in the argument of{what}" if what else "") +
                ": a { or [ was not closed (or there is an extra }), often several lines before the reported line. "
                "Every {, [ and \\begin{...} needs its closing partner.")
    for pat, hint in GENERIC_HINTS:
        if re.search(pat, msg):
            return hint
    return ""


def _close(word: str, vocab: set[str], n: int = 1, cutoff: float = 0.7) -> list[str]:
    """Closest names to a typo. Typos usually keep the start of the word, so a shared prefix counts extra
    (\\footsizem -> \\footnotesize rather than \\fontsize)."""
    if not word:
        return []
    scored = []
    for v in vocab:
        r = difflib.SequenceMatcher(None, word, v).ratio()
        if r < cutoff:
            continue
        prefix = len(os.path.commonprefix([word, v]))
        scored.append((r + 0.05 * min(prefix, 4), v))
    return [v for _, v in sorted(scored, reverse=True)[:n]]


def _close_file(stem: str, names: set[str]) -> list[str]:
    """Installed package/class names that look like a typo of stem (similar length, very similar spelling)."""
    return [a for a in _close(stem, {x for x in names if abs(len(x) - len(stem)) <= 2}, cutoff=0.8)]


def _load_line(src: str, name: str) -> int | None:
    """Line of the \\documentclass/\\usepackage/\\input/\\includegraphics that names this file."""
    stem = re.escape(name.rsplit(".", 1)[0] if re.search(r"\.(cls|sty|tex)$", name) else name)
    pat = re.compile(r"\\(?:documentclass|usepackage|RequirePackage|input|include|includegraphics|"
                     r"LoadClass|bibliography|addbibresource)\s*\*?\s*(\[[^\]]*\])?\s*\{[^}]*" + stem + r"(?:\.\w+)?\s*[,}]")
    for n, ln in enumerate(src.splitlines(), 1):
        if pat.search(strip_comments(ln)):
            return n
    return None


def _snippet(src: str, line: int | None, radius: int = 1) -> str:
    lines = src.splitlines()
    if not line or line > len(lines):
        return ""
    out = []
    for n in range(max(1, line - radius), min(len(lines), line + radius) + 1):
        out.append(f"{'>>' if n == line else '  '} {n:4d} | {_clip(lines[n - 1].rstrip(), 110)}")
    return "\n".join(out)


def _where(err: TexError, src: str) -> tuple[int | None, str]:
    """(line in main.tex, description) for an error, mapping errors inside package files to the \\usepackage."""
    m = re.search(r"File [`']([^']+)' not found", err.message)
    if m:                       # TeX only reports a line on the follow-on "Emergency stop", one line too late
        n = _load_line(src, m.group(1))
        if n:
            return n, f"line {n}"
    if err.file in ("main.tex", "") or err.file.endswith("/main.tex"):
        return err.line, f"line {err.line}" if err.line else ""
    stem = err.file.rsplit(".", 1)[0]
    for n, ln in enumerate(src.splitlines(), 1):
        if re.search(r"\\(?:usepackage|input|RequirePackage|documentclass)\s*(\[[^\]]*\])?\s*\{[^}]*\b" +
                     re.escape(stem) + r"\b", strip_comments(ln)):
            return n, f"line {n} (inside {err.file})"
    return None, f"inside {err.file}"


def explain(log: str, src: str, engine: str, installed: set[str] | None = None, tried: list[str] | None = None,
            limit: int = 2200) -> str:
    """Short report for the model: first error with source line and hint, then a few more one-liners."""
    errors = [e for e in parse_log(log) if not e.message.startswith(("Emergency stop", "==> Fatal error"))]
    eng = ENGINES.get(engine, engine)
    tried_txt = ""
    if tried and len(tried) > 1:
        tried_txt = f" (tried {', '.join(ENGINES.get(t, t) for t in tried)})"
    head = f"LaTeX did not compile with {eng}{tried_txt}."
    if not errors:
        tail = "\n".join(l for l in log.splitlines() if l.strip())[-1200:]
        return f"{head} No TeX error was found in the log; its end:\n{tail}"
    first = errors[0]
    line, where = _where(first, src)
    msg = re.sub(r"\s+", " ", first.message).strip()
    parts = [head, f"First error{(' at ' + where) if where else ''}: {msg}"]
    if "Undefined control sequence" in msg:
        cs = undefined_cs(first)
        if cs:
            parts[-1] += f"  ->  {cs}"
    probs = brace_problems(src) if (BRACE_ERR.search(msg) or any(BRACE_ERR.search(e.message)
                                                                for e in errors[1:3])) else []
    if line is None and probs:              # "File ended while scanning ..." has no line: show the unclosed {
        bm = re.search(r"line (\d+)", probs[0])
        line = int(bm.group(1)) if bm else None
        if line:
            parts[-1] = parts[-1].replace("First error: ", f"First error (near line {line}): ")
    snip = _snippet(src, line)
    if snip:
        parts.append(snip)
    hint = hint_for(first, src, engine, installed)
    if hint:
        parts.append("Hint: " + hint)
    if probs:
        parts.append("Brace check: " + "; ".join(probs))
    others = []
    seen = {(first.line, msg)}
    for e in errors[1:]:
        m2 = re.sub(r"\s+", " ", e.message).strip()
        key = (e.line, m2)
        if key in seen:
            continue
        seen.add(key)
        l2, w2 = _where(e, src)
        extra = ""
        if "Undefined control sequence" in m2:
            cs = undefined_cs(e)
            extra = f" {cs}" if cs else ""
        others.append(f"- {w2 or 'somewhere'}: {_clip(m2, 120)}{extra}")
        if len(others) == 3:
            break
    if others:
        parts.append(f"Later errors ({len(errors) - 1} more; often caused by the first):\n" + "\n".join(others))
    parts.append("Fix the source and call compile_latex again with the complete document.")
    text = "\n".join(parts)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def missing_chars(log: str) -> list[str]:
    """Characters the font could not print (XeTeX/LuaTeX only warn about these)."""
    chars = re.findall(r"Missing character: There is no (.{1,4}?) \(U\+([0-9A-F]+)\)", log)
    chars += [(c, "") for c in re.findall(r"Missing character: There is no (\S{1,2}) in font", log)]
    seen = []
    for c, _ in chars:
        if c not in seen:
            seen.append(c)
    return seen[:12]
