#!/usr/bin/env bash
# Install TeX Live (full scheme, no docs/sources) for the Documents service (compile_latex) into
# ~/llm-envs/docs/texlive, then build the LuaTeX font-name database inside the build sandbox's layout.
# After this, LaTeX builds are fully offline (the sandbox has no network). ~5 GB on disk, 20-60 min.
# Re-running is safe: an existing install is kept and only the post-install steps run again.
#
# Usage:  scripts/install_texlive.sh            (CTAN_MIRROR=https://... to pick a mirror)
# Update: ~/llm-envs/docs/texlive/2026/bin/x86_64-linux/tlmgr update --self --all, then re-run this script.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
DOCS="${DOCS_ENV:-$HOME/llm-envs/docs}"
TL="$DOCS/texlive"
MIRROR="${CTAN_MIRROR:-https://mirror.ctan.org/systems/texlive/tlnet}"
DL="$DOCS/dl"

if [[ ! -x "$TL/2026/bin/x86_64-linux/pdflatex" ]]; then
  mkdir -p "$DL"
  cd "$DL"
  curl -sSfL --retry 3 -o install-tl-unx.tar.gz "$MIRROR/install-tl-unx.tar.gz"
  curl -sSfL --retry 3 -o install-tl-unx.tar.gz.sha512 "$MIRROR/install-tl-unx.tar.gz.sha512"
  sha512sum -c install-tl-unx.tar.gz.sha512
  rm -rf install-tl && mkdir install-tl
  tar -xzf install-tl-unx.tar.gz -C install-tl --strip-components=1
  # the profile uses ~ for readability; install-tl wants absolute paths
  sed "s#~/llm-envs/docs#$DOCS#g" "$ROOT/services/docs/texlive.profile" > install-tl/llm-docs.profile
  # install-tl verifies the package database signature with gpg
  nice -n 10 perl install-tl/install-tl -no-interaction -profile install-tl/llm-docs.profile -repository "$MIRROR"
fi

# LuaLaTeX looks fonts up in a name database. Build it once, inside the same sandbox layout the service uses
# (/opt/texlive, /usr/share/fonts), so lualatex runs do not rebuild it on every request.
cd "$ROOT/services/docs"
"$ROOT/envs/gateway/bin/python" - <<'EOF'
import asyncio, sandbox
r = asyncio.run(sandbox.texlive_setup())
print(r.out[-2000:])
raise SystemExit(r.code)
EOF
echo "TeX Live ready: $("$TL/2026/bin/x86_64-linux/pdflatex" --version | head -1)"
