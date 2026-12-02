#!/usr/bin/env bash
# Push services/api_keys/static/loader.js (Open WebUI customizations) everywhere it is served:
#  - the key service (public URL, Funnel route /static/loader.js): restart llm-apikeys
#  - Open WebUI itself (http://localhost:8080 and any non-Funnel access): its live static copy. Its source
#    frontend/static/loader.js is a symlink to ours, so Open WebUI also re-copies it on every start.
# Re-run after upgrading Open WebUI (an upgrade replaces the symlink with its empty loader.js).
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
SRC="$(realpath "$ROOT/services/api_keys/static/loader.js")"
OW="$("$ROOT/envs/webui/bin/python" -c 'import open_webui,os;print(os.path.dirname(open_webui.__file__))')"
ln -sfn "$SRC" "$OW/frontend/static/loader.js.new" && mv -T "$OW/frontend/static/loader.js.new" "$OW/frontend/static/loader.js"
cp "$SRC" "$OW/static/loader.js.new" && mv -f "$OW/static/loader.js.new" "$OW/static/loader.js"
systemctl --user restart llm-apikeys
sleep 3
for u in http://127.0.0.1:8080/static/loader.js http://127.0.0.1:8002/static/loader.js; do
  cmp -s <(curl -s "$u") "$SRC" && echo "OK   $u" || echo "DIFF $u"
done
