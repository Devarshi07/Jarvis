#!/usr/bin/env bash
# Apply the guardrail/OCR rollout: gateway service, Open WebUI routed through it, vLLM image cap.
# Downtime: Open WebUI ~30 s, model ~2 min. Rollback: restore webui-data/webui.db.bak-*,
# `git`-less: previous configs are noted in bench/REPORT.md.
set -uo pipefail
cd "$HOME/llm-inference"
wait_http() { for _ in $(seq 1 150); do curl -sf -m 3 "$1" >/dev/null && return 0; sleep 2; done; echo "TIMEOUT $1"; return 1; }
echo "== 1/4 gateway as a sandboxed service"
pkill -f "[u]vicorn gateway.app:app" ; sleep 2
cp systemd/llm-gateway.service ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now llm-gateway.service && wait_http http://127.0.0.1:8001/health && echo "gateway up"
echo "== 2/4 Open WebUI -> gateway (persisted settings + env)"
cp systemd/llm-webui.service ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user stop llm-webui.service; sleep 2
envs/webui/bin/python scripts/apply_webui_settings.py || { systemctl --user start llm-webui.service; exit 1; }
systemctl --user start llm-webui.service && wait_http http://127.0.0.1:8080/health && echo "webui up"
echo "== 3/4 vLLM with runtime image cap"
systemctl --user restart llm-vllm.service && wait_http http://127.0.0.1:8000/health && echo "vllm up"
echo "== 4/4 verification"
./scripts/health.sh
