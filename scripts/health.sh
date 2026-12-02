#!/usr/bin/env bash
# One-screen health check for the whole stack.
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
KEY=$(grep '^VLLM_API_KEY=' "$ROOT/.env" | cut -d= -f2)
ok() { printf "  %-22s \033[32mOK\033[0m %s\n" "$1" "$2"; }
bad() { printf "  %-22s \033[31mFAIL\033[0m %s\n" "$1" "$2"; }
echo "LLM stack health ($(date '+%F %T'))"
A="$ROOT/logs/audit/$(date +%F).jsonl"
curl -sf -m 5 localhost:8000/health >/dev/null && ok "vLLM" "127.0.0.1:8000" || bad "vLLM" "not responding"
M=$(curl -sf -m 5 -H "Authorization: Bearer $KEY" localhost:8000/v1/models | grep -o '"id":"[^"]*"' | head -1)
[[ -n $M ]] && ok "model" "$M" || bad "model" "none listed"
G=$(curl -sf -m 5 localhost:8001/health); [[ $G == *'"vllm":true'*'"guard":true'* ]] && ok "guardrail gateway" "127.0.0.1:8001 (guard loaded)" || bad "guardrail gateway" "${G:-not responding}"
curl -sf -m 5 localhost:8080/health >/dev/null && ok "Open WebUI" "127.0.0.1:8080" || bad "Open WebUI" "not responding"
curl -sf -m 5 localhost:8002/keys/health >/dev/null && ok "API keys service" "127.0.0.1:8002 (/v1, /keys)" || bad "API keys service" "not responding"
curl -sf -m 5 localhost:8090/invites/health >/dev/null && ok "Invite gateway" "127.0.0.1:8090" || bad "Invite gateway" "not responding"
curl -sf -m 5 localhost:8888/healthz >/dev/null && ok "SearXNG web search" "127.0.0.1:8888" || bad "SearXNG web search" "not responding"
if command -v tailscale >/dev/null; then
  F=$(tailscale funnel status 2>/dev/null | grep -m1 -oE 'https://[^ ]+')
  [[ -n $F ]] && ok "Tailscale Funnel" "$F" || bad "Tailscale Funnel" "not active"
else bad "Tailscale" "not installed"; fi
G=$(nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu --format=csv,noheader)
ok "GPU" "$G"
R=$(curl -sf -m 5 localhost:8000/metrics | awk '/^vllm:num_requests_running/{r=$2} /^vllm:num_requests_waiting/{w=$2} /^vllm:kv_cache_usage_perc/{k=$2} END{printf "running %s, waiting %s, KV %.0f%%", r, w, k*100}')
ok "load" "$R"
ok "RAM" "$(free -h | awk '/Mem:/{print $3" used, "$7" available"}')"
for s in llm-vllm llm-gateway llm-webui llm-invites llm-apikeys llm-searxng; do
  st=$(systemctl --user is-active $s 2>/dev/null); [[ $st == active ]] && ok "$s.service" "$st" || bad "$s.service" "${st:-not installed}"
done
[[ -f $A ]] && ok "today's audit" "$(grep -c . "$A") events, $(grep -c '"blocked": \["' "$A") blocked, $(grep -c rate_limited "$A") rate-limited"
# 24/7: starts at boot without anyone logging in, never sleeps, hung services get restarted
[[ $(loginctl show-user "$USER" -p Linger --value) == yes ]] && ok "start at boot" "linger on (no login needed)" || bad "start at boot" "linger off: loginctl enable-linger $USER"
NE=$(for u in llm-vllm llm-gateway.socket llm-gateway llm-webui llm-invites llm-nosleep llm-watchdog.timer llm-backup.timer; do [[ $(systemctl --user is-enabled $u 2>/dev/null) == enabled ]] || echo -n "$u "; done)
[[ -z $NE ]] && ok "enabled at boot" "all units" || bad "enabled at boot" "not enabled: $NE"
systemd-inhibit --list --no-pager 2>/dev/null | grep -q llm-inference && ok "sleep blocked" "llm-nosleep inhibitor held" || bad "sleep blocked" "no inhibitor: PC may suspend"
W="$ROOT/logs/watchdog.log"; [[ -f $W ]] && ok "watchdog" "last event: $(tail -1 "$W")" || ok "watchdog" "no incidents logged"
ok "uptime" "$(uptime -p), booted $(uptime -s)"
