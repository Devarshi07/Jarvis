#!/usr/bin/env bash
# Runs every minute (llm-watchdog.timer). systemd already restarts services that crash; this catches the ones
# that are still running but no longer answer (a hung vLLM engine, a wedged web server). A service is
# restarted after 3 failed checks in a row, and never while it is still starting up.
# Log: logs/watchdog.log
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
STATE="$ROOT/logs/.watchdog"; mkdir -p "$STATE"
LOG="$ROOT/logs/watchdog.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

check() {  # unit url grace_seconds
  local unit=$1 url=$2 grace=$3 f="$STATE/$1"
  [[ $(systemctl --user is-active "$unit") == active ]] || { rm -f "$f"; return; }   # stopped/starting: systemd's job
  local since; since=$(systemctl --user show "$unit" -p ActiveEnterTimestampMonotonic --value)
  local up=$(( $(awk '{print int($1)}' /proc/uptime) - since / 1000000 ))
  (( up < grace )) && return                                                          # still loading
  if curl -sf -m 10 "$url" >/dev/null; then
    [[ -f $f ]] && log "$unit healthy again"; rm -f "$f"; return
  fi
  local n=$(( $(cat "$f" 2>/dev/null || echo 0) + 1 )); echo $n > "$f"
  log "$unit health check failed ($n/3): $url"
  if (( n >= 3 )); then
    log "$unit unresponsive for 3 checks: restarting"
    rm -f "$f"; systemctl --user restart --no-block "$unit"
  fi
}

check llm-vllm    http://127.0.0.1:8000/health 600
check llm-gateway http://127.0.0.1:8001/health 120
check llm-webui   http://127.0.0.1:8080/health 300
check llm-invites http://127.0.0.1:8090/invites/health 60

# Funnel can't be repaired without operator rights; record it so health.sh / the log shows it.
if command -v tailscale >/dev/null && ! tailscale funnel status 2>/dev/null | grep -q "Funnel on"; then
  log "Tailscale Funnel is OFF: the site is unreachable from outside"
fi
# keep the log small
[[ -f $LOG ]] && (( $(wc -l < "$LOG") > 5000 )) && tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
exit 0
