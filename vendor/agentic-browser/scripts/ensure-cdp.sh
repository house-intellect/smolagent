#!/usr/bin/env bash
# ensure-cdp.sh — harness-agnostic launcher for the CDP debug browser.
#
# Brings up the debuggable browser (Chrome first, Yandex Browser fallback) on
# port 9222 with a dedicated debug profile seeded from the user's default
# profile, so cookies/logins carry over without contending with the user's
# own browser windows. Callable from ANY harness (bash, python, node, omp,
# smolagents):
#
#   bash ~/.agents/skills/agentic-browser/scripts/ensure-cdp.sh
#
# Exit 0 = CDP endpoint responds at $SMOLAGENT_CDP_URL (default
# http://127.0.0.1:9222); nonzero = failure. Status messages go to stderr;
# stdout stays clean for scripted callers.
#
# Env overrides: SMOLAGENT_CDP_URL, ENSURE_CDP_TIMEOUT (seconds, default 20).
set -u

CDP_URL="${SMOLAGENT_CDP_URL:-http://127.0.0.1:9222}"
HOME_DIR="${HOME:-$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)}"
TIMEOUT_SECS="${ENSURE_CDP_TIMEOUT:-20}"

log() { printf '%s\n' "$*" >&2; }

cdp_up() {
  curl -s -m 2 "$CDP_URL/json/version" 2>/dev/null \
    | grep -q '"webSocketDebuggerUrl"\|"Browser"'
}

if cdp_up; then
  log "ensure-cdp: CDP already up at $CDP_URL"
  exit 0
fi

# --- pick executable (same candidate order as the agentic-browser skill) ---
EXE=""
for c in /usr/bin/google-chrome-stable /usr/bin/google-chrome \
         /opt/google/chrome/chrome \
         /usr/bin/chromium-browser /usr/bin/chromium \
         /usr/bin/yandex-browser-stable /usr/bin/yandex-browser \
         /opt/yandex/browser/yandex-browser /opt/yandex/browser/yandex_browser; do
  if [ -x "$c" ]; then EXE="$c"; break; fi
done
if [ -z "$EXE" ]; then
  for c in google-chrome-stable google-chrome chromium-browser chromium \
           yandex-browser-stable yandex-browser; do
    p="$(command -v "$c" 2>/dev/null || true)"
    if [ -n "$p" ]; then EXE="$p"; break; fi
  done
fi
if [ -z "$EXE" ]; then
  log "ensure-cdp: no browser executable found (Chrome or Yandex Browser)."
  exit 1
fi

case "$EXE" in
  *[Cc]hrome*|*[Cc]hromium*) CHROME_LIKE=1 ;;
  *) CHROME_LIKE=0 ;;
esac

# --- locate the real profile of the same browser family ---
if [ "$CHROME_LIKE" = 1 ]; then
  CANDS=("$HOME_DIR/.config/google-chrome" "$HOME_DIR/.config/chromium" \
         "$HOME_DIR/.config/yandex-browser")
else
  CANDS=("$HOME_DIR/.config/yandex-browser" "$HOME_DIR/.config/yandex-browser-beta" \
         "$HOME_DIR/.config/google-chrome" "$HOME_DIR/.config/chromium")
fi
REAL=""
for d in "${CANDS[@]}"; do
  if [ -d "$d/Default" ]; then REAL="$d"; break; fi
done
if [ -z "$REAL" ]; then REAL="${CANDS[0]}"; fi

if [ "$CHROME_LIKE" = 1 ]; then
  DEBUG="$HOME_DIR/.config/chrome-cdp"
else
  DEBUG="$HOME_DIR/.config/yandex-browser-debug-profile"
fi
mkdir -p "$DEBUG"

# stale singleton locks in both profiles
rm -f "$REAL"/Singleton* "$DEBUG"/Singleton* 2>/dev/null || true

CACHE_EXCLUDES=(Cache "Code Cache" GrShaderCache ShaderCache GraphiteDawnCache
                GPUCache "Crash Reports" Crashpad BrowserMetrics
                "Component Updater" "Segmentation Platform")

is_excluded() {
  local n="$1" x
  case "$n" in Singleton*|BrowserMetrics-*) return 0 ;; esac
  for x in "${CACHE_EXCLUDES[@]}"; do
    if [ "$n" = "$x" ]; then return 0; fi
  done
  return 1
}

if [ "$CHROME_LIKE" = 1 ]; then
  # COPY seed: the debug profile carries logins without locking the real one.
  if [ ! -d "$DEBUG/Default" ]; then
    log "ensure-cdp: seeding $DEBUG from $REAL (copy, caches excluded)"
    for ent in "$REAL"/* "$REAL"/.[!.]*; do
      [ -e "$ent" ] || continue
      n="$(basename "$ent")"
      if is_excluded "$n"; then continue; fi
      cp -a "$ent" "$DEBUG/" 2>/dev/null || true
    done
  fi
else
  # SYMLINK FARM (Yandex): debug profile points at the real one.
  for ent in "$REAL"/* "$REAL"/.[!.]*; do
    [ -e "$ent" ] || continue
    n="$(basename "$ent")"
    case "$n" in Singleton*) continue ;; esac
    ln -sfn "$ent" "$DEBUG/$n" 2>/dev/null || true
  done
fi

# Kill ONLY stale instances of THIS debug profile, never the user's windows.
pkill -9 -f -- "--user-data-dir=$DEBUG" 2>/dev/null || true
sleep 0.6

DISPLAY="${DISPLAY:-:0}"
log "ensure-cdp: launching $EXE on port 9222 (profile $DEBUG)"
# setsid: new session, so the browser survives the caller's process group
# being killed (tool-job timeouts, shell exits) — not just SIGHUP.
setsid nohup "$EXE" \
  --remote-debugging-port=9222 \
  --remote-allow-origins='*' \
  --user-data-dir="$DEBUG" \
  --no-first-run \
  --no-default-browser-check \
  --restore-last-session \
  >/dev/null 2>&1 &
disown 2>/dev/null || true

deadline=$(( $(date +%s) + TIMEOUT_SECS ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep 0.5
  if cdp_up; then
    ver="$("$EXE" --version 2>/dev/null || true)"
    log "ensure-cdp: CDP up at $CDP_URL ${ver:+($ver)}"
    exit 0
  fi
done

log "ensure-cdp: $EXE launched but $CDP_URL did not respond within ${TIMEOUT_SECS}s"
exit 1