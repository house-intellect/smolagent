#!/bin/sh
# silent_run.sh -- run agent.sh fully detached, wait quietly, then report.
#
# Usage:
#   ./silent_run.sh <minutes> [-- <agent.sh args...>]
#   ./silent_run.sh 5 -- -v -n "Summarize the project in /path/to/project"
#
# The agent runs in the background with its console output captured to a log
# file. This script sleeps (polling once per second, exiting early if the
# agent finishes) and only then prints: process status, the console tail, and
# a summary of the verbose event log when -v was passed.
#
# If the agent is still running when the wait expires, it is left running and
# its log path is printed for later inspection.

# Repo root = the directory containing this script (works from any clone/cwd).
SMOL_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
AGENT="$SMOL_DIR/agent.sh"

case "$1" in
    -h|--help) echo "usage: $0 <minutes> [-- <agent.sh args...>]"; exit 0 ;;
esac
WAIT_MIN="$1"
[ -n "$WAIT_MIN" ] || { echo "usage: $0 <minutes> [-- <agent.sh args...>]"; exit 1; }
case "$WAIT_MIN" in
    ''|*[!0-9]*) echo "usage: $0 <minutes> [-- <agent.sh args...>]"; exit 1 ;;
esac
shift
[ "$1" = "--" ] && shift

if [ ! -x "$AGENT" ]; then
    echo "Error: $AGENT not found or not executable."
    exit 1
fi

CONSOLE_LOG="$(mktemp /tmp/smolagent_silent_XXXXXX.log)"
VERBOSE_LOG="${SMOLAGENT_VERBOSE_LOG:-/tmp/smolagent_verbose.log}"
WANT_VERBOSE=0
for a in "$@"; do
    if [ "$a" = "-v" ] || [ "$a" = "--verbose" ]; then
        WANT_VERBOSE=1
    fi
done

echo "launching: $AGENT $* (console -> $CONSOLE_LOG)"
nohup "$AGENT" "$@" </dev/null >"$CONSOLE_LOG" 2>&1 &
PID=$!
echo "pid=$PID waiting up to ${WAIT_MIN}m (early exit when the agent finishes)"

i=0
while [ "$i" -lt $((WAIT_MIN * 60)) ]; do
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
    i=$((i + 1))
done

if kill -0 "$PID" 2>/dev/null; then
    echo "STILL RUNNING after ${WAIT_MIN}m (pid $PID); left running."
    echo "console: $CONSOLE_LOG"
    [ "$WANT_VERBOSE" = "1" ] && echo "verbose: $VERBOSE_LOG"
    exit 0
fi

wait "$PID" 2>/dev/null
RC=$?
echo "agent exited rc=$RC after ~${i}s"

echo
echo "----- console tail (last 40 lines) -----"
tail -n 40 "$CONSOLE_LOG"

if [ "$WANT_VERBOSE" = "1" ] && [ -f "$VERBOSE_LOG" ]; then
    echo
    echo "----- verbose event summary ($VERBOSE_LOG) -----"
    echo "llm_perf events: $(grep -c ' llm_perf ' "$VERBOSE_LOG")"
    echo "tool events:     $(grep -c ' tool ' "$VERBOSE_LOG")"
    echo "req_start:       $(grep -c ' req_start ' "$VERBOSE_LOG")"
    echo
    echo "last llm_perf lines:"
    grep ' llm_perf ' "$VERBOSE_LOG" | tail -n 5
fi

echo
echo "full console log: $CONSOLE_LOG"
