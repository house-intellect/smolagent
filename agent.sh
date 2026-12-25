#!/bin/sh
STACK_DIR="$HOME/local-ai-stack"
# Repo root = the directory containing this script (works from any clone/cwd,
# and through symlinks such as ~/agent.sh -> repo/agent.sh).
SELF="$0"
while [ -L "$SELF" ]; do
    LINK=$(readlink "$SELF")
    case "$LINK" in
        /*) SELF="$LINK" ;;
        *) SELF="$(dirname -- "$SELF")/$LINK" ;;
    esac
done
SMOL_DIR="$(CDPATH= cd -- "$(dirname -- "$SELF")" && pwd)"
# Machine-local environment (e.g. GRAPHIX_TARGET for the remote Strata engine).
# Not part of the repo; create it to avoid exporting vars by hand every run.
if [ -f "$HOME/.config/smolagent/env.sh" ]; then
    . "$HOME/.config/smolagent/env.sh"
fi
SCRIPT_PATH="$SMOL_DIR/smolagent.py"
PYTHON_EXEC="$SMOL_DIR/.venv/bin/python"

STRATA_HOST="${STRATA_HOST:-127.0.0.1}"
# Remote fallback: when Strata is not installed locally, tunnel to this host's
# Strata engine over SSH (same model + KV-cache config as the local one).
GRAPHIX_TARGET="${GRAPHIX_TARGET:-}"
GRAPHIX_REMOTE_PORT="${GRAPHIX_REMOTE_PORT:-8080}"
STRATA_STATE_DIR="$HOME/.local/state/strata"
STRATA_BIN="${STRATA_BIN:-$(command -v strata 2>/dev/null || echo "$HOME/.local/bin/strata")}"

# Auto-detect port/profile from Strata launch state if not explicitly overridden
DETECTED_MODEL=""
DETECTED_PORT=""
if [ -d "$STRATA_STATE_DIR/launch" ]; then
    for cfg in $(ls -t "$STRATA_STATE_DIR/launch/"*.json 2>/dev/null); do
        case "$cfg" in
            *.choices.json) continue ;;
        esac
        DETECTED_MODEL=$(sed -n 's/.*"model_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$cfg" | head -n1)
        DETECTED_PORT=$(sed -n 's/.*"port"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$cfg" | head -n1)
        if [ -n "$DETECTED_MODEL" ] || [ -n "$DETECTED_PORT" ]; then
            break
        fi
    done
fi

STRATA_PORT="${STRATA_PORT:-${DETECTED_PORT:-8080}}"
STRATA_PRESET="${STRATA_PRESET:-$DETECTED_MODEL}"
STRATA_PROFILE="${STRATA_PROFILE:-${DETECTED_MODEL:+launch-$DETECTED_MODEL}}"
STRATA_MODEL="${STRATA_MODEL:-}"

# Auto-detect system CA bundle (supports ALT Linux, Debian/Ubuntu, RHEL/CentOS)
detect_system_ca() {
    ca_candidates="/usr/share/ca-certificates/ca-bundle.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt"
    for ca_path in $ca_candidates; do
        if [ -f "$ca_path" ]; then
            if grep -qi "Kaspersky" "$ca_path" 2>/dev/null; then
                export SSL_CERT_FILE="$ca_path"
                export CURL_CA_BUNDLE="$ca_path"
                export REQUESTS_CA_BUNDLE="$ca_path"
                return 0
            elif [ -z "$SSL_CERT_FILE" ]; then
                export SSL_CERT_FILE="$ca_path"
                export CURL_CA_BUNDLE="$ca_path"
                export REQUESTS_CA_BUNDLE="$ca_path"
            fi
        fi
    done
}
detect_system_ca

# 1. Capture prompt, text files, image, and model arguments (POSIX compatible)
PROMPT_TEXT=""
FILE_ARG=""
IMAGE_ARG=""
IMAGE_ARGS=""
MODEL_ARG="$STRATA_MODEL"
NON_INTERACTIVE_ARG=""
THINKING_ARG=""
LIST_MODELS=0
VERBOSE=0

while [ $# -gt 0 ]; do
    case "$1" in
        -f|--file)
            FILE_ARG="$2"
            shift 2
            ;;
        -i|--image)
            IMAGE_ARGS="$IMAGE_ARGS -i $2"
            IMAGE_ARG="$2"
            shift 2
            ;;
        -m|--model)
            MODEL_ARG="$2"
            shift 2
            ;;
        -n|--non-interactive)
            NON_INTERACTIVE_ARG="-n"
            shift
            ;;
        -t|--thinking)
            THINKING_ARG="-t"
            shift
            ;;
        -v|--verbose)
            VERBOSE=1
            shift
            ;;
        -l|--list-models)
            LIST_MODELS=1
            shift
            ;;
        *)
            if [ -z "$PROMPT_TEXT" ]; then
                PROMPT_TEXT="$1"
            else
                PROMPT_TEXT="$PROMPT_TEXT $1"
            fi
            shift
            ;;
    esac
done

if [ $LIST_MODELS -eq 0 ]; then
    if [ -z "$PROMPT_TEXT" ] && [ ! -t 0 ]; then
        PROMPT_TEXT=$(cat)
    fi

    if [ -z "$PROMPT_TEXT" ] && [ -z "$FILE_ARG" ] && [ -z "$IMAGE_ARG" ]; then
        if [ ! -t 0 ]; then
            echo "Error: No prompt, text file, or image provided."
            echo "Usage: $0 [-m model] [-t] [-v] [-f file] [-i image_or_folder] [-l] \"Your prompt here\""
            echo "Use '$0 -t' to run with high reasoning effort."
            echo "Use '$0 -l' to list available models from the local Strata server."
            exit 1
        fi
    fi
fi

TASK_PROMPT="$PROMPT_TEXT"

if [ -n "$FILE_ARG" ]; then
    if [ -f "$FILE_ARG" ]; then
        FILE_CONTENT=$(cat "$FILE_ARG")
        TASK_PROMPT="$TASK_PROMPT

--- File: $FILE_ARG ---
$FILE_CONTENT"
    else
        echo "Warning: File '$FILE_ARG' not found."
    fi
fi

if [ -f "$HOME/.bashrc" ]; then
    . "$HOME/.bashrc" 2>/dev/null || true
fi

unset all_proxy ALL_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY

# 2. Ensure a Strata server is reachable: local start script, local binary,
# --- or (when Strata is not installed locally at all) an SSH tunnel to a remote host.
STRATA_URL="http://$STRATA_HOST:$STRATA_PORT"
STRATA_API_BASE="$STRATA_URL/v1"

strata_ready() {
    curl --noproxy "*" --max-time 3 -s -f "$STRATA_URL/health" 2>/dev/null | grep -q '"service"[[:space:]]*:[[:space:]]*"strata"'
}

STRATA_START_SCRIPT="${STRATA_START_SCRIPT:-$HOME/strata_start.sh}"
TUNNEL_PID=""

if ! strata_ready; then
    if [ -x "$STRATA_START_SCRIPT" ]; then
        echo "Strata is not running on $STRATA_URL; starting via $STRATA_START_SCRIPT..."
        if [ -n "$STRATA_PRESET" ]; then
            "$STRATA_START_SCRIPT" --preset "$STRATA_PRESET" -- --port "$STRATA_PORT" || exit 1
        else
            "$STRATA_START_SCRIPT" -- --port "$STRATA_PORT" || exit 1
        fi
    elif [ -x "$STRATA_BIN" ]; then
        STARTED=0
        if [ -n "$STRATA_PROFILE" ]; then
            echo "Starting Strata runtime profile '$STRATA_PROFILE' on port $STRATA_PORT..."
            if "$STRATA_BIN" runtime start --profile "$STRATA_PROFILE" --wait 120 >/dev/null 2>&1; then
                STARTED=1
            fi
        fi

        if [ $STARTED -eq 0 ] && ! strata_ready; then
            STRATA_LOG="$STACK_DIR/strata_agent.log"
            if [ -n "$STRATA_PRESET" ]; then
                echo "Launching Strata preset '$STRATA_PRESET' on port $STRATA_PORT..."
                nohup "$STRATA_BIN" launch --preset "$STRATA_PRESET" --port "$STRATA_PORT" --no-tui > "$STRATA_LOG" 2>&1 &
            else
                echo "Launching Strata on port $STRATA_PORT..."
                nohup "$STRATA_BIN" launch --port "$STRATA_PORT" --no-tui > "$STRATA_LOG" 2>&1 &
            fi

            i=1
            while [ $i -le 120 ]; do
                if strata_ready; then
                    break
                fi
                sleep 1
                i=$((i + 1))
            done
        fi
    else
        # Strata is not installed locally: tunnel to the remote Strata engine
        # (same config) and use that instead.
        if [ -z "$GRAPHIX_TARGET" ]; then
            echo "Error: Strata not installed locally and not running on $STRATA_URL."
            echo "Set GRAPHIX_TARGET=user@host to tunnel to a remote Strata engine."
            exit 1
        fi
        echo "Strata not installed locally and not running on $STRATA_URL; tunnelling to $GRAPHIX_TARGET..."
        ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
            -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
            -N -L "$STRATA_PORT:127.0.0.1:$GRAPHIX_REMOTE_PORT" "$GRAPHIX_TARGET" &
        TUNNEL_PID=$!

        i=1
        while [ $i -le 20 ]; do
            if strata_ready; then
                break
            fi
            if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
                echo "Error: SSH tunnel to $GRAPHIX_TARGET exited before Strata became ready."
                exit 1
            fi
            sleep 1
            i=$((i + 1))
        done
    fi

    if ! strata_ready; then
        echo "Error: Strata server failed to become ready on $STRATA_URL."
        if [ -f "$STACK_DIR/strata_agent.log" ]; then
            tail -n 20 "$STACK_DIR/strata_agent.log"
        fi
        [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null
        exit 1
    fi
fi

export SMOLAGENT_API_BASE="$STRATA_API_BASE"
export OPENAI_BASE_URL="$STRATA_API_BASE"
export OPENAI_API_BASE="$STRATA_API_BASE"
export OPENAI_API_KEY="${OPENAI_API_KEY:-not-needed}"
if [ -n "$STRATA_MODEL" ]; then
    export STRATA_MODEL
elif [ -n "$DETECTED_MODEL" ]; then
    export STRATA_MODEL="$DETECTED_MODEL"
fi
if [ -n "${MODEL_ARG:-}" ]; then
    export MODEL="$MODEL_ARG"
elif [ -n "${STRATA_MODEL:-}" ] && [ -z "${MODEL:-}" ]; then
    export MODEL="$STRATA_MODEL"
fi

# Verbose diagnostics: structured event log (durations/TPS/cached tokens) plus
# the exact prompt+tools sent to Strata each step. See smolagent.py VERBOSE_LOG.
if [ "$VERBOSE" = "1" ]; then
    export SMOLAGENT_VERBOSE=1
    : "${SMOLAGENT_VERBOSE_LOG:=/tmp/smolagent_verbose.log}"
    export SMOLAGENT_VERBOSE_LOG
    {
        echo ""
        echo "===== RUN $(date '+%Y-%m-%d %H:%M:%S') model=${MODEL:-?} ====="
    } >> "$SMOLAGENT_VERBOSE_LOG"
fi

# 3. Run Python agent (POSIX compatible argument passing)
if [ $LIST_MODELS -eq 1 ]; then
    env -u all_proxy -u ALL_PROXY -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY "$PYTHON_EXEC" "$SCRIPT_PATH" --api-base "$STRATA_API_BASE" -l
elif [ -n "$TASK_PROMPT" ]; then
    env -u all_proxy -u ALL_PROXY -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY "$PYTHON_EXEC" "$SCRIPT_PATH" --api-base "$STRATA_API_BASE" ${NON_INTERACTIVE_ARG:+"$NON_INTERACTIVE_ARG"} ${THINKING_ARG:+"$THINKING_ARG"} ${MODEL_ARG:+-m "$MODEL_ARG"} $IMAGE_ARGS "$TASK_PROMPT"
else
    env -u all_proxy -u ALL_PROXY -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY "$PYTHON_EXEC" "$SCRIPT_PATH" --api-base "$STRATA_API_BASE" ${NON_INTERACTIVE_ARG:+"$NON_INTERACTIVE_ARG"} ${THINKING_ARG:+"$THINKING_ARG"} ${MODEL_ARG:+-m "$MODEL_ARG"} $IMAGE_ARGS
fi
AGENT_RC=$?

# Tear down the SSH tunnel started in step 2 (if any).
if [ -n "$TUNNEL_PID" ]; then
    kill "$TUNNEL_PID" 2>/dev/null
    wait "$TUNNEL_PID" 2>/dev/null
fi
exit $AGENT_RC
