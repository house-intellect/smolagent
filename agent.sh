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
# Not part of the repo. Resolve -> create -> source: a fresh machine gets a
# template file automatically, then missing values are prompted for below.
SMOL_ENV="${SMOL_ENV:-$HOME/.config/smolagent/env.sh}"
if [ ! -f "$SMOL_ENV" ]; then
    mkdir -p "$(dirname "$SMOL_ENV")" 2>/dev/null
    if cat > "$SMOL_ENV" 2>/dev/null <<'ENVEOF'
# Machine-local environment for smolagent (sourced by agent.sh; not in the repo).
# agent.sh prompts and appends values here on first run; or fill them in by hand:
#export GRAPHIX_TARGET=user@host     # remote Strata engine, tunneled over SSH
#export GRAPHIX_REMOTE_PORT=8080
ENVEOF
    then
        chmod 600 "$SMOL_ENV" 2>/dev/null
        echo "Created $SMOL_ENV (machine-local env; not part of the repo)."
    fi
fi
if [ -f "$SMOL_ENV" ]; then
    . "$SMOL_ENV"
fi
SCRIPT_PATH="$SMOL_DIR/smolagent.py"
PYTHON_EXEC="${PYTHON_EXEC:-$SMOL_DIR/.venv/bin/python}"

# 0. Resolve the Python environment at the expected location; if it is absent
#    or unusable (missing interpreter or deps), create it — asking the user
#    which method to use when interactive.
python_env_ok() {
    [ -x "$PYTHON_EXEC" ] && "$PYTHON_EXEC" -c \
        'import smolagents, openai, rich, prompt_toolkit, websocket' >/dev/null 2>&1
}

create_env_with() {
    case "$1" in
        uv)
            command -v uv >/dev/null 2>&1 || return 1
            uv venv "$SMOL_DIR/.venv" >/dev/null 2>&1 &&
                uv pip install --python "$PYTHON_EXEC" -q \
                    -r "$SMOL_DIR/requirements.txt" >/dev/null 2>&1
            ;;
        venv)
            command -v python3 >/dev/null 2>&1 || return 1
            python3 -m venv "$SMOL_DIR/.venv" >/dev/null 2>&1 &&
                "$PYTHON_EXEC" -m pip install -q \
                    -r "$SMOL_DIR/requirements.txt" >/dev/null 2>&1
            ;;
        getpip)
            command -v python3 >/dev/null 2>&1 || return 1
            rm -rf "$SMOL_DIR/.venv"
            python3 -m venv --without-pip "$SMOL_DIR/.venv" >/dev/null 2>&1 || return 1
            GETPIP=""
            if command -v curl >/dev/null 2>&1; then
                GETPIP=$(curl -fsSL https://bootstrap.pypa.io/get-pip.py 2>/dev/null) || GETPIP=""
            elif command -v wget >/dev/null 2>&1; then
                GETPIP=$(wget -qO- https://bootstrap.pypa.io/get-pip.py 2>/dev/null) || GETPIP=""
            fi
            [ -n "$GETPIP" ] || return 1
            printf '%s\n' "$GETPIP" | "$PYTHON_EXEC" - >/dev/null 2>&1 || return 1
            "$PYTHON_EXEC" -m pip install -q \
                -r "$SMOL_DIR/requirements.txt" >/dev/null 2>&1
            ;;
    esac
}

if ! python_env_ok; then
    echo "Python environment not usable at $PYTHON_EXEC (missing or incomplete)."
    REPLY_CHOICE=""
    if [ -t 0 ]; then
        printf 'Create it how?  1=uv  2=python3-venv+pip  3=venv --without-pip + get-pip [1-3]: '
        IFS= read -r REPLY_CHOICE || REPLY_CHOICE=""
    fi
    case "$REPLY_CHOICE" in
        1) create_env_with uv ;;
        2) create_env_with venv ;;
        *) create_env_with getpip ;;
    esac
    if ! python_env_ok; then
        echo "Error: environment creation failed at $PYTHON_EXEC."
        echo "Fix manually (e.g. sudo apt install python3-venv, or install uv) and re-run."
        exit 1
    fi
    echo "Created $SMOL_DIR/.venv ($("$PYTHON_EXEC" --version 2>&1))."
fi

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
        if [ -z "$GRAPHIX_TARGET" ] && [ -t 0 ]; then
            printf 'Strata is not installed locally and GRAPHIX_TARGET is unset.\nRemote Strata engine target (user@host), blank to abort: '
            IFS= read -r REPLY_TARGET || REPLY_TARGET=""
            case "$REPLY_TARGET" in
                *[!A-Za-z0-9._@-]*)
                    echo "Invalid target '$REPLY_TARGET' (expected user@host)."
                    REPLY_TARGET=""
                    ;;
            esac
            if [ -n "$REPLY_TARGET" ]; then
                printf 'Strata port on %s [%s]: ' "$REPLY_TARGET" "${GRAPHIX_REMOTE_PORT:-8080}"
                IFS= read -r REPLY_PORT || REPLY_PORT=""
                case "$REPLY_PORT" in
                    ''|*[!0-9]*) REPLY_PORT="${GRAPHIX_REMOTE_PORT:-8080}" ;;
                esac
                GRAPHIX_TARGET="$REPLY_TARGET"
                GRAPHIX_REMOTE_PORT="$REPLY_PORT"
                {
                    printf '\n# Added by agent.sh %s\nexport GRAPHIX_TARGET=%s\nexport GRAPHIX_REMOTE_PORT=%s\n' \
                        "$(date +%Y-%m-%d)" "$GRAPHIX_TARGET" "$GRAPHIX_REMOTE_PORT"
                } >> "$SMOL_ENV" 2>/dev/null
                echo "Persisted to $SMOL_ENV."
            fi
        fi
        if [ -z "$GRAPHIX_TARGET" ]; then
            echo "Error: Strata not installed locally and not running on $STRATA_URL."
            echo "Set GRAPHIX_TARGET=user@host in $SMOL_ENV to tunnel to a remote Strata engine."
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
