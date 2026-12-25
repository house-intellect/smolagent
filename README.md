# smolagent

A minimal tool-calling agent harness built on [smolagents](https://github.com/huggingface/smolagents),
designed to run against a local [Strata](https://github.com/strata) OpenAI-compatible inference
server (default `http://127.0.0.1:8080/v1`). One Python file, one launcher script, nine tools.

## Features

- **Tool-calling agent loop** with live per-step stats: tokens in/out, TPS, prefill vs decode
  time, cached-token hit rate, and context-window usage (`📊 [post-step]` lines).
- **Step duration breakdown**: LLM thinking time vs tool execution time, per step.
- **Automatic context handoff**: the context window is discovered from the running server; at
  ~90% full the session writes a roster + handoff note and restarts a fresh agent with that
  context (`~/.local/state/smolagent/` keeps the roster history).
- **Persistent prompt history** (`~/.smolagent_history`): Up/Down to recall, Ctrl+R to search,
  Alt+Shift+C to copy the last agent output to the clipboard.
- **Server auto-management** (`agent.sh`): auto-detects port/model from Strata launch state,
  starts Strata via `~/strata_start.sh` or the `strata` binary if not running, or — when Strata
  is not installed locally at all — opens an SSH tunnel to a remote Strata engine
  (`GRAPHIX_TARGET=user@host`).
- **Input support**: images (`-i`, files/folders/URLs), text-file attachment (`-f`),
  thinking/reasoning mode (`-t`), model selection (`-m`), model listing (`-l`).
- **Verbose diagnostics** (`-v`): structured event log (per-step durations, TPS, cached tokens,
  exact prompt+tools sent to the server) at `/tmp/smolagent_verbose.log`.
- **Silent background runs** (`silent_run.sh`): launch detached, wait quietly, get a report.
- **Vendored skills**: the browser/vision/web-search skill scripts the tools need ship inside
  the repo under `vendor/` — no global skill install required (see below).

## Tools

| Tool | What it does |
|---|---|
| `execute_bash` / `bash_tool` | Run a shell command or full multiline script in `/bin/bash` (120 s timeout), return stdout/stderr. |
| `agentic_browser_tool` | Drive the CDP Chrome on port 9222 through the vendored `agentic-browser` skill (`agent.js`): navigate, click, type, read DOM, run JS. Auto-launches the debug browser via `ensure-cdp.sh` when needed. |
| `quizmaster` | Owns the full browser quiz loop: waits for questions (MCQ or open-ended), solves them with the local model, selects/types answers via `agent.js`. |
| `gemini_consult` | Consult the logged-in Gemini web session over CDP (cavespeak-style prompt in, reply out), with a pinned conversation id for multi-turn follow-ups. See the [gemini-consult-skill](https://github.com/house-intellect/gemini-consult-skill) repo for the mechanics. |
| `handoff_tool` | Write the session roster/handoff note and (optionally) spawn a fresh agent session. |
| `vision_tool` | Analyze one or more images/screenshots/diagrams/URLs in a single request through the vendored `vision` skill's OpenAI-compatible vision endpoint. |
| `web_search` | Live web search via the vendored `web-search` skill: keyless multi-engine fallback (Exa MCP, DDGS DuckDuckGo/Bing/Wikipedia, Keenable), or Firecrawl when `FIRECRAWL_API_KEY` is set. |
| `web_fetch` | Fetch a URL and return readable content as Markdown (direct HTML→Markdown with Jina Reader fallback), also via the `web-search` skill. |

## Setup

Requirements: Python 3.11+, Node.js (for the browser skill), and a running Strata server
(local, or remote via SSH tunnel).

```sh
git clone https://github.com/house-intellect/smolagent.git
cd smolagent

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Browser automation dependency (puppeteer) for the vendored agentic-browser skill:
cd vendor/agentic-browser && npm install && cd ../..
```

`requirements.txt`: `smolagents==1.26.0`, `rich`, `prompt_toolkit`, `websocket-client`
(the last is used by `gemini_consult` for CDP websockets).

No API keys are required for the default local setup: the Strata server needs no auth
(`OPENAI_API_KEY` defaults to `not-needed`).

### Vendored skills

The tools resolve their helper scripts from `~/.agents/skills/<skill>/scripts/` first and fall
back to the copies vendored in this repo (`vendor/<skill>/scripts/`), so a fresh clone works
without any global skill installation:

- `vendor/agentic-browser/` — `agent.js` (CDP browser driver) + `ensure-cdp.sh` (launches the
  debug Chrome on port 9222 with a dedicated profile at `$HOME/.config/chrome-cdp`).
- `vendor/vision/` — `vision_tool.py` (batched image analysis).
- `vendor/web-search/` — `web_search.py` (search + fetch).

To use the globally installed copies instead (e.g. alongside other harnesses), install them
into `~/.agents/skills/`; they take precedence.

## Usage

```sh
./agent.sh "your prompt"          # interactive session
./agent.sh -n "prompt"            # non-interactive (run once, exit)
./agent.sh -i image.png "describe this"
./agent.sh -f notes.txt "summarize with this file"
./agent.sh -t "prompt"            # thinking / high reasoning effort
./agent.sh -m gemini-pro "prompt" # pick the model explicitly
./agent.sh -v "prompt"            # verbose: log durations/TPS/prompts to /tmp/smolagent_verbose.log
./agent.sh -l                     # list models from the server
echo "prompt from stdin" | ./agent.sh
```

`smolagent.py` can also be run directly (after `agent.sh`-style env setup, or by setting
`SMOLAGENT_API_BASE` yourself):

```sh
.venv/bin/python smolagent.py --api-base http://127.0.0.1:8080/v1 -m gemini-flash "prompt"
```

### Silent background runs

```sh
./silent_run.sh 10 -- -v -n "Summarize the project in /path/to/project"
```

Launches `agent.sh` detached, waits up to the given minutes (exiting early when the agent
finishes), then prints the process status, console tail, and a verbose-event summary. If the
agent is still running when the wait expires it is left running and the log paths are printed.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `STRATA_HOST` / `STRATA_PORT` | `127.0.0.1` / auto-detected (8080) | Strata server address. |
| `STRATA_MODEL` | auto-detected from launch state | Model name to use. |
| `STRATA_PRESET` / `STRATA_PROFILE` | auto-detected | Strata launch preset/profile. |
| `STRATA_START_SCRIPT` | `$HOME/strata_start.sh` | Script used to start Strata when not running. |
| `STRATA_BIN` | `strata` on PATH | Strata binary used when no start script exists. |
| `GRAPHIX_TARGET` | *(empty)* | `user@host` to SSH-tunnel to a remote Strata engine when none is installed locally. |
| `GRAPHIX_REMOTE_PORT` | `8080` | Remote Strata port for the tunnel. |
| `SMOLAGENT_VERBOSE` / `SMOLAGENT_VERBOSE_LOG` | off / `/tmp/smolagent_verbose.log` | Verbose event logging. |
| `SMOLAGENT_VERBOSE_PROMPTS` | on | Set `0` for event lines only (no full prompt dumps). |
| `SMOLAGENT_API_BASE` | `http://127.0.0.1:8000/v1` | API base when running `smolagent.py` directly. |
| `GEMINI_CDP_PORT` | `9222` | CDP port for `gemini_consult`. |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | `not-needed` | Optional auth for the inference/vision endpoints. |
| `FIRECRAWL_API_KEY` | *(empty)* | Enables the Firecrawl search/scrape backends in `web_search`. |

Machine-specific variables (e.g. `GRAPHIX_TARGET` when your Strata engine runs on
another host) live in `~/.config/smolagent/env.sh` — never in the repo. `agent.sh`
resolves it at startup (create → source); on a fresh machine the file is created
from a template, and if `GRAPHIX_TARGET` is unresolved you are prompted for the
remote host (and port), which are then persisted to that file:

```sh
# ~/.config/smolagent/env.sh
export GRAPHIX_TARGET=user@host
export GRAPHIX_REMOTE_PORT=8080
```

The Python environment resolves to `.venv` inside the repo (override with
`PYTHON_EXEC`). If it is missing or incomplete, `agent.sh` asks which creation
method to use (`uv`, `python3 -m venv` + pip, or `venv --without-pip` +
get-pip.py — no sudo needed) and builds it from `requirements.txt`.

## Notes

- The agent state lives in `~/.local/state/smolagent/` (gemini consultation pin, handoff
  roster backups). Prompt history: `~/.smolagent_history`.
- `gemini_consult` and the browser tools need a logged-in Chrome reachable over CDP on port
  9222; `ensure-cdp.sh` creates/repairs the debug profile from your default Chrome profile.