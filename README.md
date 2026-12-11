# smolagent

A minimal tool-calling agent harness built on [smolagents](https://github.com/huggingface/smolagents),
designed to run against a local [Strata](https://github.com/strata) OpenAI-compatible server
(default `http://127.0.0.1:8080/v1`).

## Features

- Tool-calling agent loop with live token/TPS stats per step (prefill vs decode, cached-token hit rate, context window usage).
- Step duration breakdown: LLM thinking time vs tool execution time.
- Persistent prompt history (`~/.smolagent_history`): Up/Down to recall, Ctrl+R to search, Alt+Shift+C to copy the last agent output.
- Auto-detection of the local Strata server (port/model from launch state); starts it via `~/strata_start.sh` if not running.
- Image input support (`-i`), file attachment (`-f`), thinking mode (`-t`).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```sh
./agent.sh "your prompt"          # interactive session
./agent.sh -n "prompt"            # non-interactive
./agent.sh -i image.png "describe"
./agent.sh -l                     # list models from the local server
```

Environment overrides: `STRATA_HOST`, `STRATA_PORT`, `STRATA_MODEL`, `STRATA_START_SCRIPT`.

No API keys required: the local server needs no auth (`OPENAI_API_KEY=not-needed`).
