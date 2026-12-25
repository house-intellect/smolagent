---
name: web-search
description: Keyless multi-engine web search (Exa MCP, DDGS DuckDuckGo/Bing/Wikipedia/News, Keenable) and webpage-to-Markdown reader (direct HTML->Markdown + Jina Reader fallback). Usable by smolagent (agent.sh), oh-my-pi (omp), and CLI scripts.
---

# Skill: Web Search (`web-search`)

Provides keyless web search and webpage reading capabilities for agents (`smolagent` via `~/agent.sh`, `oh-my-pi` / `omp`, and standalone CLI/Python scripts).

## Engines & Reader Architecture

- **Search (`engine="auto"`)**: Automatically cascades across keyless providers so search stays reliable even if one backend rate-limits:
  1. **Exa MCP** (`https://mcp.exa.ai/mcp`) — structured highlights and publication dates.
  2. **DDGS** (`ddgs` library, same engine Open WebUI uses) — tries `bing`, `duckduckgo`, `wikipedia` (plus `news` topic, `region`, and `timelimit` filters `d`/`w`/`m`/`y`).
  3. **Keenable Public** (`https://api.keenable.ai/v1/search/public`) — keyless web search fallback.
  4. **Firecrawl** (*optional*, enabled when `FIRECRAWL_API_KEY` is set; avoids keyless IP/VPN 403 blocks) — `/v2/search` fallback or `-e firecrawl`.
- **Webpage Reader (`fetch_webpage`)**: Fetches a URL via direct HTTP + `html2text` Markdown conversion, falling back to `https://r.jina.ai/<url>`, and optionally Firecrawl `/v2/scrape` when `FIRECRAWL_API_KEY` is set (for heavy JS-rendered pages).

---

## Usage by Agent Ecosystems

### 1. Smolagent (`~/agent.sh`)

#### A. First-Class Tools (`web_search`, `web_fetch`)
`smolagent.py` registers both tools directly on `ToolCallingAgent`:

```python
# Search the web
web_search(
    query="latest CUDA 12.8 release notes",
    max_results=5,
    engine="auto",      # auto | exa | keenable | ddgs | duckduckgo | bing | wikipedia | firecrawl
    topic="general",    # general | news
    timelimit="",       # "", "d", "w", "m", "y"
)

# Read a specific URL as Markdown
web_fetch(
    url="https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html",
    max_chars=15000,
)
```

#### B. CLI Invocation via `~/agent.sh`
```bash
~/agent.sh "Search the web for Python 3.13 release highlights and summarize them"
```

---

### 2. Oh My Pi (`omp`) & Standalone CLI

Run directly with the `smolagent` venv Python (or system `python3` for Exa/Keenable/Jina):

```bash
# Quick search (auto multi-engine fallback)
~/local-ai-stack/tool-calling-test/.venv/bin/python ~/.agents/skills/web-search/scripts/web_search.py "Moto G Stylus 2025 specs"

# Explicit DuckDuckGo / Bing / Exa / Keenable / News search
~/local-ai-stack/tool-calling-test/.venv/bin/python ~/.agents/skills/web-search/scripts/web_search.py search -e duckduckgo -n 5 --time m "vllm release"
~/local-ai-stack/tool-calling-test/.venv/bin/python ~/.agents/skills/web-search/scripts/web_search.py search --topic news -n 5 "NVIDIA Blackwell"

# Fetch webpage as Markdown
~/local-ai-stack/tool-calling-test/.venv/bin/python ~/.agents/skills/web-search/scripts/web_search.py fetch "https://peps.python.org/pep-0719/"
```

#### CLI Options (`search`):
| Flag | Description |
|---|---|
| `-n, --max-results` | Number of results (1–20, default: `5`) |
| `-e, --engine` | `auto`, `exa`, `keenable`, `firecrawl` (requires `FIRECRAWL_API_KEY`), `ddgs`, `duckduckgo`, `bing`, `wikipedia`, `brave`, `startpage`, `yahoo`, `mojeek` |
| `--topic` | `general` (default) or `news` |
| `--region` | DDGS region code (e.g. `us-en`, `uk-en`, `ru-ru`) |
| `--time` | DDGS recency filter: `d` (day), `w` (week), `m` (month), `y` (year) |
| `--json` | Emit raw JSON search payload |

#### CLI Options (`fetch`):
| Flag | Description |
|---|---|
| `--max-chars` | Truncate extracted Markdown at N chars (default: `15000`) |
| `--reader` | `auto` (direct + Jina + optional Firecrawl), `direct`, `jina`, or `firecrawl` |

---

### 3. Python API

```python
from web_search import search_web, format_search_results, fetch_webpage

res = search_web("Python 3.13 release date", max_results=5, engine="auto")
print(format_search_results(res))

md = fetch_webpage("https://peps.python.org/pep-0719/", max_chars=12000)
print(md)
```
