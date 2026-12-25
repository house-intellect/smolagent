#!/usr/bin/env python3
"""
Standalone Web Search & Webpage Fetch CLI and Library.
Supports keyless search across Exa MCP, Keenable, and DDGS (Bing, DuckDuckGo,
Wikipedia, News), plus webpage-to-Markdown fetching via direct HTML->Markdown
and Jina Reader fallback.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _http_client_kwargs(timeout: float) -> Dict[str, Any]:
    """Build httpx kwargs honoring SSL_CERT_FILE if set."""
    kwargs: Dict[str, Any] = {"timeout": timeout, "follow_redirects": True}
    ca_file = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_file and os.path.exists(ca_file):
        kwargs["verify"] = ca_file
    return kwargs


def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> tuple[int, str]:
    req_headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    try:
        import httpx

        with httpx.Client(**_http_client_kwargs(timeout)) as client:
            resp = client.post(url, json=payload, headers=req_headers)
            return resp.status_code, resp.text
    except ImportError:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="replace")


def _get_text(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> tuple[int, str, str]:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    try:
        import httpx

        with httpx.Client(**_http_client_kwargs(timeout)) as client:
            resp = client.get(url, headers=req_headers)
            ctype = resp.headers.get("content-type", "")
            return resp.status_code, ctype, resp.text
    except ImportError:
        req = urllib.request.Request(url, headers=req_headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = resp.headers.get("content-type", "")
                return resp.status, ctype, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, "", e.read().decode("utf-8", errors="replace")


def _parse_exa_text(raw_text: str) -> List[Dict[str, str]]:
    """Parse Exa MCP formatted text blocks into structured result dicts."""
    results: List[Dict[str, str]] = []
    blocks = re.split(r"(?:^|\n)(?=Title:\s)", raw_text.strip())
    for block in blocks:
        block = block.strip()
        if not block.startswith("Title:"):
            continue
        title_m = re.search(r"^Title:\s*(.+)$", block, re.MULTILINE)
        url_m = re.search(r"^URL:\s*(\S+)$", block, re.MULTILINE)
        pub_m = re.search(r"^Published:\s*(.+)$", block, re.MULTILINE)
        hi_m = re.search(r"(?:Highlights|Text):\s*\n?(.*)$", block, re.DOTALL)
        title = title_m.group(1).strip() if title_m else ""
        url = url_m.group(1).strip() if url_m else ""
        published = pub_m.group(1).strip() if pub_m else ""
        snippet = hi_m.group(1).strip() if hi_m else ""
        if published == "N/A":
            published = ""
        if url or title:
            results.append({
                "title": title,
                "url": url,
                "snippet": re.sub(r"\s+", " ", snippet)[:600],
                "published": published,
                "source": "exa",
            })
    return results


def _firecrawl_config() -> tuple[str, str]:
    api_key = (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
    base = (os.environ.get("FIRECRAWL_BASE_URL") or os.environ.get("FIRECRAWL_API_URL") or "https://api.firecrawl.dev").strip().rstrip("/")
    if not base.endswith("/v2"):
        base = f"{base}/v2"
    return api_key, base


def search_firecrawl(query: str, max_results: int = 5, timeout: float = 20.0) -> List[Dict[str, str]]:
    """Search via Firecrawl /v2/search (requires FIRECRAWL_API_KEY)."""
    api_key, base = _firecrawl_config()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY not set")
    status, body = _post_json(
        f"{base}/search",
        {"query": query, "limit": max_results, "ignoreInvalidURLs": True},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(f"Firecrawl HTTP {status}: {body[:200]}")
    data = json.loads(body).get("data") or {}
    raw = data if isinstance(data, list) else (data.get("web") or [])
    results: List[Dict[str, str]] = []
    for item in raw[:max_results]:
        meta = item.get("metadata") or {}
        url = (item.get("url") or item.get("link") or meta.get("sourceURL") or "").strip()
        if not url:
            continue
        snippet = item.get("description") or item.get("snippet") or item.get("markdown") or meta.get("description") or ""
        results.append({
            "title": (item.get("title") or meta.get("title") or "").strip(),
            "url": url,
            "snippet": re.sub(r"\s+", " ", snippet).strip()[:600],
            "published": (item.get("publishedDate") or meta.get("publishedTime") or "").strip(),
            "source": "firecrawl",
        })
    return results


def scrape_firecrawl(url: str, timeout: float = 30.0) -> str:
    """Scrape a JS-heavy page via Firecrawl /v2/scrape (requires FIRECRAWL_API_KEY)."""
    api_key, base = _firecrawl_config()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY not set")
    status, body = _post_json(
        f"{base}/scrape",
        {"url": url, "formats": ["markdown"], "removeBase64Images": True},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(f"Firecrawl scrape HTTP {status}: {body[:200]}")
    md = (json.loads(body).get("data") or {}).get("markdown") or ""
    if not md.strip():
        raise RuntimeError("Firecrawl scrape returned empty markdown")
    return md.strip()


def search_exa(query: str, max_results: int = 5, timeout: float = 15.0) -> List[Dict[str, str]]:
    """Search via keyless Exa MCP endpoint (https://mcp.exa.ai/mcp)."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": {"query": query, "numResults": max_results},
        },
    }
    status, body = _post_json(
        "https://mcp.exa.ai/mcp",
        payload,
        headers={"Accept": "application/json, text/event-stream"},
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(f"Exa HTTP {status}")

    data_json = None
    for line in body.splitlines():
        if line.startswith("data: "):
            try:
                data_json = json.loads(line[6:].strip())
                break
            except Exception:
                pass
    if data_json is None:
        data_json = json.loads(body)

    content = data_json.get("result", {}).get("content", [])
    text_parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
    parsed = _parse_exa_text("\n".join(text_parts))
    return parsed[:max_results]


def search_keenable(query: str, max_results: int = 5, timeout: float = 15.0) -> List[Dict[str, str]]:
    """Search via keyless Keenable public endpoint (https://api.keenable.ai/v1/search/public)."""
    status, body = _post_json(
        "https://api.keenable.ai/v1/search/public",
        {"query": query, "max_results": max_results},
        headers={"X-Keenable-Title": "smolagent-web-search"},
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(f"Keenable HTTP {status}")
    data = json.loads(body)
    results: List[Dict[str, str]] = []
    for item in data.get("results", [])[:max_results]:
        snippet = item.get("snippet") or item.get("description") or ""
        results.append({
            "title": (item.get("title") or "").strip(),
            "url": (item.get("url") or "").strip(),
            "snippet": re.sub(r"\s+", " ", snippet).strip()[:600],
            "published": (item.get("published_at") or "").strip(),
            "source": "keenable",
        })
    return results


def _firecrawl_config() -> tuple[str, str]:
    api_key = (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
    base = (os.environ.get("FIRECRAWL_BASE_URL") or os.environ.get("FIRECRAWL_API_URL") or "https://api.firecrawl.dev").strip().rstrip("/")
    if not base.endswith("/v2"):
        base = f"{base}/v2"
    return api_key, base


def search_firecrawl(query: str, max_results: int = 5, timeout: float = 20.0) -> List[Dict[str, str]]:
    """Search via Firecrawl /v2/search (requires FIRECRAWL_API_KEY)."""
    api_key, base = _firecrawl_config()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY not set")
    status, body = _post_json(
        f"{base}/search",
        {"query": query, "limit": max_results, "ignoreInvalidURLs": True},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(f"Firecrawl HTTP {status}: {body[:200]}")
    data = json.loads(body).get("data") or {}
    raw = data if isinstance(data, list) else (data.get("web") or [])
    results: List[Dict[str, str]] = []
    for item in raw[:max_results]:
        meta = item.get("metadata") or {}
        url = (item.get("url") or item.get("link") or meta.get("sourceURL") or "").strip()
        if not url:
            continue
        snippet = item.get("description") or item.get("snippet") or item.get("markdown") or meta.get("description") or ""
        results.append({
            "title": (item.get("title") or meta.get("title") or "").strip(),
            "url": url,
            "snippet": re.sub(r"\s+", " ", snippet).strip()[:600],
            "published": (item.get("publishedDate") or meta.get("publishedTime") or "").strip(),
            "source": "firecrawl",
        })
    return results


def scrape_firecrawl(url: str, timeout: float = 30.0) -> str:
    """Scrape a JS-heavy page via Firecrawl /v2/scrape (requires FIRECRAWL_API_KEY)."""
    api_key, base = _firecrawl_config()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY not set")
    status, body = _post_json(
        f"{base}/scrape",
        {"url": url, "formats": ["markdown"], "removeBase64Images": True},
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(f"Firecrawl scrape HTTP {status}: {body[:200]}")
    md = (json.loads(body).get("data") or {}).get("markdown") or ""
    if not md.strip():
        raise RuntimeError("Firecrawl scrape returned empty markdown")
    return md.strip()


def search_ddgs(
    query: str,
    max_results: int = 5,
    backend: str = "auto",
    topic: str = "general",
    region: str = "us-en",
    timelimit: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Search via ddgs package (supports duckduckgo, bing, wikipedia, brave, startpage, yahoo, news)."""
    from ddgs import DDGS

    env_proxies = urllib.request.getproxies()
    proxy = env_proxies.get("https") or env_proxies.get("http")
    backends_to_try = (
        ["bing", "yahoo", "duckduckgo", "auto", "wikipedia"]
        if backend == "auto" and topic == "general"
        else (["bing", "duckduckgo", "auto"] if backend == "auto" and topic == "news" else [backend])
    )

    last_err: Optional[Exception] = None
    for b in backends_to_try:
        try:
            with DDGS(proxy=proxy) as ddgs:
                kwargs: Dict[str, Any] = {
                    "region": region,
                    "safesearch": "moderate",
                    "max_results": max_results,
                    "backend": b,
                }
                if timelimit:
                    kwargs["timelimit"] = timelimit
                if topic == "news":
                    raw = ddgs.news(query, **kwargs)
                else:
                    raw = ddgs.text(query, **kwargs)
            if raw:
                out: List[Dict[str, str]] = []
                for r in raw[:max_results]:
                    out.append({
                        "title": (r.get("title") or "").strip(),
                        "url": (r.get("href") or r.get("url") or "").strip(),
                        "snippet": re.sub(r"\s+", " ", r.get("body") or r.get("snippet") or "").strip()[:600],
                        "published": (r.get("date") or "").strip(),
                        "source": f"ddgs:{b}",
                    })
                return out
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"DDGS returned no results ({last_err})")


def search_web(
    query: str,
    max_results: int = 5,
    engine: str = "auto",
    topic: str = "general",
    region: str = "us-en",
    timelimit: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run a web search using the requested engine or automatic multi-provider fallback.
    Returns dict: {"query": ..., "engine": ..., "results": [...], "errors": [...]}.
    """
    query = (query or "").strip()
    if not query:
        return {"query": query, "engine": engine, "results": [], "errors": ["Empty query"]}

    n = max(1, min(int(max_results or 5), 20))
    eng = (engine or "auto").strip().lower()
    tl = timelimit.strip() if isinstance(timelimit, str) and timelimit.strip() else None

    if eng == "exa":
        chain = [("exa", lambda: search_exa(query, n))]
    elif eng == "keenable":
        chain = [("keenable", lambda: search_keenable(query, n))]
    elif eng == "firecrawl":
        chain = [("firecrawl", lambda: search_firecrawl(query, n))]
    elif eng in ("ddgs", "duckduckgo", "bing", "wikipedia", "brave", "startpage", "yahoo", "mojeek"):
        b = "auto" if eng == "ddgs" else eng
        chain = [(f"ddgs:{b}", lambda b=b: search_ddgs(query, n, backend=b, topic=topic, region=region, timelimit=tl))]
    else:
        # Auto mode: respect timelimit/region/news with ddgs first, otherwise Exa -> DDGS -> Keenable (+ Firecrawl if key set)
        if topic == "news" or tl or region != "us-en":
            chain = [
                ("ddgs:auto", lambda: search_ddgs(query, n, backend="auto", topic=topic, region=region, timelimit=tl)),
                ("exa", lambda: search_exa(query, n)),
                ("keenable", lambda: search_keenable(query, n)),
            ]
        else:
            chain = [
                ("exa", lambda: search_exa(query, n)),
                ("ddgs:auto", lambda: search_ddgs(query, n, backend="auto", topic=topic, region=region, timelimit=tl)),
                ("keenable", lambda: search_keenable(query, n)),
            ]
        if _firecrawl_config()[0]:
            chain.append(("firecrawl", lambda: search_firecrawl(query, n)))

    errors: List[str] = []
    for name, fn in chain:
        try:
            results = fn()
            if results:
                return {"query": query, "engine": name, "results": results, "errors": errors}
            errors.append(f"{name}: empty results")
        except Exception as e:
            errors.append(f"{name}: {e}")

    return {"query": query, "engine": eng, "results": [], "errors": errors}


def _html_to_markdown(raw_html: str) -> str:
    try:
        import html2text

        h = html2text.HTML2Text()
        h.ignore_links = False
        h.ignore_images = True
        h.body_width = 0
        text = h.handle(raw_html)
    except ImportError:
        cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        text = html_lib.unescape(cleaned)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_webpage(url: str, max_chars: int = 15000, reader: str = "auto") -> str:
    """
    Fetch a webpage and return clean Markdown/text truncated to max_chars.
    reader='auto' tries direct HTTP + html2text, falling back to r.jina.ai.
    """
    url = (url or "").strip()
    if not url:
        return "Error: Empty URL."
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    limit = max(500, int(max_chars or 15000))
    mode = (reader or "auto").strip().lower()

    def _truncate(text: str, source_tag: str) -> str:
        text = text.strip()
        if len(text) > limit:
            text = text[:limit] + f"\n\n... [Truncated to {limit} chars; source: {source_tag}]"
        return text

    if mode in ("auto", "direct"):
        try:
            status, ctype, body = _get_text(url, timeout=15.0)
            if status == 200 and body:
                is_html = "html" in ctype.lower() or "<html" in body[:500].lower()
                text = _html_to_markdown(body) if is_html else body.strip()
                # Guard against empty JS shells or bot-block pages in auto mode
                if mode == "direct" or (len(text) >= 200 and "enable javascript" not in text.lower()[:500]):
                    return _truncate(text, "direct")
        except Exception as e:
            if mode == "direct":
                return f"Error fetching {url}: {e}"

    if mode in ("auto", "jina"):
        try:
            jina_url = f"https://r.jina.ai/{url}"
            status, _, body = _get_text(jina_url, headers={"Accept": "text/plain"}, timeout=20.0)
            if status == 200 and body.strip():
                return _truncate(body, "jina")
            if mode == "jina":
                return f"Error fetching {url} via Jina Reader (HTTP {status})."
        except Exception as e:
            if mode == "jina":
                return f"Error fetching {url}: {e}"

    if mode == "firecrawl" or (mode == "auto" and _firecrawl_config()[0]):
        try:
            return _truncate(scrape_firecrawl(url), "firecrawl")
        except Exception as e:
            return f"Error fetching {url} via Firecrawl: {e}"

    return f"Error: Could not fetch {url}."


def format_search_results(payload: Dict[str, Any]) -> str:
    results = payload.get("results", [])
    if not results:
        errs = "; ".join(payload.get("errors", []))
        return f"No web search results found for '{payload.get('query', '')}'. Errors: {errs}"

    lines = [f"## Web Search Results ({payload.get('engine', 'auto')}) for: {payload.get('query', '')}", ""]
    for idx, r in enumerate(results, 1):
        title = r.get("title") or r.get("url") or "Untitled"
        url = r.get("url") or ""
        pub = f" ({r['published']})" if r.get("published") else ""
        lines.append(f"{idx}. [{title}]({url}){pub}")
        if r.get("snippet"):
            lines.append(f"   {r['snippet']}")
        lines.append("")
    return "\n".join(lines).strip()


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] not in ("search", "fetch", "-h", "--help"):
        argv = ["search"] + argv

    parser = argparse.ArgumentParser(description="Keyless multi-engine web search and webpage reader CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Search the web")
    p_search.add_argument("query", nargs="+", help="Search query")
    p_search.add_argument("-n", "--max-results", type=int, default=5, help="Max results (default: 5)")
    p_search.add_argument(
        "-e", "--engine",
        default="auto",
        choices=["auto", "exa", "keenable", "firecrawl", "ddgs", "duckduckgo", "bing", "wikipedia", "brave", "startpage", "yahoo", "mojeek"],
        help="Search engine/backend (default: auto)",
    )
    p_search.add_argument("--topic", default="general", choices=["general", "news"], help="Search topic")
    p_search.add_argument("--region", default="us-en", help="DDGS region code (e.g. us-en, uk-en, ru-ru)")
    p_search.add_argument("--time", dest="timelimit", default=None, choices=["d", "w", "m", "y"], help="DDGS recency filter")
    p_search.add_argument("--json", action="store_true", help="Output raw JSON")

    p_fetch = sub.add_parser("fetch", help="Fetch and extract webpage content as Markdown")
    p_fetch.add_argument("url", help="Target URL")
    p_fetch.add_argument("--max-chars", type=int, default=15000, help="Max output characters (default: 15000)")
    p_fetch.add_argument("--reader", default="auto", choices=["auto", "direct", "jina", "firecrawl"], help="Reader backend")

    args = parser.parse_args(argv)

    if args.cmd == "search":
        q = " ".join(args.query).strip()
        res = search_web(
            query=q,
            max_results=args.max_results,
            engine=args.engine,
            topic=args.topic,
            region=args.region,
            timelimit=args.timelimit,
        )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(format_search_results(res))
        sys.exit(0 if res.get("results") else 1)

    if args.cmd == "fetch":
        text = fetch_webpage(args.url, max_chars=args.max_chars, reader=args.reader)
        print(text)
        sys.exit(0 if not text.startswith("Error") else 1)


if __name__ == "__main__":
    main()
