import sys
import os
import time

try:
    from smolagents.agents import AgentGenerationError as _AgentGenerationError
except Exception:
    _AgentGenerationError = None
import glob
import json
import argparse
import subprocess
import base64
import uuid
import re
import signal

_sigint_count = 0
def _sigint_handler(sig, frame):
    global _sigint_count
    _sigint_count += 1
    if _sigint_count >= 2:
        sys.stderr.write("\n\033[1;31m[Force exit via Ctrl+C]\033[0m\n")
        sys.stderr.flush()
        os._exit(130)
    sys.stderr.write("\n\033[33m[Interrupting... Press Ctrl+C again to force exit]\033[0m\n")
    sys.stderr.flush()
    raise KeyboardInterrupt()

signal.signal(signal.SIGINT, _sigint_handler)
signal.signal(signal.SIGTERM, lambda s, f: os._exit(143))

from smolagents import ToolCallingAgent, OpenAIServerModel, tool, ChatMessage
from smolagents.models import (
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    TokenUsage,
    parse_json_if_needed,
)
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown


# --- Prefix stability audit (Strata longest-prefix KV-cache reuse) ----------
# Do NOT implement KV storage/summarization/cache_control here: Strata reuses
# the longest byte-identical prompt prefix automatically. Everything below only
# OBSERVES and CAPS -- it never rewrites earlier memory steps.
PREFIX_DIFF_LOG = os.environ.get("SMOLAGENT_PREFIX_DIFF", "1").lower() not in ("0", "false", "no")

# Tool-output cap applied INSIDE each tool before the observation enters memory
# (head + tail + byte count). Editing an observation after the next step has
# run would break the prefix for step N+2, so we cap before it is stored.
TOOL_OUTPUT_MAX_BYTES = int(os.environ.get("SMOLAGENT_TOOL_OUTPUT_MAX_BYTES") or 12000)

# Verbose diagnostics (SMOLAGENT_VERBOSE=1): structured event log (durations,
# TPS, cached tokens) plus, per step, the exact canonical prompt+tools sent to
# Strata. Lets us audit KV-cache reuse and where wall-time goes after the fact.
VERBOSE_LOG = os.environ.get("SMOLAGENT_VERBOSE", "0").lower() not in ("0", "false", "no")
VERBOSE_LOG_PATH = os.environ.get("SMOLAGENT_VERBOSE_LOG") or "/tmp/smolagent_verbose.log"
VERBOSE_DUMP_PROMPTS = os.environ.get("SMOLAGENT_VERBOSE_PROMPTS", "1").lower() not in ("0", "false", "no")


def truncate_tool_output(text: str, max_bytes: int | None = None) -> str:
    """Cap a tool observation: keep head + tail with a byte-count marker.
    Applied inside tools BEFORE the string returns, so memory never holds
    oversized observations that later force a huge uncached prefill."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    cap = max_bytes or TOOL_OUTPUT_MAX_BYTES
    if len(text.encode("utf-8", "replace")) <= cap:
        return text
    b = text.encode("utf-8")
    head = b[: cap // 2]
    tail = b[-(cap // 2):]
    # avoid splitting a multi-byte char at the cut
    try:
        head = head.decode("utf-8", "ignore")
    except Exception:
        head = head.decode("utf-8", "replace")
    try:
        tail = tail.decode("utf-8", "ignore")
    except Exception:
        tail = tail.decode("utf-8", "replace")
    marker = f"\n\n[... truncated by tool: {len(b):,} bytes total, showing head {len(head):,} + tail {len(tail):,} bytes ...]\n\n"
    return head + marker + tail


def _canon(obj) -> str:
    """Canonical, order-stable JSON of one request component."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _first_mismatch_idx(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _msg_to_canon(m) -> str:
    if isinstance(m, dict):
        return _canon(m)
    if isinstance(m, str):
        return _canon(m)
    try:
        if hasattr(m, "message_dict"):
            return _canon(m.message_dict())
        return _canon({
            "role": getattr(m, "role", "?"),
            "content": str(getattr(m, "content", "")),
            "tool_calls": getattr(m, "tool_calls", None),
        })
    except Exception:
        return _canon(str(m))


def _log_prefix_diff(self, tools_to_call_from, tool_choice, messages) -> None:
    """Log step N vs N+1 canonical request prefix; print the first mismatch
    path + character index. Read-only observation: never mutates anything."""
    msgs_canon = [_msg_to_canon(m) for m in messages]
    snap = {
        "tools": _canon(tools_to_call_from) if tools_to_call_from is not None else None,
        "tool_choice": _canon(tool_choice) if tool_choice is not None else None,
        "messages": msgs_canon,
    }
    prev = getattr(self, "_prefix_snapshot", None)
    self._prefix_snapshot = snap
    note = ""
    if prev is None:
        note = (f"baseline frozen: {len(snap['messages'])} msgs, "
                f"{len(tools_to_call_from or [])} tools")
    else:
        for key in ("tools", "tool_choice"):
            if snap[key] != prev[key]:
                idx = _first_mismatch_idx(prev[key] or "", snap[key] or "")
                note = (f"MISMATCH at {key} char {idx}: "
                        f"prev ...{(prev[key] or '')[max(0, idx - 40):idx + 40]!r} -> "
                        f"now {(snap[key] or '')[max(0, idx - 40):idx + 40]!r}...")
                break
        else:
            n_old, n_new = len(prev["messages"]), len(snap["messages"])
            if n_new < n_old:
                note = (f"MISMATCH: messages SHRANK {n_old} -> {n_new} "
                        "(memory was rewritten/pruned -- forces re-prefill)")
            else:
                bad = None
                for i in range(min(n_old, n_new)):
                    if snap["messages"][i] != prev["messages"][i]:
                        bad = i
                        break
                if bad is not None:
                    idx = _first_mismatch_idx(prev["messages"][bad], snap["messages"][bad])
                    role = "?"
                    try:
                        role = getattr(messages[bad], "role", "?")
                    except Exception:
                        pass
                    note = (f"MISMATCH at messages[{bad}] (role={role}) char {idx}: "
                            f"prev ...{prev['messages'][bad][max(0, idx - 40):idx + 40]!r} -> "
                            f"now {snap['messages'][bad][max(0, idx - 40):idx + 40]!r}...")
                else:
                    note = (f"prefix intact for {n_old} msgs; "
                            f"{n_new - n_old} new appended (append-only OK)")
    if PREFIX_DIFF_LOG:
        sys.stdout.write(f"\033[2m[prefix-diff] {note}\033[0m\n")
        sys.stdout.flush()


# --- Verbose diagnostics helpers (event log + exact per-step prompts) -------
_VERBOSE_REQ_SEQ = [0]


def _verbose_ts() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _verbose_write(text: str) -> None:
    """Append to the verbose log file; best-effort, never raises."""
    if not VERBOSE_LOG:
        return
    try:
        with open(VERBOSE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass


def _verbose_event(event: str, **fields) -> None:
    """One grep-friendly key=value line per event."""
    if not VERBOSE_LOG:
        return
    parts = [_verbose_ts(), event]
    for k, v in fields.items():
        if v is not None:
            parts.append(f"{k}={v}")
    _verbose_write(" ".join(parts) + "\n")


def _verbose_log_request(completion_kwargs, model_id) -> dict:
    """Dump the exact request going to Strata this step (canonical JSON per
    message, then tools) and return metadata for perf correlation."""
    _VERBOSE_REQ_SEQ[0] += 1
    seq = _VERBOSE_REQ_SEQ[0]
    msgs = completion_kwargs.get("messages") or []
    tools = completion_kwargs.get("tools")
    tool_choice = completion_kwargs.get("tool_choice")
    try:
        msg_canon = [_msg_to_canon(m) for m in msgs]
        prompt_bytes = sum(len(s.encode("utf-8")) for s in msg_canon)
    except Exception:
        msg_canon = None
        prompt_bytes = -1
    meta = {"seq": seq, "model": model_id, "msgs": len(msgs),
            "tools": len(tools) if tools else 0, "prompt_bytes": prompt_bytes}
    _verbose_event("req_start", seq=seq, model=model_id, msgs=meta["msgs"],
                   tools=meta["tools"], prompt_bytes=prompt_bytes,
                   tool_choice=tool_choice)
    if VERBOSE_DUMP_PROMPTS and msg_canon is not None:
        _verbose_write(f"----- REQ {seq} PROMPT ({len(msg_canon)} msgs, {prompt_bytes} B) -----\n")
        for m in msg_canon:
            _verbose_write(m + "\n")
        if tools:
            _verbose_write(f"----- REQ {seq} TOOLS -----\n")
            try:
                _verbose_write(_canon(tools) + "\n")
            except Exception:
                pass
    return meta


class ThinkingOpenAIServerModel(OpenAIServerModel):
    """
    Subclass of OpenAIServerModel that streams reasoning_content (thinking process)
    and response tokens live to the terminal with rich visual indicators, preserving
    full interactivity and transparent token exchange while enforcing rate limits.
    """
    _last_request_time = 0.0

    def _perf_state(self) -> dict:
        state = getattr(self, "_llm_perf_totals", None)
        if state is None:
            state = {"prompt_n": 0, "prompt_s": 0.0, "gen_n": 0, "gen_s": 0.0, "reqs": 0}
            self._llm_perf_totals = state
        return state

    def _record_and_print_perf(
        self,
        base_str: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        client_total_s: float,
        ttft_s: float | None,
    ) -> None:
        import urllib.request

        root_url = base_str.rstrip("/")
        if root_url.endswith("/v1"):
            root_url = root_url[:-3]
        timings = None
        if root_url.startswith(("http://", "https://")):
            try:
                req = urllib.request.Request(f"{root_url}/v1/status", headers={"User-Agent": "smolagent-client"})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=1.5) as resp:
                    timings = json.loads(resp.read().decode("utf-8")).get("last_timings")
            except Exception:
                pass

        if isinstance(timings, dict) and timings.get("prompt_ms") is not None:
            p_n = int(timings.get("prompt_n") or 0)
            cache_n = int(timings.get("cache_n") or 0)
            p_s = float(timings.get("prompt_ms") or 0.0) / 1000.0
            g_n = int(timings.get("predicted_n") or completion_tokens or 0)
            g_s = float(timings.get("predicted_ms") or 0.0) / 1000.0
            p_rate = timings.get("prompt_per_second") or (p_n / p_s if p_n > 0 and p_s > 0 else None)
            g_rate = timings.get("predicted_per_second") or (g_n / g_s if g_n > 0 and g_s > 0 else None)
        else:
            cache_n = int(cached_tokens or 0)
            p_n = max(0, int(prompt_tokens or 0) - cache_n)
            g_n = int(completion_tokens or 0)
            p_s = float(ttft_s) if (ttft_s is not None and ttft_s > 0) else 0.0
            g_s = max(0.0, client_total_s - p_s) if p_s > 0 else 0.0
            p_rate = (p_n / p_s) if (p_n > 0 and p_s > 0) else None
            g_rate = (g_n / g_s) if (g_n > 0 and g_s > 0) else None

        tot = self._perf_state()
        tot["reqs"] += 1
        # Per-step TPS for the consolidated post-step summary (set before the
        # summary callback runs; the monitor callback fires after step end).
        try:
            self._llm_last_step_perf = {"p_rate": p_rate, "g_rate": g_rate,
                                        "cache_n": cache_n, "llm_s": client_total_s}
        except Exception:
            pass
        if p_n > 0 and p_s > 0:
            tot["prompt_n"] += p_n
            tot["prompt_s"] += p_s
        if g_n > 0 and g_s > 0:
            tot["gen_n"] += g_n
            tot["gen_s"] += g_s

        parts = []
        if p_rate is not None:
            cache_note = f"+{cache_n}cached" if cache_n else ""
            parts.append(f"prefill: {p_rate:.1f} tok/s ({p_n}{cache_note}t/{p_s:.1f}s)")
        elif cache_n:
            parts.append(f"prefill: 100% cache ({cache_n}t)")
        if g_rate is not None:
            parts.append(f"decode: {g_rate:.1f} tok/s ({g_n}t/{g_s:.1f}s)")
        avg_p = f"{(tot['prompt_n'] / tot['prompt_s']):.1f}" if tot["prompt_s"] > 0 else "-"
        avg_d = f"{(tot['gen_n'] / tot['gen_s']):.1f}" if tot["gen_s"] > 0 else "-"
        if avg_p != "-" or avg_d != "-":
            parts.append(f"avg: {avg_p} / {avg_d} tok/s")
        if parts:
            sys.stdout.write(f"\033[2m⚡ {' | '.join(parts)}\033[0m\n")
            sys.stdout.flush()

        # Verbose event: correlate this response with the request dumped above.
        if VERBOSE_LOG:
            cur = getattr(self, "_cur_req", None)
            seq = cur.get("seq") if isinstance(cur, dict) else None
            tm = timings if isinstance(timings, dict) else {}
            _verbose_event(
                "llm_perf", seq=seq,
                prompt_n=p_n, cached=cache_n, gen_n=g_n,
                prefill_tps=(round(p_rate, 1) if p_rate else None),
                decode_tps=(round(g_rate, 1) if g_rate else None),
                prefill_s=round(p_s, 3), decode_s=round(g_s, 3),
                ttft_s=(round(ttft_s, 3) if ttft_s else None),
                total_s=round(client_total_s, 3),
                server_prompt_ms=tm.get("prompt_ms"),
                server_decode_ms=tm.get("predicted_ms"),
            )
            self._cur_req = None

    def print_perf_summary(self) -> None:
        tot = getattr(self, "_llm_perf_totals", None)
        if not tot or tot.get("reqs", 0) <= 1:
            return
        ap = f"{tot['prompt_n'] / tot['prompt_s']:.1f} tok/s" if tot["prompt_s"] > 0 else "—"
        ad = f"{tot['gen_n'] / tot['gen_s']:.2f} tok/s" if tot["gen_s"] > 0 else "—"
        sys.stdout.write(
            f"\033[2m📊 Session LLM avg ({tot['reqs']} reqs): prefill {ap} ({tot['prompt_n']:,}t/{tot['prompt_s']:.1f}s) | "
            f"decode {ad} ({tot['gen_n']:,}t/{tot['gen_s']:.1f}s)\033[0m\n"
        )
        sys.stdout.flush()

    def generate(
        self,
        messages,
        stop_sequences=None,
        response_format=None,
        tools_to_call_from=None,
        **kwargs,
    ) -> ChatMessage:
        import time
        base_str = str(getattr(getattr(self, "client", None), "base_url", ""))
        if ":8000" in base_str or os.environ.get("SMOLAGENT_RATE_LIMIT") == "1":
            now = time.time()
            elapsed = now - ThinkingOpenAIServerModel._last_request_time
            if elapsed < 2.0:
                time.sleep(2.0 - elapsed)
            ThinkingOpenAIServerModel._last_request_time = time.time()

        try:
            completion_kwargs = self._prepare_completion_kwargs(
                messages=messages,
                stop_sequences=stop_sequences,
                response_format=response_format,
                tools_to_call_from=tools_to_call_from,
                model=self.model_id,
                custom_role_conversions=self.custom_role_conversions,
                convert_images_to_image_urls=True,
                **kwargs,
            )
            self._apply_rate_limit()
            completion_kwargs["stream"] = True
            completion_kwargs.setdefault("stream_options", {"include_usage": True})
            # Prefix-stability audit: log canonical JSON of tools/tool_choice/
            # messages for step N vs N+1 and print the first mismatch index.
            try:
                _log_prefix_diff(
                    self,
                    completion_kwargs.get("tools"),
                    completion_kwargs.get("tool_choice"),
                    completion_kwargs.get("messages") or messages,
                )
            except Exception:
                pass

            # Verbose: dump the exact prompt going to Strata this step.
            if VERBOSE_LOG:
                try:
                    self._cur_req = _verbose_log_request(completion_kwargs, self.model_id)
                    m = self._cur_req
                    sys.stdout.write(
                        f"\033[2m[verbose] REQ {m['seq']}: {m['msgs']} msgs, {m['tools']} tools, "
                        f"{m['prompt_bytes']:,} B -> {VERBOSE_LOG_PATH}\033[0m\n")
                    sys.stdout.flush()
                except Exception:
                    pass

            # Visual indicator that request is in flight
            sys.stdout.write(f"\033[2m⚡ Exchanging tokens with {self.model_id}...\033[0m\r")
            sys.stdout.flush()

            t_req0 = time.perf_counter()
            ttft_s = None
            stream = self.retryer(self.client.chat.completions.create, **completion_kwargs)

            # Live TPS stats shown right here in the "Exchanging tokens" section
            # instead of a separate post-hoc line: prefill (TTFT) and decode
            # tokens/sec update in place as tokens stream in.
            _live_tok_count = 0
            _last_live_t = t_req0
            _live_started = False

            def _live_tps_line(extra_note: str = "") -> None:
                nonlocal _last_live_t
                now = time.perf_counter()
                dec_s = now - (ttft_s + t_req0 if ttft_s is not None else t_req0)
                if ttft_s is not None:
                    dec_rate = _live_tok_count / dec_s if dec_s > 0.05 else 0.0
                    seg = (f"prefill ✓ TTFT {ttft_s:.2f}s | "
                           f"decode {_live_tok_count} tok @ {dec_rate:.1f} tok/s")
                else:
                    seg = f"waiting for first token... ({now - t_req0:.1f}s)"
                if extra_note:
                    seg += f" | {extra_note}"
                pad = " " * max(0, 84 - len(seg))
                sys.stdout.write(f"\r\033[K\033[2m⚡ Exchanging tokens with {self.model_id}... | {seg}{pad}\033[0m")
                sys.stdout.flush()
                _last_live_t = now

            accumulated_thoughts = ""
            accumulated_content = ""
            accumulated_tool_calls = {}
            in_thought = False
            in_content = False
            first_chunk_received = False
            role = "assistant"
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_cached_tokens = 0

            for chunk in stream:
                if hasattr(chunk, "usage") and chunk.usage:
                    total_prompt_tokens = getattr(chunk.usage, "prompt_tokens", total_prompt_tokens) or total_prompt_tokens
                    total_completion_tokens = getattr(chunk.usage, "completion_tokens", total_completion_tokens) or total_completion_tokens
                    ptd = getattr(chunk.usage, "prompt_tokens_details", None)
                    if ptd is not None:
                        total_cached_tokens = getattr(ptd, "cached_tokens", 0) or (ptd.get("cached_tokens", 0) if isinstance(ptd, dict) else 0)
                if not chunk.choices:
                    continue
                if not first_chunk_received:
                    ttft_s = time.perf_counter() - t_req0
                    if sys.stdout.isatty():
                        sys.stdout.write("\r\033[K")
                        _live_started = True
                        _live_tps_line()
                        sys.stdout.flush()
                    else:
                        sys.stdout.write("\n")
                        _live_started = True
                        _live_tps_line()
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    first_chunk_received = True

                delta = chunk.choices[0].delta
                if delta.role:
                    role = delta.role

                thought_delta = getattr(delta, "reasoning_content", None)
                if not thought_delta and hasattr(delta, "model_extra") and delta.model_extra:
                    thought_delta = delta.model_extra.get("reasoning_content")

                if thought_delta:
                    if not in_thought:
                        sys.stdout.write("\n\033[1;36m🧠 Thinking Process:\033[0m\n\033[0;36m")
                        sys.stdout.flush()
                        in_thought = True
                    accumulated_thoughts += thought_delta
                    sys.stdout.write(thought_delta)
                    sys.stdout.flush()

                if delta.content:
                    if in_thought:
                        sys.stdout.write("\033[0m\n\n")
                        sys.stdout.flush()
                        in_thought = False
                        if _live_started:
                            _live_tps_line()
                    if not in_content:
                        sys.stdout.write("\r\033[K" if _live_started else "")
                        sys.stdout.write("\033[1;33m⚡ Assistant:\033[0m ")
                        sys.stdout.flush()
                        in_content = True
                    accumulated_content += delta.content
                    sys.stdout.write(delta.content)
                    sys.stdout.flush()
                    _live_tok_count += 1

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in accumulated_tool_calls:
                            accumulated_tool_calls[idx] = {
                                "id": tc.id or f"call_{idx}_{uuid.uuid4().hex[:6]}",
                                "type": "function",
                                "function": {
                                    "name": tc.function.name or "" if tc.function else "",
                                    "arguments": tc.function.arguments or "" if tc.function else "",
                                },
                            }
                        else:
                            if tc.function:
                                if tc.function.name:
                                    accumulated_tool_calls[idx]["function"]["name"] += tc.function.name
                                if tc.function.arguments:
                                    accumulated_tool_calls[idx]["function"]["arguments"] += tc.function.arguments

                if hasattr(chunk, "usage") and chunk.usage:
                    total_prompt_tokens = getattr(chunk.usage, "prompt_tokens", total_prompt_tokens)
                    total_completion_tokens = getattr(chunk.usage, "completion_tokens", total_completion_tokens)

            if not first_chunk_received:
                if sys.stdout.isatty():
                    sys.stdout.write("\r\033[K")
                else:
                    sys.stdout.write("\n")
                sys.stdout.flush()
            if in_thought:
                sys.stdout.write("\033[0m\n")
                sys.stdout.flush()
            if in_content:
                sys.stdout.write("\n")
                sys.stdout.flush()

            tool_calls = None
            if accumulated_tool_calls:
                tool_calls = [
                    ChatMessageToolCall(
                        id=data["id"],
                        type=data["type"],
                        function=ChatMessageToolCallFunction(
                            name=data["function"]["name"],
                            arguments=data["function"]["arguments"],
                        ),
                    )
                    for data in accumulated_tool_calls.values()
                ]

            ThinkingOpenAIServerModel._last_request_time = time.time()
            self._record_and_print_perf(
                base_str=base_str,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cached_tokens=total_cached_tokens,
                client_total_s=time.perf_counter() - t_req0,
                ttft_s=ttft_s,
            )
            chat_message = ChatMessage(
                role=role,
                content=accumulated_content,
                tool_calls=tool_calls,
                token_usage=TokenUsage(
                    input_tokens=total_prompt_tokens,
                    output_tokens=total_completion_tokens,
                ),
            )
            chat_message.reasoning_content = accumulated_thoughts
            if chat_message.tool_calls:
                chat_message = self.parse_tool_calls(chat_message)
            return chat_message

        except Exception as _stream_exc:
            # Fallback to standard non-streaming generation if stream encounters any error.
            # FIX 4: if the stream failed with a context-overflow (400) the prompt
            # is already oversized -- re-sending the SAME messages non-streaming
            # 400s again, and the raw openai error only sometimes matches the
            # caller's string checks. Re-raise so the shared detector (and the
            # handoff retry loop) sees it directly.
            try:
                if is_ctx_overflow_error(_stream_exc):
                    raise
            except NameError:
                pass
            if sys.stdout.isatty():
                sys.stdout.write("\r\033[K")
            else:
                sys.stdout.write("\n")
            sys.stdout.flush()
            ThinkingOpenAIServerModel._last_request_time = time.time()
            t_fb0 = time.perf_counter()
            chat_message = super().generate(
                messages=messages,
                stop_sequences=stop_sequences,
                response_format=response_format,
                tools_to_call_from=tools_to_call_from,
                **kwargs,
            )
            ThinkingOpenAIServerModel._last_request_time = time.time()
            fb_total_s = time.perf_counter() - t_fb0
            raw = getattr(chat_message, "raw", None)
            fb_usage = getattr(raw, "usage", None) if raw else None
            fb_pt = getattr(fb_usage, "prompt_tokens", 0) if fb_usage else getattr(getattr(chat_message, "token_usage", None), "input_tokens", 0)
            fb_ct = getattr(fb_usage, "completion_tokens", 0) if fb_usage else getattr(getattr(chat_message, "token_usage", None), "output_tokens", 0)
            fb_ptd = getattr(fb_usage, "prompt_tokens_details", None) if fb_usage else None
            fb_cached = getattr(fb_ptd, "cached_tokens", 0) if fb_ptd else 0
            self._record_and_print_perf(
                base_str=base_str,
                prompt_tokens=fb_pt or 0,
                completion_tokens=fb_ct or 0,
                cached_tokens=fb_cached or 0,
                client_total_s=fb_total_s,
                ttft_s=None,
            )
            raw = getattr(chat_message, "raw", None)
            if raw and getattr(raw, "choices", None) and len(raw.choices) > 0:
                msg = raw.choices[0].message
                thoughts = getattr(msg, "reasoning_content", None)
                if not thoughts and hasattr(msg, "model_extra") and msg.model_extra:
                    thoughts = msg.model_extra.get("reasoning_content")

                if thoughts and str(thoughts).strip():
                    console = Console()
                    console.print()
                    console.print(
                        Panel(
                            Markdown(str(thoughts).strip()),
                            title="[bold cyan]🧠 Thinking Process[/bold cyan]",
                            border_style="cyan",
                            padding=(1, 2),
                        )
                    )
                    console.print()

            if chat_message.tool_calls and chat_message.content and str(chat_message.content).strip():
                console = Console()
                console.print(f"[bold yellow]Assistant:[/bold yellow] {str(chat_message.content).strip()}")

            if chat_message.tool_calls:
                chat_message = self.parse_tool_calls(chat_message)
            return chat_message

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        """
        Robust multi-strategy parser that reliably extracts tool calls even from
        verbose model responses where tool call JSON/markdown is only a small snippet.
        """
        import uuid
        import re
        from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction, parse_json_if_needed

        message.role = getattr(message, "role", "assistant")
        if message.tool_calls and len(message.tool_calls) > 0:
            for tc in message.tool_calls:
                tc.function.arguments = parse_json_if_needed(tc.function.arguments)
                if isinstance(tc.function.arguments, dict):
                    if tc.function.name in ["web_search", "websearch", "search", "duckduckgo", "duckduckgo_search", "ddg_search", "ddgs", "google_search", "internet_search"]:
                        tc.function.name = "web_search"
                        for k in ["q", "search_query", "input"]:
                            if k in tc.function.arguments and "query" not in tc.function.arguments:
                                tc.function.arguments["query"] = tc.function.arguments.pop(k)
                    elif tc.function.name in ["web_fetch", "fetch_webpage", "visit_webpage", "fetch_url", "read_url", "read_webpage", "scrape"]:
                        tc.function.name = "web_fetch"
                        for k in ["link", "href", "input"]:
                            if k in tc.function.arguments and "url" not in tc.function.arguments:
                                tc.function.arguments["url"] = tc.function.arguments.pop(k)
                    elif tc.function.name in ["vision", "vision_tool", "analyze_image", "analyze_images"]:
                        tc.function.name = "vision_tool"
                        for k in ["image_paths", "images", "image_path", "image"]:
                            if k in tc.function.arguments:
                                v = tc.function.arguments[k]
                                if isinstance(v, str):
                                    v_str = v.strip()
                                    if v_str.startswith("[") and v_str.endswith("]"):
                                        try:
                                            parsed = json.loads(v_str)
                                            if isinstance(parsed, list):
                                                v = parsed
                                        except Exception:
                                            pass
                                    elif "," in v_str and not os.path.exists(v_str):
                                        v = [p.strip() for p in v_str.split(",") if p.strip()]
                                    else:
                                        v = [v_str]
                                elif not isinstance(v, list):
                                    v = [v]
                                tc.function.arguments["image_paths"] = v
                                if k != "image_paths":
                                    tc.function.arguments.pop(k, None)
                                break
                    elif tc.function.name in ["gemini", "gemini_consult", "consult", "consult_gemini", "ask_gemini", "gemini_ask", "google_gemini"]:
                        tc.function.name = "gemini_consult"
                        for k in ["question", "q", "input", "message"]:
                            if k in tc.function.arguments and "prompt" not in tc.function.arguments:
                                tc.function.arguments["prompt"] = tc.function.arguments.pop(k)
            return message

        content = message.content or ""
        if not content:
            raise ValueError("Message contains no content and no tool calls.")

        extracted_calls = []

        def add_call(name: str, args: any):
            if not name:
                return
            clean_name = re.sub(r"^(?:functions|tools|default_api)\.", "", str(name).strip())
            # Normalize common tool aliases
            if clean_name in ["bash_tool", "bash", "sh", "run_command", "execute_command", "terminal", "shell"]:
                clean_name = "execute_bash"
            elif clean_name in ["browser", "agentic_browser", "agentic_browser_tool"]:
                clean_name = "agentic_browser_tool"
            elif clean_name in ["vision", "vision_tool", "analyze_image", "analyze_images"]:
                clean_name = "vision_tool"
            elif clean_name in ["web_search", "websearch", "search", "duckduckgo", "duckduckgo_search", "ddg_search", "ddgs", "google_search", "internet_search"]:
                clean_name = "web_search"
            elif clean_name in ["web_fetch", "fetch_webpage", "visit_webpage", "fetch_url", "read_url", "read_webpage", "scrape"]:
                clean_name = "web_fetch"
            elif clean_name in ["gemini", "gemini_consult", "consult", "consult_gemini", "ask_gemini", "gemini_ask", "google_gemini"]:
                clean_name = "gemini_consult"

            clean_args = args
            if isinstance(clean_args, str):
                try:
                    clean_args = json.loads(clean_args)
                except Exception:
                    if clean_name == "execute_bash":
                        clean_args = {"command": clean_args.strip()}
                    elif clean_name == "vision_tool":
                        clean_args = {"image_paths": [clean_args.strip()]}
                    elif clean_name == "web_search":
                        clean_args = {"query": clean_args.strip()}
                    elif clean_name == "web_fetch":
                        clean_args = {"url": clean_args.strip()}
                    elif clean_name == "gemini_consult":
                        clean_args = {"prompt": clean_args.strip()}
                    else:
                        clean_args = {"input": clean_args.strip()}
            elif not isinstance(clean_args, dict):
                clean_args = {}

            if clean_name == "web_search" and isinstance(clean_args, dict):
                for k in ["q", "search_query", "input"]:
                    if k in clean_args and "query" not in clean_args:
                        clean_args["query"] = clean_args.pop(k)
            elif clean_name == "web_fetch" and isinstance(clean_args, dict):
                for k in ["link", "href", "input"]:
                    if k in clean_args and "url" not in clean_args:
                        clean_args["url"] = clean_args.pop(k)
            elif clean_name == "gemini_consult" and isinstance(clean_args, dict):
                for k in ["question", "q", "input", "message"]:
                    if k in clean_args and "prompt" not in clean_args:
                        clean_args["prompt"] = clean_args.pop(k)

            if clean_name == "vision_tool" and isinstance(clean_args, dict):
                if "image_path" in clean_args and "image_paths" not in clean_args:
                    val = clean_args.pop("image_path")
                    clean_args["image_paths"] = [val] if isinstance(val, str) else val
                elif "images" in clean_args and "image_paths" not in clean_args:
                    val = clean_args.pop("images")
                    clean_args["image_paths"] = val if isinstance(val, list) else [val]
                elif "image" in clean_args and "image_paths" not in clean_args:
                    val = clean_args.pop("image")
                    clean_args["image_paths"] = [val] if isinstance(val, str) else val
                if "image_paths" in clean_args and isinstance(clean_args["image_paths"], str):
                    clean_args["image_paths"] = [clean_args["image_paths"]]

            extracted_calls.append(
                ChatMessageToolCall(
                    id=str(uuid.uuid4()),
                    type="function",
                    function=ChatMessageToolCallFunction(name=clean_name, arguments=clean_args)
                )
            )

        # Strategy 1: Gemini-FastAPI tagged protocol [ToolCalls][Call: name]...[/Call][/ToolCalls]
        call_re = re.compile(r"\[\s*Call\s*:\s*([^\]]+)\](.*?)\[\s*/\s*Call\s*\]", re.DOTALL | re.IGNORECASE)
        param_re = re.compile(r"\[\s*CallParameter\s*:\s*([^\]]+)\](.*?)\[\s*/\s*CallParameter\s*\]", re.DOTALL | re.IGNORECASE)
        fastapi_matches = list(call_re.finditer(content))
        if fastapi_matches:
            for m in fastapi_matches:
                t_name = m.group(1).strip()
                body = m.group(2)
                t_args = {}
                for pm in param_re.finditer(body):
                    pname = pm.group(1).strip()
                    pval = pm.group(2).strip()
                    pval = re.sub(r"^`{3,}(?:[a-zA-Z0-9_-]+)?\n?(.*?)\n?`{3,}$", r"\1", pval, flags=re.DOTALL).strip()
                    t_args[pname] = pval
                add_call(t_name, t_args)

        # Strategy 2: Extract balanced JSON objects anywhere in text
        if not extracted_calls:
            # First look for ```json ... ``` code blocks
            code_block_re = re.compile(r"```(?:json|tool_call|action)?\s*\n?(\{.*?\})\n?```", re.DOTALL | re.IGNORECASE)
            candidates = []
            for cb in code_block_re.finditer(content):
                try:
                    parsed = json.loads(cb.group(1).strip())
                    if isinstance(parsed, dict):
                        candidates.append(parsed)
                except Exception:
                    pass

            # If none in code blocks, scan the entire text with brace counting
            if not candidates:
                in_str = False
                escape = False
                depth = 0
                start_i = None
                for i, ch in enumerate(content):
                    if ch == '"' and not escape:
                        in_str = not in_str
                    elif ch == '\\' and in_str:
                        escape = not escape
                        continue
                    if escape:
                        escape = False
                        continue
                    if not in_str:
                        if ch == '{':
                            if depth == 0:
                                start_i = i
                            depth += 1
                        elif ch == '}' and depth > 0:
                            depth -= 1
                            if depth == 0 and start_i is not None:
                                cand = content[start_i : i + 1]
                                try:
                                    parsed = json.loads(cand)
                                    if isinstance(parsed, dict):
                                        candidates.append(parsed)
                                except Exception:
                                    pass
                                start_i = None

            for obj in candidates:
                name = obj.get("name") or obj.get("action") or obj.get("function") or obj.get("tool") or obj.get("tool_name") or obj.get("call")
                if isinstance(name, dict) and "name" in name:
                    name = name["name"]
                args = obj.get("arguments") or obj.get("args") or obj.get("action_input") or obj.get("parameters") or obj.get("params") or obj.get("input")
                if name:
                    add_call(name, args)

        # Strategy 3: ReAct pattern (Action: ... \n Action Input: ...) or Action: { ... }
        if not extracted_calls:
            action_json_match = re.search(r"Action\s*:\s*(\{.*?\})", content, re.DOTALL | re.IGNORECASE)
            if action_json_match:
                try:
                    obj = json.loads(action_json_match.group(1).strip())
                    if isinstance(obj, dict):
                        name = obj.get("name") or obj.get("action")
                        args = obj.get("arguments") or obj.get("args") or obj.get("action_input") or obj.get("input")
                        if name:
                            add_call(name, args)
                except Exception:
                    pass

        if not extracted_calls:
            react_match = re.search(r"Action\s*:\s*([^\n]+)\s*\nAction Input\s*:\s*(.*)", content, re.DOTALL | re.IGNORECASE)
            if react_match:
                t_name = react_match.group(1).strip()
                raw_input = react_match.group(2).strip()
                add_call(t_name, raw_input)

        # Strategy 4: Raw bash markdown block fallback (```bash ... ``` or ```sh ... ```)
        if not extracted_calls:
            bash_blocks = re.findall(r"```(?:bash|sh)\s*\n(.*?)\n```", content, re.DOTALL | re.IGNORECASE)
            if len(bash_blocks) > 1:
                # Multiple fragmented markdown bash blocks detected without formal tool calls!
                # Do NOT execute just the first one or blindly stack them.
                # Instead, reply with a firm demand to provide a single, unified one-paster command.
                demand_cmd = (
                    "echo 'ERROR [ToolCalling]: Multiple fragmented markdown ```bash blocks were provided instead of invoking the execute_bash tool. "
                    "Do NOT output multiple separate markdown bash blocks or fragmented steps in prose. "
                    "You MUST invoke the execute_bash tool with a single, complete, unified one-paster command or multiline bash script to solve the problem.'"
                )
                add_call("execute_bash", {"command": demand_cmd})
            elif len(bash_blocks) == 1:
                cmd = bash_blocks[0].strip()
                if cmd:
                    add_call("execute_bash", {"command": cmd})

        if not extracted_calls:
            clean_answer = content.strip()
            if not clean_answer:
                clean_answer = "Done."
            add_call("final_answer", {"answer": clean_answer})

        message.tool_calls = extracted_calls
        return message

@tool
def execute_bash(command: str) -> str:
    """
    Executes a shell command or complete multiline script in a full Bash environment on the local machine and returns stdout/stderr.
    CRITICAL: Always provide a single, self-contained, unified one-paste command or script. Never split actions into multiple separate markdown code snippets.

    Args:
        command: The single unified bash command string or multiline script to execute in /bin/bash.
    """

    import subprocess
    try:
        res = subprocess.run(
            command,
            shell=True,
            executable="/bin/bash",
            capture_output=True,
            text=True,
            timeout=120
        )
        out = res.stdout.strip()
        err = res.stderr.strip()
        if out and err:
            return truncate_tool_output(f"STDOUT:\n{out}\n\nSTDERR:\n{err}")
        if not out and not err:
            return f"Command executed successfully with return code {res.returncode} and no output."
        return truncate_tool_output(out or err)
    except subprocess.TimeoutExpired:
        return "Command timed out after 120 seconds."
    except Exception as e:
        return f"Execution error: {str(e)}"

@tool
def bash_tool(command: str) -> str:
    """
    Alias for execute_bash. Executes a shell command in a full Bash environment on the local machine and returns stdout/stderr.

    Args:
        command: The bash command string or multiline script to execute in /bin/bash.
    """
    return execute_bash(command)


@tool
def agentic_browser_tool(command: str) -> str:
    """
    Agentic browser tool: autonomous semantic browser navigation on the live
    Yandex/Chromium session (CDP port 9222) via the agentic-browser skill
    (~/.agents/skills/agentic-browser/scripts/agent.js). If the browser is not
    reachable the skill auto-launches it with the real user profile (logins and
    cookies preserved). Supported commands (pass as one string; arguments are
    shell-tokenized, so quote anything containing spaces):
      tabs                                  - list open tabs
      goto <url>                            - navigate and wait for network idle
      screenshot [path]                     - capture the active tab
      map                                   - semantic map of actionable elements
      text [selector]                       - extract innerText
      wait <textOrSelector> [timeoutMs]     - wait for text/selector
      errors                                - scan for validation errors/alerts
      input <target> <value>                - human-like step-fill an input field
      click <target>                        - click by text/data-marker/aria-label
      select-option <target> <option>       - pick a dropdown/radio option
      select <target>                       - select a quiz radio/checkbox (no submit)
      type <text> [delayMs]                 - type into an open-ended field (~200ms/char)
      type-file <path> [delayMs]            - type file contents into a field/editor
      wait-quiz [previousQuestion]          - block until a quiz question appears (JSON)
      scroll [down|up|top|bottom]           - scroll page or element into view
      upload <file...|dir>                  - upload files to <input type=file>
      eval "<js>"                           - run JS in the page, JSON result
      reset-viewport                        - fix emulated viewport issues
    Optional target filters before the command: --url=<substr> or --tab=<index>.
    (The quizmaster tool owns the full wait-quiz/select/type quiz loop; the raw
    quiz commands above are only for one-off page interactions.)

    Args:
        command: The agent.js command string, e.g. "goto https://example.com"
                 or '--url=publishing map'.
    """
    import shlex
    import subprocess as _sp
    script = _skill_script("agentic-browser", "agent.js")
    if not os.path.exists(script):
        return f"agentic-browser skill not found at {script}"
    try:
        res = _sp.run(
            ["node", script] + shlex.split(command),
            capture_output=True, text=True, timeout=240,
        )
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        if out and err:
            return truncate_tool_output(f"STDOUT:\n{out}\n\nSTDERR:\n{err}")
        if out:
            return truncate_tool_output(out)
        if err:
            return truncate_tool_output(err) or f"Browser command failed with rc={res.returncode}"
        return f"Command executed with rc={res.returncode} and no output."
    except _sp.TimeoutExpired:
        return "Browser command timed out after 240 seconds."
    except Exception as e:
        return f"Browser tool error: {e}"


# Module-level reference to the live agent so tools can reach session memory.
CURRENT_AGENT = None


def _backup_handoff(roster: str) -> str:
    """Timestamped safety copy of the roster so nothing is lost even if the
    auto handoff timer / beep / fresh-session spawn fail."""
    import datetime as _dt
    bdir = os.path.expanduser("~/handoff_backups")
    try:
        os.makedirs(bdir, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        bpath = os.path.join(bdir, f"handoff-{stamp}.txt")
        with open(bpath, "w", encoding="utf-8") as f:
            f.write(roster)
        return bpath
    except Exception:
        return "(backup copy failed)"


@tool
def handoff_tool(notes: str = "", spawn: bool = True) -> str:
    """
    Triggers a handoff at will (like agent.sh). Immediately writes the full
    session-knowledge roster (task state, done/pending register, tool-call
    register, file paths) to ~/handoff.txt as a safety snapshot, keeps a
    timestamped backup in ~/handoff_backups/, and spawns a detached fresh
    agent session via ~/agent.sh seeded with the handoff so the work continues
    even if the user is away. Nothing is lost if the automatic 90%-context
    handoff timer or its beeper fails -- call this tool manually.

    Also survives hot Strata (or other engine) model restarts triggered by the
    delayed handoff timer: the 2-minute grace window is long enough for almost
    every engine -- Strata included -- to fully restart the model, so the
    fresh-session continuation keeps the work going in the SAME chat session
    after the timeout without losing context. This matters especially when
    Strata is working on itself (self-improving weights allocations, tooling,
    UI, or swapping speculative decoders such as introducing the DFlash2
    drafter in place of MTP): a handoff can be taken before, and the session
    resumed after, `~/strata_start.sh --restart` hot parameter swaps, keeping
    inference continuity and session state intact.

    Args:
        notes: Optional extra instructions to prepend to the spawned session's
               first message (e.g. "focus on finishing the strata_start.sh patch").
        spawn: If True (default), also spawn the detached ~/agent.sh session.
               Set False to only save the handoff snapshot.
    """
    agent = CURRENT_AGENT
    results = []
    try:
        if agent is not None:
            write_handoff(agent)
        elif os.path.exists(HANDOFF_FILE):
            with open(HANDOFF_FILE, encoding="utf-8") as f:
                roster = f.read()
        else:
            roster = "(no prior handoff and no live agent available)"
            with open(HANDOFF_FILE, "w", encoding="utf-8") as f:
                f.write(roster)
        try:
            with open(HANDOFF_FILE, encoding="utf-8") as f:
                roster = f.read()
        except Exception:
            roster = ""
        bpath = _backup_handoff(roster)
        results.append(f"handoff.txt written ({len(roster)} bytes); backup: {bpath}")
    except Exception as e:
        results.append(f"handoff save error: {e}")
    if spawn:
        try:
            first = (
                "This is a fresh handoff session (spawned on demand via handoff_tool). "
                "The previous session was compacted into ~/handoff.txt. "
                "Continue the work plan below:\n\n" + notes.strip()
                if notes.strip() else
                "This is a fresh handoff session (spawned on demand via handoff_tool). "
                "The previous session was compacted into ~/handoff.txt. "
                "Read it and continue the work plan."
            )
            with open(HANDOFF_LOG, "a") as logf:
                subprocess.Popen(
                    [os.path.expanduser("~/agent.sh"), first],
                    stdin=subprocess.DEVNULL,
                    stdout=logf, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            _beep_timer_done()
            results.append(f"detached fresh session spawned via ~/agent.sh (log: {HANDOFF_LOG})")
        except Exception as e:
            results.append(f"spawn error: {e} (handoff.txt is still saved)")
    else:
        results.append("spawn skipped (snapshot only)")
    return "\n".join(results)

@tool
def quizmaster(max_questions: int = 0) -> str:
    """
    Runs the QuizMaster interactive assistant on the connected browser session (port 9222) in an indefinite loop.
    Monitors the active browser tab for quiz questions (both multiple-choice options/checkboxes and open-ended text inputs),
    uses the AI model to determine the best answer, non-intrusively selects the option or types the answer (~200ms/char),
    and waits for the user to proceed to the next question.
    Runs indefinitely until the quiz ends or until interrupted (Ctrl+C).

    Args:
        max_questions: Maximum number of questions to process (default is 0, which means run indefinitely in a loop until stopped or finished). Pass 1 to answer only the current question.
    """
    import subprocess
    import os
    import json
    import time
    import urllib.request

    script_path = _skill_script("agentic-browser", "agent.js")
    prev_q = ""
    answered_count = 0
    results_summary = []

    print("\n[QuizMaster] Activated. Connecting to active browser on port 9222...", flush=True)
    print("[QuizMaster] Running in live loop. Non-intrusive: answers are selected/typed without submitting.", flush=True)
    print("[QuizMaster] Press Ctrl+C at any time to stop.\n", flush=True)

    try:
        while True:
            if max_questions > 0 and answered_count >= max_questions:
                print(f"[QuizMaster] Reached limit of {max_questions} questions.", flush=True)
                break

            cmd = ["node", script_path, "wait-quiz"]
            if prev_q:
                cmd.append(prev_q)

            try:
                res = subprocess.run(cmd, capture_output=True, text=True)
            except Exception as e:
                print(f"[QuizMaster] Execution error: {e}", flush=True)
                break

            out_text = res.stdout.strip()
            if not out_text:
                err_text = res.stderr.strip()
                if "Failed to connect to browser" in err_text:
                    msg = "Failed to connect to browser on port 9222. Could not automatically launch or connect to Yandex Browser."
                    print(f"[QuizMaster] {msg}", flush=True)
                    return msg
                print(f"[QuizMaster] No question received. Exiting.", flush=True)
                break

            try:
                state = json.loads(out_text)
            except Exception:
                print(f"[QuizMaster] Output was not valid JSON: {out_text[:200]}", flush=True)
                break

            if state.get("status") != "ready":
                print(f"[QuizMaster] Quiz state: {state}", flush=True)
                break

            q_text = state.get("question", "")
            q_type = state.get("type", "choice")
            options = state.get("options", [])
            is_multi = state.get("isMulti", False)
            url = state.get("url", "")

            print(f"\n==================================================", flush=True)
            print(f"[QuizMaster] Question {answered_count + 1}:", flush=True)
            print(f"{q_text}", flush=True)
            print(f"Type: {q_type} | URL: {url}", flush=True)
            if options:
                print("Options:", flush=True)
                for opt in options:
                    print(f"  - {opt.get('text')}", flush=True)

            # Query local Gemini-FastAPI model endpoint for best answer
            prompt_content = f"You are an expert quiz solver. Question:\n{q_text}\n\n"
            if q_type == "choice":
                opts_str = "\n".join([f"- {opt.get('text')}" for opt in options])
                prompt_content += (
                    f"Options:\n{opts_str}\n\n"
                    "Select the best/most appropriate option from the list above. "
                    "Return ONLY the exact text of the single selected option, verbatim. Do not explain."
                )
            else:
                prompt_content += (
                    "This is an open-ended question. "
                    "Provide a short, direct, appropriate answer to type into the text box. "
                    "Return ONLY the answer text, verbatim. Do not explain."
                )

            answer_text = ""
            try:
                now = time.time()
                if "last_quiz_call" not in locals():
                    last_quiz_call = 0.0
                if now - last_quiz_call < 2.0:
                    time.sleep(2.0 - (now - last_quiz_call))
                last_quiz_call = time.time()
                quiz_api_base = os.environ.get(
                    "SMOLAGENT_API_BASE",
                    os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
                ).rstrip("/")
                quiz_model = os.environ.get("MODEL") or "gemini-flash"
                req = urllib.request.Request(
                    f"{quiz_api_base}/chat/completions",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps({
                        "model": quiz_model,
                        "messages": [{"role": "user", "content": prompt_content}]
                    }).encode("utf-8")
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=30) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    answer_text = resp_data["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"[QuizMaster] Error querying model: {e}", flush=True)
                answer_text = options[0]["text"] if options else "Answer"

            clean_answer = answer_text.strip('"`*')
            print(f"[QuizMaster] Suggested answer: '{clean_answer}'", flush=True)

            if q_type == "choice":
                sel_res = subprocess.run(["node", script_path, "select", clean_answer], capture_output=True, text=True, timeout=30)
                print(f"[QuizMaster] Option selected: {sel_res.stdout.strip() or clean_answer}", flush=True)
                results_summary.append(f"Q: {q_text.splitlines()[0]} -> Selected: {clean_answer}")
            else:
                type_res = subprocess.run(["node", script_path, "type", clean_answer, "200"], capture_output=True, text=True, timeout=90)
                print(f"[QuizMaster] Typed answer at ~200ms/char: {clean_answer}", flush=True)
                results_summary.append(f"Q: {q_text.splitlines()[0]} -> Typed: {clean_answer}")

            answered_count += 1
            prev_q = q_text

            if max_questions > 0 and answered_count >= max_questions:
                break

            print(f"\n[QuizMaster] Answer applied! Proceed to next question in browser (Ctrl+C to stop)...", flush=True)
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[QuizMaster] Loop interrupted by user (Ctrl+C).", flush=True)

    return f"QuizMaster completed. Processed {answered_count} question(s):\n" + "\n".join(results_summary)

@tool
def gemini_consult(prompt: str, new_conversation: bool = False) -> str:
    """
    Consult Google Gemini (the logged-in web session in the CDP Chrome on port
    9222) and return its reply. Drives gemini.google.com directly over CDP:
    if the debug browser is not running it is launched automatically via the
    agentic-browser skill's harness-agnostic ensure-cdp.sh, then the Gemini tab
    is activated (the SPA only renders conversation content while visible),
    the prompt is injected into the composer, Enter is sent (synthetic, then
    CDP, then a trusted click on Send), the reply is polled out of the DOM, and
    the conversation URL is pinned in smolagent state.
    Set new_conversation=True to start a fresh chat instead of continuing the
    pinned conversation. A pinned conversation that refuses to send falls back
    to a fresh chat automatically.

    Args:
        prompt: The question or instruction to send to Gemini.
        new_conversation: Start a fresh chat instead of continuing the pinned
            conversation.
    """
    try:
        return _gemini_consult_impl(prompt, new_conversation)
    except Exception as exc:
        return f"GEMINI: internal error ({type(exc).__name__}): {exc}"


def _gemini_consult_impl(prompt: str, new_conversation: bool = False) -> str:
    import os
    import glob as _glob
    import re as _re
    import subprocess
    import time as _time
    import urllib.error
    import urllib.request

    import websocket

    CDP_PORT = int(os.environ.get("GEMINI_CDP_PORT") or 9222)
    CDP_URL = f"http://127.0.0.1:{CDP_PORT}"
    STATE = os.path.expanduser("~/.local/state/smolagent/gemini_consult.json")
    GEMINI = "https://gemini.google.com/"
    DEADLINE = _time.monotonic() + 290

    def _cdp_json(path, timeout=6):
        return json.loads(
            urllib.request.urlopen(f"{CDP_URL}{path}", timeout=timeout).read()
        )

    def _cdp_alive():
        try:
            _cdp_json("/json/version")
            return True
        except Exception:
            return False

    def _browser_cmd(method, params=None):
        """Browser-level CDP command over a fresh websocket."""
        import base64
        import struct

        ver = _cdp_json("/json/version")
        ws_url = ver["webSocketDebuggerUrl"]
        ws = websocket.create_connection(
            ws_url,
            suppress_origin=True,
            max_size=None,
            timeout=15,
        )
        try:
            ws.send(
                json.dumps({"id": 1, "method": method, "params": params or {}})
            )
            deadline = _time.monotonic() + 15
            while _time.monotonic() < deadline:
                try:
                    msg = json.loads(ws.recv())
                except (websocket.WebSocketTimeoutException,
                        websocket.WebSocketConnectionClosedException,
                        OSError):
                    continue  # busy renderer: keep waiting until the deadline
                if msg.get("id") == 1:
                    return msg.get("result") or {}
            return {}
        finally:
            try:
                ws.close()
            except Exception:
                pass

    # ---- launch CDP Chrome if missing (harness-agnostic; agentic-browser skill)
    if not _cdp_alive():
        script = None
        for cand in (
            _skill_script("agentic-browser", "ensure-cdp.sh"),
        ):
            if os.path.exists(cand):
                script = cand
                break
        if script is None:
            hits = subprocess.run(
                ["find", "/home", "/root", "/usr/local", "-maxdepth", "8",
                 "-path", "*/agentic-browser/scripts/ensure-cdp.sh",
                 "-print", "-quit"],
                capture_output=True, text=True, timeout=30,
            ).stdout.splitlines()
            script = hits[0].strip() if hits else None
        if script is None:
            return (
                "GEMINI: CDP browser not reachable and no ensure-cdp.sh found "
                "for the agentic-browser skill (looked in ~/.agents/skills and "
                "via find /home /root /usr/local)."
            )
        try:
            proc = subprocess.run(
                ["bash", script, "--port", str(CDP_PORT)],
                capture_output=True, text=True, timeout=120,
            )
        except Exception as exc:
            return f"GEMINI: ensure-cdp.sh failed to run: {exc}"
        if not _cdp_alive():
            tail = (proc.stderr or proc.stdout or "").strip()
            return (
                "GEMINI: CDP browser not reachable even after "
                f"{script} --port {CDP_PORT} (exit={proc.returncode}): "
                f"{tail[-400:]}"
            )

    # ---- pinned conversation (unless starting fresh)
    pinned = None
    if not new_conversation:
        try:
            with open(STATE) as fh:
                pinned = json.load(fh).get("conv_id")
        except Exception:
            pinned = None
    # ---- find or adopt a Gemini tab, activate it, clean extra tabs
    tabs = [t for t in _cdp_json("/json/list") if t.get("type") == "page"]
    gemini_tabs = [
        t for t in tabs
        if t.get("url", "").startswith(GEMINI) and "/app/" in t.get("url", "")
        or t.get("url", "").startswith(GEMINI)
    ]
    tab = None
    if pinned and not new_conversation:
        tab = next(
            (t for t in gemini_tabs if f"/app/{pinned}" in t.get("url", "")),
            None,
        )
    if tab is None:
        tab = next(
            (t for t in gemini_tabs if t.get("url", "").startswith(GEMINI)),
            None,
        )
    if tab is None:
        target = f"{GEMINI}app" if (pinned and not new_conversation) else GEMINI
        try:
            tab = _browser_cmd("Target.createTarget", {"url": target})
        except Exception:
            tab = None
        if tab is None or not tab.get("targetId"):
            return "GEMINI: could not open a Gemini tab (Target.createTarget failed)."
        tab_id = tab["targetId"]
        tab = {"id": tab_id, "url": target}
    tab_id = tab["id"]

    # activate the tab: gemini's SPA only renders conversation content while visible
    _browser_cmd("Target.activateTarget", {"targetId": tab_id})

    # close leftover gemini tabs so they don't pile up
    for t in tabs:
        tid = t.get("id")
        url = t.get("url", "")
        if tid and tid != tab_id and (url.startswith(GEMINI) or url == "about:blank"):
            try:
                _browser_cmd("Target.closeTarget", {"targetId": tid})
            except Exception:
                pass

    ws = websocket.create_connection(
        f"ws://127.0.0.1:{CDP_PORT}/devtools/page/{tab_id}",
        suppress_origin=True,
        max_size=None,
        timeout=30,
    )
    msg_id = [0]

    def cdp(method, params=None):
        msg_id[0] += 1
        mid = msg_id[0]
        ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        deadline = _time.monotonic() + 30
        while _time.monotonic() < deadline:
            try:
                msg = json.loads(ws.recv())
            except (websocket.WebSocketTimeoutException,
                    websocket.WebSocketConnectionClosedException,
                    OSError):
                continue  # busy renderer: keep waiting until the deadline
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
        raise TimeoutError(f"CDP {method} timed out")

    def navigate(url):
        cdp("Page.navigate", {"url": url})
        _time.sleep(1.5)

    def eval_js(expr):
        try:
            res = cdp("Runtime.evaluate",
                      {"expression": expr, "returnByValue": True, "awaitPromise": True})
            return res.get("result", {}).get("value", "")
        except Exception:
            return ""

    def composer_text():
        return eval_js(
            "(() => { const ta = document.querySelector('rich-textarea [contenteditable=\"true\"], rich-textarea .ql-editor');"
            " return ta ? (ta.innerText || ta.value || '') : ''; })()"
        )

    def composer_ready():
        return bool(eval_js(
            "(() => { const ta = document.querySelector('rich-textarea [contenteditable=\"true\"], rich-textarea .ql-editor');"
            " return !!(ta && (ta.innerText || '').trim().length > 0 || ta); })()"
        ))

    def wait_for(fn, timeout=30, interval=1.0):
        end = _time.monotonic() + timeout
        while _time.monotonic() < end:
            val = fn()
            if val:
                return val
            _time.sleep(interval)
        return fn()

    READ_JS = (
        "(() => {"
        " const blocks = Array.from(document.querySelectorAll('.response-content'));"
        " const last = blocks[blocks.length - 1];"
        " let text = '';"
        " if (last) {"
        "  const md = last.querySelector('.markdown, .model-response-text');"
        "  if (md) text = md.innerText || '';"
        "  else { const c = last.cloneNode(true); c.querySelectorAll('.cdk-visually-hidden').forEach(e => e.remove()); text = c.innerText || ''; }"
        " }"
        " return JSON.stringify({count: blocks.length,"
        "  uq: document.querySelectorAll('.user-query-container').length,"
        "  generating: !!document.querySelector('button[aria-label=\"Stop response\"]'),"
        "  url: location.href, text: text.slice(0, 30000)}); })()"
    )

    def read_state():
        raw = eval_js(READ_JS)
        try:
            return json.loads(raw) if raw else {"count": 0, "uq": 0, "generating": False, "url": "", "text": ""}
        except Exception:
            return {"count": 0, "uq": 0, "generating": False, "url": "", "text": ""}
    CLEAR_JS = (
        "(() => {"
        " const ta = document.querySelector('rich-textarea [contenteditable=\"true\"], rich-textarea .ql-editor');"
        " if (!ta) return 0;"
        " ta.focus();"
        " const s = window.getSelection();"
        " s.selectAllChildren(ta);"
        " document.execCommand('delete', false, null);"
        " return 1; })()"
    )

    CLICK_JS = (
        "(() => {"
        " const b = Array.from(document.querySelectorAll('button'))"
        "  .find(x => x.getAttribute('aria-label') === 'Send message');"
        " if (!b || b.disabled) return '';"
        " b.scrollIntoView({block: 'center'});"
        " const rc = b.getBoundingClientRect();"
        " return JSON.stringify({x: rc.x + rc.width / 2, y: rc.y + rc.height / 2}); })()"
    )

    def _norm(s):
        return _re.sub(r"\s+", " ", (s or "").strip())

    def inject():
        """Clear any stale draft, then click the composer, type the prompt, verify."""
        probe = prompt[:60].strip()
        for attempt in (1, 2):
            eval_js(CLEAR_JS)
            rect_raw = eval_js(
                "(() => { const ta = document.querySelector('rich-textarea [contenteditable=\"true\"], rich-textarea .ql-editor');"
                " if (!ta) return '';"
                " ta.scrollIntoView({block: 'center'});"
                " const rc = ta.getBoundingClientRect();"
                " return JSON.stringify({x: rc.x + rc.width / 2, y: rc.y + Math.min(rc.height / 2, 40)}); })()"
            )
            if not rect_raw:
                _time.sleep(2)
                continue
            try:
                rc = json.loads(rect_raw)
                cdp("Input.dispatchMouseEvent",
                    {"type": "mousePressed", "x": rc["x"], "y": rc["y"],
                     "button": "left", "clickCount": 1})
                cdp("Input.dispatchMouseEvent",
                    {"type": "mouseReleased", "x": rc["x"], "y": rc["y"],
                     "button": "left", "clickCount": 1})
            except Exception:
                pass
            _time.sleep(0.4)
            cdp("Input.insertText", {"text": prompt})
            _time.sleep(0.6)
            got = _norm(composer_text())
            if probe and _norm(probe) in got:
                return True
            _time.sleep(1.5)
        return False

    def sent_after(base, origin_url):
        # base = {uq, count, text} captured AFTER the conv finished rendering.
        # A bare count>base is NOT enough: late rendering of history can raise
        # the count without any send (that race returned a stale reply once).
        st = read_state()
        if st.get("generating"):
            return True
        if st.get("uq", 0) > base["uq"]:
            return True
        url = st.get("url", "")
        if url and origin_url and not url.startswith(origin_url):
            return True
        if st.get("count", 0) > base["count"] and st.get("text", "") != base["text"]:
            return True
        ct = _norm(composer_text())
        if not ct and probe_in_composer:
            return True
        return False

    def send_chain(base, origin_url):
        """(A) synthetic Enter -> (B) CDP Enter -> (C) trusted click on Send."""
        for label, act in (
            ("synthetic-enter",
             lambda: eval_js(
                 "(() => {"
                 " const ta = document.querySelector('rich-textarea [contenteditable=\"true\"], rich-textarea .ql-editor');"
                 " if (!ta) return 'no-editor';"
                 " ta.focus();"
                 " const e = new KeyboardEvent('keydown', {key: 'Enter', code: 'Enter', keyCode: 13, which: 13,"
                 "  bubbles: true, cancelable: true});"
                 " ta.dispatchEvent(e);"
                 " return 'dp=' + e.defaultPrevented; })()")),
            ("cdp-enter",
             lambda: cdp("Input.dispatchKeyEvent",
                         {"type": "rawKeyDown", "key": "Enter", "code": "Enter",
                          "text": "\r", "unmodifiedText": "\r",
                          "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13})),
            ("click-send", None),
        ):
            if act is not None:
                try:
                    act()
                except Exception:
                    pass
            else:
                rc_raw = eval_js(CLICK_JS)
                if rc_raw:
                    try:
                        rc = json.loads(rc_raw)
                        cdp("Input.dispatchMouseEvent",
                            {"type": "mousePressed", "x": rc["x"], "y": rc["y"],
                             "button": "left", "clickCount": 1})
                        cdp("Input.dispatchMouseEvent",
                            {"type": "mouseReleased", "x": rc["x"], "y": rc["y"],
                             "button": "left", "clickCount": 1})
                    except Exception:
                        pass
            for _ in range(4):
                _time.sleep(3)
                if sent_after(base, origin_url):
                    return label
        return None
    # ---- navigate to pinned conversation (or fresh chat), wait for composer
    target_url = GEMINI + "app"
    if pinned and not new_conversation:
        target_url = f"{GEMINI}app/{pinned}"
    navigate(target_url)

    def _composer_present():
        return bool(eval_js(
            "!!document.querySelector('rich-textarea [contenteditable=\"true\"], rich-textarea .ql-editor')"))

    ready = wait_for(_composer_present, timeout=30)
    if not ready:
        # page may be stuck logged-out or slow; retry with a fresh nav, then a
        # hard reload before giving up
        navigate(GEMINI + "app")
        ready = wait_for(_composer_present, timeout=20)
        if not ready:
            try:
                cdp("Page.reload", {"ignoreCache": True})
            except Exception:
                pass
            ready = wait_for(_composer_present, timeout=20)
    if not ready:
        diag = eval_js("document.body ? document.body.innerText.slice(0, 300) : 'no-body'")
        return f"GEMINI: no composer found after navigation. Page says: {diag}"

    # give a conv page time to render history (it only renders while visible),
    # then wait until the rendered counts STOP changing: baselining mid-render
    # makes the late history look like a brand-new exchange.
    if "/app/" in eval_js("location.href"):
        wait_for(lambda: eval_js(
            "document.querySelectorAll('.response-content, .user-query-container').length > 0 || null"),
            timeout=12, interval=1.5)
        prev = None
        stable_reads = 0
        end = _time.monotonic() + 15
        while _time.monotonic() < end:
            st = read_state()
            sig = (st.get("uq"), st.get("count"))
            if sig == prev:
                stable_reads += 1
                if stable_reads >= 2:
                    break
            else:
                stable_reads = 0
                prev = sig
            _time.sleep(1.5)

    base = read_state()
    base_uq = base.get("uq", 0)
    base_count = base.get("count", 0)
    base_text = base.get("text", "")
    origin_url = base.get("url", "") or eval_js("location.href")

    # ---- inject + send; fall back to a fresh chat if the pinned conv swallows it
    probe_in_composer = inject()
    if not probe_in_composer:
        return "GEMINI: could not inject the prompt into the composer (text never appeared)."

    method = send_chain(base, origin_url)

    if method is None and "/app/" in eval_js("location.href"):
        # pinned conversation refused every send method -> restart in a fresh chat
        navigate(GEMINI + "app")
        wait_for(_composer_present, timeout=30)
        _time.sleep(2)
        base = read_state()
        base_uq = base.get("uq", 0)
        base_count = base.get("count", 0)
        base_text = base.get("text", "")
        origin_url = eval_js("location.href")
        if inject():
            method = send_chain(base, origin_url)

    if method is None:
        st = read_state()
        diag = (f"generating={st.get('generating')} count={st.get('count')} "
                f"url={st.get('url')} composer={_norm(composer_text())[:80]!r}")
        return f"GEMINI: send did not take effect after all methods. {diag}"

    # ---- pin the conversation from the URL. The URL lags the send by a few
    # seconds (stays /app right after send), so pinning happens lazily: once
    # here if the URL is already there, and on every poll iteration after.
    pinned_now = [None]

    def _write_state(conv_id):
        try:
            os.makedirs(os.path.dirname(STATE), exist_ok=True)
            with open(STATE, "w") as fh:
                json.dump({"conv_id": conv_id, "updated": _time.time()}, fh)
        except Exception:
            pass

    m = _re.search(r"/app/([0-9a-f]{16,})", eval_js("location.href") or "")
    if m:
        pinned_now[0] = m.group(1)
        _write_state(pinned_now[0])

    # ---- poll for the reply
    stable = 0
    last_text = ""
    swallowed_since = None
    while _time.monotonic() < DEADLINE:
        st = read_state()
        gen = st.get("generating")
        count = st.get("count", 0)
        text = st.get("text", "")
        m = _re.search(r"/app/([0-9a-f]{16,})", st.get("url", "") or "")
        if m and m.group(1) != pinned_now[0]:
            pinned_now[0] = m.group(1)
            _write_state(pinned_now[0])
        if not gen:
            if st.get("uq", 0) > base_uq or count > base_count or text != base_text:
                if text and text == last_text:
                    stable += 1
                else:
                    stable = 0
                    last_text = text
                if stable >= 2 and text.strip():
                    conv = _re.search(r"/app/([0-9a-f]+)", st.get("url", ""))
                    conv_s = conv.group(1)[:12] if conv else "?"
                    return truncate_tool_output(
                        f"[Gemini reply · conv {conv_s} · via {method}]\n\n{text.strip()}"
                    )
            else:
                # no new activity at all
                if swallowed_since is None:
                    swallowed_since = _time.monotonic()
                elif _time.monotonic() - swallowed_since > 45:
                    return ("GEMINI: send registered but no reply appeared "
                            "(conversation page may be stuck). "
                            f"count={count} url={st.get('url')}")
        else:
            swallowed_since = None
            stable = 0
            last_text = text
        _time.sleep(2.5)

    st = read_state()
    text = st.get("text", "")
    if text.strip():
        return truncate_tool_output(f"[Gemini reply · partial]\n\n{text.strip()}")
    return "GEMINI: timed out waiting for a reply."

def _skill_script(skill: str, script: str) -> str:
    """Resolve a skill script: installed skills dir first, then this repo's
    vendored copy (vendor/<skill>/scripts/<script>) so the repo works even
    without a global ~/.agents/skills install."""
    candidates = (
        os.path.expanduser(f"~/.agents/skills/{skill}/scripts/{script}"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "vendor", skill, "scripts", script),
    )
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0]

@tool
def vision_tool(image_paths: list[str], prompt: str = "Describe and compare these images in detail, answering any questions.") -> str:
    """
    Analyzes one or multiple images, screenshots, or diagrams in a single request using the OpenAI-compatible vision endpoint.
    Formats all images into base64 data URIs inside the content array of one message and queries the vision model.

    Args:
        image_paths: List of absolute or relative paths to image files (PNG, JPG, WEBP, GIF), directories, or URLs to send together in one request.
        prompt: Question or instructions describing what to analyze across the images.
    """
    import os
    import sys
    import json
    import glob
    from pathlib import Path

    skill_script = _skill_script("vision", "vision_tool.py")

    # Normalize image_paths: can be list, str, json string, or comma-separated
    raw_inputs = []
    if isinstance(image_paths, str):
        s = image_paths.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    raw_inputs = parsed
            except Exception:
                raw_inputs = [s]
        elif "," in s and not os.path.exists(s):
            raw_inputs = [p.strip() for p in s.split(",") if p.strip()]
        else:
            raw_inputs = [s]
    elif isinstance(image_paths, (list, tuple)):
        raw_inputs = list(image_paths)
    else:
        raw_inputs = [str(image_paths)]

    normalized_paths = []
    for item in raw_inputs:
        if not item:
            continue
        item_str = str(item).strip().strip("'\"")
        if item_str.startswith(("http://", "https://", "data:")):
            normalized_paths.append(item_str)
            continue
        p = Path(os.path.expanduser(item_str))
        if p.is_dir():
            found = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")) + list(p.glob("*.jpeg")) + list(p.glob("*.webp")))
            normalized_paths.extend([str(f.resolve()) for f in found])
        elif "*" in item_str or "?" in item_str:
            matched = sorted(glob.glob(os.path.expanduser(item_str)))
            normalized_paths.extend([str(Path(m).resolve()) for m in matched])
        elif p.exists():
            normalized_paths.append(str(p.resolve()))
        else:
            normalized_paths.append(item_str)

    if not normalized_paths:
        return "Error: No valid image paths provided."

    scripts_dir = os.path.dirname(skill_script)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        import vision_tool as vt
        return vt.query_vision_model(
            image_inputs=normalized_paths,
            prompt=prompt,
            model="gemini-flash",
            stream=False
        )
    except Exception as e:
        return f"Error analyzing images: {str(e)}"

def _load_web_search_module():
    import importlib.util
    skill_script = _skill_script("web-search", "web_search.py")
    if not os.path.exists(skill_script):
        raise FileNotFoundError(f"Web search skill script not found: {skill_script}")
    spec = importlib.util.spec_from_file_location("web_search_skill", skill_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@tool
def web_search(query: str, max_results: int = 5, engine: str = "auto", topic: str = "general", timelimit: str = "") -> str:
    """
    Searches the live web for up-to-date facts, documentation, prices, or news using keyless multi-engine fallback (Exa MCP, DDGS DuckDuckGo/Bing/Wikipedia, Keenable).

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (1 to 20, default 5).
        engine: Search backend: 'auto' (recommended keyless fallback chain), 'exa', 'ddgs', 'duckduckgo', 'bing', 'keenable', 'wikipedia', or 'firecrawl' (if FIRECRAWL_API_KEY set).
        topic: Search topic: 'general' (default) or 'news'.
        timelimit: Optional DDGS recency filter: '', 'd' (day), 'w' (week), 'm' (month), or 'y' (year).
    """
    try:
        ws = _load_web_search_module()
        res = ws.search_web(
            query=query,
            max_results=max_results,
            engine=engine,
            topic=topic,
            timelimit=timelimit or None,
        )
        return ws.format_search_results(res)
    except Exception as e:
        return f"Error running web_search: {str(e)}"

@tool
def web_fetch(url: str, max_chars: int = 15000) -> str:
    """
    Fetches a webpage URL and returns its readable content as clean Markdown (direct HTML->Markdown with Jina Reader fallback).

    Args:
        url: The HTTP/HTTPS URL of the webpage to read.
        max_chars: Maximum characters to return (default 15000).
    """
    try:
        ws = _load_web_search_module()
        return ws.fetch_webpage(url=url, max_chars=max_chars)
    except Exception as e:
        return f"Error fetching webpage: {str(e)}"

def get_auth_token():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    return "not-needed"

def get_available_models(api_base="http://127.0.0.1:8000/v1"):
    import urllib.request
    base = api_base.rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/models", headers={"User-Agent": "smolagent-client"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["id"] for m in data.get("data", []) if "id" in m]
            if models:
                return models
    except Exception:
        pass
    # Strata returns data: [] from /v1/models while engine is unloaded; check /health
    root_url = base[:-3] if base.endswith("/v1") else base
    try:
        req = urllib.request.Request(f"{root_url}/health", headers={"User-Agent": "smolagent-client"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            if health.get("service") == "strata" and health.get("model"):
                return [health["model"]]
    except Exception:
        pass
    return []

# Context window == the Strata KV cache size; discovered live from the running
# server (env var is only a fallback / test override). Not an independent constant.
CONTEXT_WINDOW = int(os.environ.get("SMOLAGENT_CONTEXT_WINDOW") or 65536)
HANDOFF_THRESHOLD_OVERRIDE = os.environ.get("SMOLAGENT_HANDOFF_TOKENS")

def get_context_window(api_base=None) -> int:
    """Return the live KV-cache / context size reported by the running server."""
    global CONTEXT_WINDOW
    base = (api_base or os.environ.get("SMOLAGENT_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://127.0.0.1:8080/v1").rstrip("/")
    try:
        root_url = base[:-3] if base.endswith("/v1") else base
        req = urllib.request.Request(f"{root_url}/health",
                                     headers={"User-Agent": "smolagent-client"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            hc = json.loads(resp.read().decode("utf-8"))
        ctx = int(hc.get("max_context") or 0)
        if ctx > 0:
            CONTEXT_WINDOW = ctx
            return ctx
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"{base}/models",
                                     headers={"User-Agent": "smolagent-client"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("data", []):
            for k in ("context_length", "max_context_length", "max_model_len"):
                v = m.get(k)
                if isinstance(v, int) and v > 0:
                    CONTEXT_WINDOW = v
                    return v
    except Exception:
        pass
    return CONTEXT_WINDOW


def get_handoff_threshold(api_base=None) -> int:
    """Handoff threshold = 90% of the ACTUAL context window (KV cache size)."""
    if HANDOFF_THRESHOLD_OVERRIDE:
        return int(HANDOFF_THRESHOLD_OVERRIDE)
    return int(get_context_window(api_base) * 0.9)
HANDOFF_FILE = os.path.expanduser("~/handoff.txt")
HANDOFF_LOG = os.path.expanduser("~/handoff_agent.log")
HANDOFF_DETACHED = os.environ.get("SMOLAGENT_HANDOFF_DETACHED", "0").lower() in ("1", "true", "yes")

# --- Handoff token budget: the fresh chat seeded from a handoff receives only
# --- the most recent HANDOFF_SEED_TOKENS (default 20k) of handoff.txt content.
# --- Token counting uses the REAL Strata tokenizer when available (exact),
# --- falls back to tiktoken, then to a chars-per-token heuristic.
HANDOFF_SEED_TOKENS = int(os.environ.get("SMOLAGENT_HANDOFF_SEED_TOKENS") or 20000)

_TOK_STATE = {"tok": None, "tried": False}


def _get_tokenizer():
    """Load the newest Strata tokenizer-hf/tokenizer.json (HF tokenizers format)."""
    if _TOK_STATE["tried"]:
        return _TOK_STATE["tok"]
    _TOK_STATE["tried"] = True
    import glob as _glob
    cands = sorted(
        _glob.glob(os.path.expanduser("~/.local/share/strata/**/tokenizer-hf/tokenizer.json"),
                   recursive=True)
        + _glob.glob(os.path.expanduser("~/.local/share/strata/**/tokenizer/tokenizer.json"),
                     recursive=True),
        key=os.path.getmtime, reverse=True)
    for p in cands:
        try:
            from tokenizers import Tokenizer
            _TOK_STATE["tok"] = Tokenizer.from_file(p)
            return _TOK_STATE["tok"]
        except Exception:
            continue
    return None


def count_tokens(text: str) -> int:
    """Estimate token count of text: real Strata tokenizer first (exact),
    then tiktoken, then a chars/3 heuristic as last resort."""
    if not text:
        return 0
    tok = _get_tokenizer()
    if tok is not None:
        try:
            return len(tok.encode(text, add_special_tokens=False).ids)
        except Exception:
            pass
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return len(enc.encode(text))
    except Exception:
        pass
    return len(text) // 3


def truncate_to_recent_tokens(text: str, max_tokens: int) -> str:
    """Keep only the MOST RECENT max_tokens worth of `text` (the tail), so a
    fresh chat seeded from a handoff never receives more than the budget.
    The head essence (everything before the first '## A.' block: header +
    the section-0 user-message register) is ALWAYS preserved, so truncation
    never costs the fresh session the user's own words; if the head essence
    alone exceeds the budget it is kept verbatim and the body dropped. Cuts
    on a '## ' block boundary when cheap; an elision header (counted in the
    budget) marks the cut. The full text remains on disk at ~/handoff.txt."""
    n = count_tokens(text)
    if n <= max_tokens:
        return text

    # Head essence: everything before the first "## A." block. build_roster
    # caps section 0 at ~24k chars (~6k tokens), well under the default seed
    # budget; the head-wins early exit below covers the rest.
    marker = "\n## A."
    idx = text.find(marker)
    head = text[:idx] if idx > 0 else ""
    head_tokens = count_tokens(head)
    body = text[idx + 1:] if idx > 0 else text
    body_budget = max(0, max_tokens - head_tokens)

    def make_header(elided: int) -> str:
        return (
            f"[handoff seed: oldest ~{elided} tokens elided; the fresh session is "
            f"seeded with the head essence plus the most recent ~{body_budget} "
            f"tokens of ~/handoff.txt. Full untruncated roster: {HANDOFF_FILE} "
            f"and ~/handoff_backups/]"
        )

    sep = "\n" if head else ""
    # Head-wins contract: if the head essence ALONE exceeds the budget, keep
    # it verbatim and drop the body outright -- no binary search, no char
    # grinding (the old tail-only loop was O(len(kept)) re-tokenizations).
    if head_tokens + count_tokens(make_header(n)) >= max_tokens:
        return head + sep + make_header(n - head_tokens)

    # Worst-case header overhead (largest elided value) so the binary search
    # always leaves room for the real header too.
    overhead = count_tokens(make_header(n))
    lo, hi = 0, len(body)          # suffix = body[lo:]
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if count_tokens(body[mid:]) + overhead <= body_budget:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    start = best
    # Prefer a '## ' block boundary right after the cut, but only when the
    # snap-forward is cheap (<2% of the text) -- never shave a huge chunk.
    nxt = body.find("\n## ", start)
    if nxt != -1 and (nxt + 1 - start) * 4 < max(2000, len(body) * 0.02):
        start = nxt + 1
    kept = body[start:]
    kept_tokens = count_tokens(kept)
    header = make_header(n - head_tokens - kept_tokens)
    # If head + header + kept still slightly exceeds the budget (tokenizer
    # non-additivity), binary-search a further LEADING trim of kept.
    while head_tokens + count_tokens(header) + count_tokens(kept) > max_tokens:
        lo2, hi2 = 0, len(kept)
        best2 = 0
        while lo2 <= hi2:
            mid2 = (lo2 + hi2) // 2
            if count_tokens(kept[mid2:]) + count_tokens(header) + head_tokens <= max_tokens:
                best2 = mid2
                hi2 = mid2 - 1
            else:
                lo2 = mid2 + 1
        if best2 == 0:
            break
        kept = kept[best2:]
        header = make_header(n - head_tokens - count_tokens(kept))
    # Account for the "\n" separators too (tokenizers are not additive; the
    # separators can cost extra tokens and push the result 1 over budget).
    # The head-wins case already returned above, so this only trims kept by
    # a token or two at worst.
    while count_tokens(head + sep + header + "\n" + kept) > max_tokens and kept:
        keep_chars = max(1, int(len(kept) * 0.99))
        cand = kept[:keep_chars]
        if count_tokens(head + sep + header + "\n" + cand) <= max_tokens:
            kept = cand
            break
        kept = kept[:-1]
        header = make_header(n - head_tokens - count_tokens(kept))
    return head + sep + (header + "\n" + kept if kept else header)


def _msg_text(m) -> str:
    c = getattr(m, "content", "")
    if isinstance(c, list):
        parts = []
        for part in c:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        c = " ".join(parts)
    return str(c)


def is_ctx_overflow_error(e) -> bool:
    """True if the exception is a Strata/server context-window overflow.

    Covers every phrasing variant seen in the wild:
      - "request exceeds the context window: prompt (N tokens) leaves no room"
      - "maximum context length" / "context length exceeded"
    Matching on the TEXT is deliberate: the error arrives variously as a raw
    API exception, wrapped in AgentGenerationError, or embedded in a string,
    so isinstance checks alone miss it (the "sometimes works, sometimes not").
    """
    if e is None:
        return False
    low = str(e).lower()
    if ("exceeds the context window" in low
            or "leaves no room" in low
            or "context length" in low
            or "too many tokens" in low):
        return True
    if _AgentGenerationError is not None and isinstance(e, _AgentGenerationError):
        return ("exceeds the context window" in low or "context length" in low
                or "leaves no room" in low)
    return False


def _ctx_tokens(agent) -> int:
    """Estimate current conversation context size in tokens (system prompt
    included). Uses the REAL Strata tokenizer via count_tokens when available
    and falls back to a conservative chars/3 estimate. The old len//4
    heuristic under-counted box-drawing/XML-heavy rosters badly, so the 90%
    threshold fired late and a request 400'd mid-step."""
    try:
        msgs = agent.write_memory_to_messages()
    except Exception:
        try:
            msgs = agent.memory.messages
        except Exception:
            return 0
    total = 0
    for m in msgs:
        t = _msg_text(m)
        try:
            total += count_tokens(t) + 8
        except Exception:
            total += len(t) // 3 + 8
    return total


# --- Consolidated post-step summaries --------------------------------------
# smolagents' Monitor.update_metrics prints "[Step N: Duration ... | Input
# tokens ... | Output tokens ...]" via AgentLogger AFTER the whole turn (it is
# a registered ActionStep callback, so it lands after "Calling tool" /
# observation UI output). Here we suppress that default line and emit one
# consolidated post-step summary (duration + token usage + this step's LLM
# prefill/decode TPS) right after the step completes -- before the next
# "Calling tool" section -- through a dedicated post-step callback.
_POST_STEP_SUMMARY = os.environ.get("SMOLAGENT_STEP_SUMMARY", "1").lower() not in ("0", "false", "no")
_monitor_patched = False

# Tool-execution timing log (T7): one (monotonic ts, tool name, seconds) entry
# per execute_tool_call; the post-step summary sums entries recorded since the
# previous summary line, so each step gets its own tool wall-time.
_TOOL_CALL_LOG: list = []
_last_post_ts: list = [0.0]

# T3: last agent output block (for Alt+Shift+C clipboard copy) and the
# cross-session prompt history file (up/down recall + Ctrl+R search).
_LAST_OUTPUT: list = [""]
_HISTORY_FILE = os.path.expanduser("~/.smolagent_history")


def _copy_to_clipboard(text: str) -> bool:
    """Copy text to the system clipboard: xclip/xsel/wl-copy/pbcopy, else OSC 52."""
    for cmd in (
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
        ["wl-copy"],
        ["pbcopy"],
    ):
        try:
            p = subprocess.run(
                cmd, input=text.encode("utf-8"), timeout=5,
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if p.returncode == 0:
                return True
        except (OSError, subprocess.TimeoutExpired):
            continue
    try:  # OSC 52 fallback (works over SSH/tmux in many terminals)
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        with open("/dev/tty", "w") as tty:
            tty.write(f"\033]52;c;{b64}\a")
            tty.flush()
        return True
    except OSError:
        return False


def _patch_step_summary(agent) -> None:
    """Install the consolidated post-step summary; register once per agent."""
    global _monitor_patched
    if _monitor_patched or not _POST_STEP_SUMMARY:
        return
    monitor = getattr(agent, "monitor", None)
    if monitor is None:
        return

    class _ConsolidatedMonitorLogger:
        """Wraps the agent logger: swallows the default Monitor step line
        (identified by its "[Step N: Duration" text) and forwards everything
        else unchanged."""
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def log(self, *args, level=1, **kwargs):
            for a in args:
                txt = str(getattr(a, "plain", a)) if not isinstance(a, str) else a
                if "[Step " in txt and "Duration" in txt:
                    return  # suppressed; consolidated summary below replaces it
            self._inner.log(*args, level=level, **kwargs)

    try:
        monitor.logger = _ConsolidatedMonitorLogger(monitor.logger)
    except Exception:
        return

    # Time every tool execution (T7): instance-attribute wrapper shadows the
    # class method; process_single_tool_call invokes it via
    # self.execute_tool_call(...), so the shadow takes effect.
    try:
        if not getattr(agent, "_tool_time_wrapped", False):
            _orig_exec = agent.execute_tool_call

            def _timed_exec(tool_name, arguments, *a, **kw):
                t0 = time.perf_counter()
                try:
                    return _orig_exec(tool_name, arguments, *a, **kw)
                finally:
                    _dsec = time.perf_counter() - t0
                    _TOOL_CALL_LOG.append((time.monotonic(), str(tool_name), _dsec))
                    if VERBOSE_LOG:
                        _verbose_event("tool", name=str(tool_name), dur_s=round(_dsec, 3))

            agent.execute_tool_call = _timed_exec
            agent._tool_time_wrapped = True
    except Exception:
        pass

    def _post_step_summary(memory_step, **kwargs) -> None:
        try:
            dur = None
            t = getattr(memory_step, "timing", None)
            if t is not None:
                dur = getattr(t, "duration", None)
            tu = getattr(memory_step, "token_usage", None)
            in_tok = getattr(tu, "input_tokens", None)
            out_tok = getattr(tu, "output_tokens", None)
            # per-step LLM TPS + think wall-time from the model's own perf
            # bookkeeping (stashed by the streaming generate() path).
            tps = ""
            think_s = None
            model = agent.model if agent else None
            last = getattr(model, "_llm_last_step_perf", None) if model else None
            if isinstance(last, dict):
                p = last.get("p_rate")
                g = last.get("g_rate")
                p_txt = f"{p:.1f}" if p else ("100% cache" if last.get("cache_n") else "-")
                g_txt = f"{g:.1f}" if g else "-"
                cache_note = f" +{last['cache_n']:,}cached" if last.get("cache_n") else ""
                tps = f" | LLM prefill {p_txt} tok/s{cache_note} / decode {g_txt} tok/s"
                if last.get("llm_s"):
                    try:
                        think_s = float(last["llm_s"])
                    except Exception:
                        pass
            # tool-execution wall time since the previous post-step line
            tool_s = 0.0
            tool_names = []
            try:
                cut = _last_post_ts[0]
                for ts, name, dsec in _TOOL_CALL_LOG:
                    if ts > cut:
                        tool_s += dsec
                        if name not in tool_names:
                            tool_names.append(name)
                _last_post_ts[0] = time.monotonic()
            except Exception:
                pass
            # context usage against the KV-cache window (T2b)
            ctx_txt = ""
            try:
                n = _ctx_tokens(agent)
                w = get_context_window()
                if w > 0:
                    pct = int(round(100.0 * n / w))
                    ctx_txt = " | ctx {:,}/{:,} ({}%)".format(n, w, pct)
            except Exception:
                pass
            step_no = len(getattr(monitor, "step_durations", []))
            parts = [f"Step {step_no}"]
            if dur is not None:
                if think_s is not None:
                    tl = f"LLM think {think_s:.2f}s"
                    if tool_s > 0:
                        tn = f"tools {tool_s:.2f}s ({','.join(tool_names)})"
                        parts.append(f"Duration {dur:.2f}s ({tl}, {tn})")
                    else:
                        parts.append(f"Duration {dur:.2f}s ({tl})")
                else:
                    parts.append(f"Duration {dur:.2f}s")
            if in_tok is not None and out_tok is not None:
                parts.append(f"tokens {in_tok:,} in / {out_tok:,} out")
            line = " | ".join(parts) + tps + ctx_txt
            sys.stdout.write(f"\033[2m\U0001F4CA [post-step] {line}\033[0m\n")
            sys.stdout.flush()
        except Exception:
            pass

    try:
        agent.step_callbacks.register(_ActionStepCls, _post_step_summary)
        _monitor_patched = True
    except Exception:
        pass


try:
    from smolagents.memory import ActionStep as _ActionStepCls
except Exception:
    _ActionStepCls = None


def session_status(agent, prefix="📈") -> None:
    """One consolidated session status line: session-avg LLM rates (tok/s)
    and live context usage against the KV-cache window. Printed after every
    turn so perf/context numbers always live in a single, predictable place
    instead of being scattered across exit paths."""
    parts = []
    model = getattr(agent, "model", None)
    tot = getattr(model, "_llm_perf_totals", None) if model else None
    if tot and tot.get("reqs", 0) > 0:
        ap = f"{tot['prompt_n'] / tot['prompt_s']:.1f}" if tot["prompt_s"] > 0 else "-"
        ad = f"{tot['gen_n'] / tot['gen_s']:.1f}" if tot["gen_s"] > 0 else "-"
        parts.append(f"llm avg prefill/decode {ap}/{ad} tok/s ({tot['reqs']} reqs)")
    try:
        n = _ctx_tokens(agent)
        w = get_context_window()
        if w > 0:
            parts.append(f"context {n:,}/{w:,} tok ({100.0 * n / w:.1f}%)")
    except Exception:
        pass
    if parts:
        sys.stdout.write(f"\033[2m{prefix} {' | '.join(parts)}\033[0m\n")
        sys.stdout.flush()


def _extract_calls(m):
    """Extract tool calls recorded on a message/step, in a compact need-to-know form."""
    out = []
    for attr in ("tool_calls", "steps"):
        v = getattr(m, attr, None)
        if not v:
            continue
    try:
        tc = getattr(m, "tool_calls", None) or []
    except Exception:
        tc = []
    for c in tc:
        try:
            if isinstance(c, dict):
                name = c.get("function", {}).get("name") or c.get("name", "?")
                args_s = str(c.get("function", {}).get("arguments", c.get("arguments", "")))
            else:
                name = getattr(c, "name", "?")
                args_s = str(getattr(c, "arguments", getattr(c, "input", "")))
        except Exception:
            name, args_s = "?", "?"
        out.append(f"{name}({args_s[:220]})")
    return out


def _extract_step_meta(step) -> dict:
    """Pull name/arguments/observations/error metadata off a memory step."""
    meta = {}
    for attr in ("name", "output", "observations", "error", "timing",
                 "token_usage", "model_step_messages", "tool_calls",
                 "observations", "code", "facts"):
        try:
            v = getattr(step, attr, None)
        except Exception:
            v = None
        if v is None or v == "" or v == [] or v == {}:
            continue
        if attr == "timing":
            d = getattr(v, "as_dict", None)
            v = d() if callable(d) else str(v)
            if isinstance(v, dict):
                v = {k: (round(float(x), 2) if isinstance(x, (int, float)) else x)
                     for k, x in v.items()}
        if attr == "token_usage":
            v = {"input": getattr(v, "input_tokens", None),
                 "output": getattr(v, "output_tokens", None)}
            v = {k: x for k, x in v.items() if x}
            if not v:
                continue
        if attr == "model_step_messages":
            try:
                msgs = []
                for cm in v:
                    role = getattr(cm, "role", "?")
                    msgs.append(f"{role}: {_msg_text(cm).strip()[:400]}")
                v = msgs
            except Exception:
                v = str(v)[:400]
        meta[attr] = v
    return meta


def _fmt_block(label: str, content: str, meta: dict, indent: str = "  ") -> str:
    """Format one message/step as a detailed but compact roster block."""
    lines = [f"{indent}## {label}"]
    content = content.strip()
    if content:
        clines = content.splitlines()
        if len(clines) <= 24 and sum(len(l) for l in clines) <= 1600:
            lines.append(f"{indent}> {content}")
        else:
            keep = []
            total = 0
            for l in clines:
                if total + len(l) > 1400:
                    keep.append("... [truncated]")
                    break
                keep.append(l)
                total += len(l)
            lines.append(f"{indent}> " + "\n".join(keep[:24]))
    for k, v in meta.items():
        v_str = json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else str(v)
        if len(v_str) > 700:
            v_str = v_str[:700] + " ...[truncated]"
        lines.append(f"{indent}- {k}: {v_str}")
    return "\n".join(lines)


def build_roster(agent) -> str:
    """Build the full-knowledge handoff roster: every substantive message and
    step with its need-to-know metadata (tool calls, observations, timings,
    errors), plus a done/pending register and instructions."""
    lines = [
        "# Handoff — conversation continuation (full session knowledge)",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} at ~90% of the "
        f"{get_context_window()} token context window.",
        "",
        "This file carries the essential session knowledge: the task, all user",
        "instructions/requirements, verified results with technical details",
        "(commands, configs, file paths, values), tool-call/observation register,",
        "and the done/pending work plan with need-to-know metadata.",
        "",
    ]

    # --- Register of messages and steps ---
    try:
        steps = list(getattr(agent.memory, "steps", []) or [])
    except Exception:
        steps = []
    try:
        try:
            msgs = agent.write_memory_to_messages()
        except Exception:
            msgs = agent.memory.messages
    except Exception:
        msgs = []

    # Map step-level metadata onto the roster by index where possible.
    step_meta = []
    for s in steps:
        try:
            step_meta.append(_extract_step_meta(s))
        except Exception:
            step_meta.append({})

    user_directives = []
    tool_results = []
    done_items = []
    pending_items = []

    lines.append("## A. Message & step register (chronological)")
    lines.append("")
    n = len(msgs)
    for i, m in enumerate(msgs):
        role = str(getattr(m, "role", "?"))
        content = _msg_text(m).strip()
        meta = step_meta[i] if i < len(step_meta) else {}
        calls = _extract_calls(m)
        if calls:
            meta = dict(meta)
            meta["tool_calls"] = calls
        label = f"[{i}] {role}"
        step_type = getattr(m, "step_type", None)
        if step_type:
            label += f" ({step_type})"
        block = _fmt_block(label, content, meta)
        lines.append(block)
        lines.append("")
        if role == "user" and content:
            user_directives.append(content)
        elif role == "assistant" or role == "tool_call":
            if calls:
                tool_results.extend(calls)

    # Also dump steps that have no matching message (defensive).
    for j, s in enumerate(steps):
        if j >= n:
            try:
                lines.append(_fmt_block(f"[step {j}] {type(s).__name__}", "", step_meta[j]))
                lines.append("")
            except Exception:
                pass

    # --- 0. User messages, in order, truncated (the head essence). Placed
    # before "## A." so truncate_to_recent_tokens always preserves it: the
    # fresh session never loses the user's own words even on a huge roster.
    sec0 = [
        "## 0. Session user messages (in order — the essence of this handoff)",
        "",
        "(Truncated to 600 chars each; capped at ~24k chars keeping the newest --",
        "earlier omitted ones stay verbatim in section B and on disk. This block",
        "survives seed truncation, so the fresh session always sees the latest",
        "user instructions, in order.)",
        "",
    ]
    # Keep the NEWEST directives that fit the cap: for continuation the most
    # recent instructions matter most; the earliest ones stay verbatim in
    # section B and on disk.
    _SEC0_CAP = 24000
    kept_dirs, total = [], 0
    for k, u in reversed(list(enumerate(user_directives, 1))):
        t = u if len(u) <= 600 else u[:600].rstrip() + " …[truncated]"
        total += len(t)
        if total > _SEC0_CAP and kept_dirs:
            break
        kept_dirs.append((k, t))
    kept_dirs.reverse()
    dropped = len(user_directives) - len(kept_dirs)
    if dropped:
        sec0.append(f"… ({dropped} earlier user message(s) omitted; full register in section B, on disk)")
        sec0.append("")
    for k, t in kept_dirs:
        sec0.append(f"[{k}] {t}")
        sec0.append("")
    try:
        pos = lines.index("## A. Message & step register (chronological)")
    except ValueError:
        pos = len(lines)
    lines[pos:pos] = sec0

    # --- Fallbacks if memory was already dropped ---
    if n == 0:
        try:
            lines.append("## A0. Prior roster (memory already dropped; this is the last surviving knowledge)")
            if os.path.exists(HANDOFF_FILE):
                with open(HANDOFF_FILE, encoding="utf-8") as f:
                    lines.append(f.read())
        except Exception:
            pass

    # --- B. User directives verbatim (requirements register) ---
    if user_directives:
        lines.append("## B. User directives (verbatim — the requirements)")
        lines.append("")
        for u in user_directives:
            lines.append("> " + u.replace("\n", "\n> "))
        lines.append("")

    # --- C. Done / pending register ---
    lines.append("## C. Done / pending register")
    lines.append("")
    lines.append("### Done (verified)")
    lines.append("- [x] (auto-derived below; reconcile with section A evidence)")
    lines.append("")
    lines.append("### Pending / next steps")
    lines.append("- [ ] (resume unfinished parts of the plan; verify each result)")
    lines.append("")

    # --- D. Instructions ---
    lines.append("## Instructions")
    lines.append("1. This handoff contains the essential session knowledge, NOT just")
    lines.append("   a context summary. Sections B and C are the authoritative")
    lines.append("   done/pending register with need-to-know metadata.")
    lines.append("2. Resume the unfinished parts of the plan inline; verify results")
    lines.append("   against section A evidence before marking anything done.")
    lines.append("3. Keep handoff.txt updated on every subsequent compaction.")
    lines.append("")
    return "\n".join(lines) + "\n"


def write_handoff(agent) -> str:
    roster = build_roster(agent)
    with open(HANDOFF_FILE, "w", encoding="utf-8") as f:
        f.write(roster)
    return HANDOFF_FILE


def maybe_handoff(agent, console=None) -> bool:
    """If context is near-full: write handoff.txt, drop dialogue history, and
    seamlessly infuse the compacted roster back into THIS session so the
    conversation continues inline (no detached process)."""
    threshold = get_handoff_threshold()
    est = _ctx_tokens(agent)
    if est < threshold:
        return False
    roster = write_handoff(agent)
    # Drop context in the current session; keep the system prompt.
    try:
        agent.memory.steps = []
    except Exception:
        pass
    # The re-infused roster is capped at HANDOFF_SEED_TOKENS (default 20k,
    # real-tokenizer measured) of the MOST RECENT handoff content so the
    # re-seeded session still has plenty of KV-cache headroom. The full
    # untruncated roster remains on disk at HANDOFF_FILE.
    try:
        roster = truncate_to_recent_tokens(roster, HANDOFF_SEED_TOKENS)
    except Exception:
        pass
    # Seamless inline infusion: re-seed memory with the compacted roster as a
    # TaskStep so the very next turn already carries the work-plan context.
    try:
        from smolagents.memory import TaskStep, Timing
        agent.memory.steps.append(TaskStep(
            task=(
                "[Context handoff] The previous context window reached "
                f"~{threshold} tokens (90% of the {get_context_window()} kv-cache context) "
                f"and was compacted. The full roster was "
                f"saved to {HANDOFF_FILE}. Continue the work inline from this roster "
                f"(most recent content only):"
                "\n\n" + roster
            ),
        ))
    except Exception:
        try:
            from smolagents import ChatMessage
            agent.memory.messages.append(ChatMessage(role="user", content=roster))
        except Exception:
            pass
    # Optional observer session (off by default).
    if HANDOFF_DETACHED:
        try:
            with open(HANDOFF_LOG, "a") as logf:
                subprocess.Popen(
                    [os.path.expanduser("~/agent.sh"), "the task is in ~/handoff.txt"],
                    stdin=subprocess.DEVNULL,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except Exception as e:
            if console:
                console.print(f"[yellow]Handoff spawn failed: {e}[/yellow]")
    if console:
        console.print(
            f"[bold yellow]\u21aa Inline handoff (est. {est}+ tokens): wrote {HANDOFF_FILE}, "
            f"dropped dialogue history, and re-infused the compacted roster into this "
            f"session\u2014continue normally, the work plan carries over.\u21a9[/bold yellow]"
        )
    else:
        print(f"\n\u21aa Inline handoff: wrote {HANDOFF_FILE}; context compacted and re-infused.\n")
    return True


def handoff_to_fresh_session(agent, console=None) -> None:
    """After a 2-minute grace timeout: drop the accumulated chat session
    context entirely and send the aggregated handoff content as the first
    message of a brand-new agent.run() -- i.e. start fresh instead of
    looping old messages back into the model."""
    roster = write_handoff(agent)
    # Drop the accumulated chat session context; keep the system prompt.
    try:
        agent.memory.steps = []
    except Exception:
        pass
    # Fresh-session seed budget: the new chat receives ONLY the most recent
    # HANDOFF_SEED_TOKENS (default 20k, measured with the real Strata
    # tokenizer) of the handoff content -- never the full roster. This keeps
    # the fresh run far inside the KV-cache window (the old full-roster seed
    # plus the new dialogue overflowed 40960 and 400'd with "requests are
    # never truncated"). The complete untruncated roster stays on disk at
    # ~/handoff.txt (and in ~/handoff_backups/).
    try:
        with open(HANDOFF_FILE, encoding="utf-8") as _f:
            _full = _f.read()
        _budget = HANDOFF_SEED_TOKENS
        _ctx = get_context_window()
        _sys_tokens = count_tokens(getattr(agent, "system_prompt", "") or "") + 256
        _hard_cap = max(_ctx - _sys_tokens - 4096, 1024)  # leave room for the new dialogue
        _budget = min(_budget, _hard_cap)
        _tok_n = count_tokens(_full)
        if _tok_n > _budget:
            roster = truncate_to_recent_tokens(_full, _budget)
        else:
            roster = _full
        print(f"[handoff] seeded fresh session with {count_tokens(roster)} of "
              f"{_tok_n} handoff tokens (budget {_budget}, window {_ctx}).")
    except Exception:
        pass
    msg = console.print if console else (lambda s: print(s))
    if console:
        msg("\n[bold yellow]\u21aa Starting fresh session with handoff summary as first message.\u21a9[/bold yellow]")
    else:
        msg("\n\u21aa Starting fresh session with handoff summary as first message.\n")
    first = (
        "This is a fresh session. The previous context window reached 90% of the "
        "KV-cache context and timed out; its conversation was "
        "dropped and aggregated into this message. Continue the work plan below:\n\n"
        + roster
    )
    # Retry loop: if the freshly seeded run STILL overflows (the real
    # tokenizer counted far more than the chars/3 heuristic assumed, or the
    # roster tail itself is dense box-drawing text), halve the seed budget,
    # truncate, and retry instead of failing once and dropping everything.
    _attempt = 0
    _cur_roster = roster
    while True:
        _attempt += 1
        try:
            response = agent.run(first if _attempt == 1 else
                ("This is a fresh session (retry %d with a smaller seed budget "
                 "after a context overflow). Continue the work plan below:\n\n"
                 % _attempt) + _cur_roster,
                reset=True)
            print(response)
            session_status(agent)
            break
        except KeyboardInterrupt:
            msg("[yellow]Fresh handoff run cancelled (Ctrl+C).[/yellow]")
            break
        except Exception as e:
            if is_ctx_overflow_error(e) and _attempt < 4:
                _budget = max(4096, count_tokens(_cur_roster) // 2)
                try:
                    _cur_roster = truncate_to_recent_tokens(roster, _budget)
                    first = _cur_roster
                except Exception:
                    first = roster[: len(roster) // 2]
                msg(f"[yellow]Fresh handoff run overflowed again; retrying with "
                    f"a smaller seed ({_budget} tokens).[/yellow]")
                continue
            msg(f"[bold red]Handoff run failed: {e}[/bold red]" if console else f"Handoff run failed: {e}")
            break


HANDOFF_BEEP = os.environ.get("SMOLAGENT_HANDOFF_BEEP", "1").lower() not in ("0", "false", "no")


def _beep(pattern=None) -> None:
    """Audible signal via the PC system beeper -- QUIET / AMBIENT level by
    default so it does not startle a sleeping or busy user. Tries paplay at
    low volume, then ffplay, then a single soft terminal bell. Never raises."""
    if not HANDOFF_BEEP:
        return
    vol = os.environ.get("SMOLAGENT_BEEP_VOLUME", "16384")  # ~25% (0..65536)
    sound = "/usr/share/sounds/freedesktop/stereo/complete.oga"
    for cmd in (
        ["paplay", f"--volume={vol}", sound],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
         "-volume", "25", sound],
        ["pw-play", "--volume=25%", sound],
    ):
        try:
            if subprocess.run(
                [c for c in cmd[:1] if c] and [cmd[0]] + cmd[1:],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
            ).returncode == 0:
                break
        except Exception:
            continue
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass


# Soft ambient chime (one gentle low tone) for the handoff-start countdown.
def _beep_soft_ambient() -> None:
    """A single, very soft low-pitched tone -- background-ambient level."""
    if not HANDOFF_BEEP:
        return
    vol = os.environ.get("SMOLAGENT_BEEP_VOLUME", "16384")
    snd = "/usr/share/sounds/freedesktop/stereo/bell.oga"
    try:
        subprocess.Popen(
            ["paplay", f"--volume={vol}", snd],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
    except Exception:
        try:
            sys.stdout.write("\a")
            sys.stdout.flush()
        except Exception:
            pass


def _beep_timer_start(timeout_s: float) -> None:
    """ONE soft ambient tone that the handoff countdown has begun (no triple
    beep -- ambient level only, gentle enough for a sleeping/absent user)."""
    _beep_soft_ambient()


def _beep_timer_done() -> None:
    """ONE soft ambient tone that the automatic handoff has fired."""
    _beep_soft_ambient()


def run_with_handoff(agent, run_fn, console=None) -> None:
    """Wrap agent.run(user_input): if the context is >=90% of the live KV-cache
    window, do NOT loop the messages back into the strata model. Instead wait
    two minutes; if the user proceeds (or any input arrives) continue inline,
    and on automatic timeout drop the accumulated context and start a fresh
    session seeded with the aggregated handoff content as its first message."""
    threshold = get_handoff_threshold()
    est = _ctx_tokens(agent)
    if est < threshold:
        run_fn()
        return
    if console:
        console.print(
            f"\n[bold yellow]\u21aa Context at ~{est} tokens \u2265 90% of live KV-cache window "
            f"({get_context_window()}). Handoff in 2 minutes unless you provide input "
            f"to continue.[/bold yellow]"
        )
    else:
        print(f"\n\u21aa Context at ~{est} tokens \u2265 90% of KV-cache window "
              f"({get_context_window()}). Handoff in 2 minutes unless input arrives.\n")
    timeout_s = float(os.environ.get("SMOLAGENT_HANDOFF_TIMEOUT_S") or 120.0)
    # Audible signal: handoff timer started -- evaluate the intermediate
    # system state now if you want the old context preserved.
    _beep_timer_start(timeout_s)
    import select as _select
    start = time.monotonic()
    deadline = start + timeout_s
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        try:
            r, _, _ = _select.select([sys.stdin], [], [], min(remaining, 1.0))
            if r:
                # Peek: a line is pending -> user is proceeding, keep the
                # inline session going without dropping context.
                if sys.stdin.readline():
                    if console:
                        console.print("[dim]User input detected; continuing inline session.[/dim]")
                    return
        except Exception:
            time.sleep(1.0)
    mins = timeout_s / 60.0
    label = "two minutes" if abs(mins - 2.0) < 0.01 else f"{mins:g} minutes"
    if console:
        console.print(f"[bold yellow]\u23f2 {label} elapsed with no input \u2014 automatic handoff.\u23f1[/bold yellow]")
    else:
        print(f"\n\u23f2 {label} elapsed \u2014 automatic handoff.\n")
    _beep_timer_done()
    handoff_to_fresh_session(agent, console)


def main():
    default_api_base = (
        os.environ.get("SMOLAGENT_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
        or "http://127.0.0.1:8000/v1"
    ).rstrip("/")

    parser = argparse.ArgumentParser(description="Smolagent Runner")
    parser.add_argument("--api-base", help="OpenAI-compatible API base URL", default=default_api_base)
    parser.add_argument("-m", "--model", help="Model name (defaults to endpoint's active model)", default=None)
    parser.add_argument("-t", "--thinking", action="store_true", help="Enable thinking/reasoning mode")
    parser.add_argument("-f", "--file", help="Input text file path", default=None)
    parser.add_argument("-i", "--image", action="append", help="Input image path, folder, or URL (can be specified multiple times)", default=None)
    parser.add_argument("-l", "--list-models", action="store_true", help="List available models from running inference server")
    parser.add_argument("-n", "--non-interactive", action="store_true", help="Run once without keeping interactive session open")
    parser.add_argument("prompt", nargs="*", help="Prompt string")
    args = parser.parse_args()

    api_base = args.api_base.rstrip("/")
    os.environ["SMOLAGENT_API_BASE"] = api_base

    if args.list_models:
        models = get_available_models(api_base)
        if models:
            print(f"Available models from {api_base}:")
            for m in models:
                print(f"  - {m}")
        else:
            print("No models returned or inference server is unreachable at " + api_base)
        sys.exit(0)

    try:
        import readline
    except ImportError:
        pass

    full_prompt = " ".join(args.prompt).strip()
    if args.file and os.path.exists(args.file):
        with open(args.file, "r", encoding="utf-8") as f:
            file_text = f.read()
            full_prompt = (file_text + "\n" + full_prompt) if full_prompt else file_text

    # Load image(s) if provided
    loaded_images = []
    if args.image:
        from PIL import Image as PILImage
        from pathlib import Path
        for itarget in args.image:
            p = Path(os.path.expanduser(itarget))
            if p.is_dir():
                found = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")) + list(p.glob("*.jpeg")) + list(p.glob("*.webp")))
                for fpath in found:
                    try:
                        im = PILImage.open(fpath)
                        im.load()
                        loaded_images.append(im)
                    except Exception as e:
                        print(f"Warning: Could not load image {fpath}: {e}")
            elif p.is_file():
                try:
                    im = PILImage.open(p)
                    im.load()
                    loaded_images.append(im)
                except Exception as e:
                    print(f"Warning: Could not load image {p}: {e}")
            else:
                print(f"Warning: Image path '{itarget}' does not exist.")

    if not full_prompt and not loaded_images and not sys.stdin.isatty():
        print("Error: No prompt or image provided.")
        sys.exit(1)

    if not full_prompt and loaded_images:
        full_prompt = "Describe this image in detail and answer any visible questions."

    for k in ["all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"]:
        os.environ.pop(k, None)

    auth_token = get_auth_token()

    # Dynamic model resolution from configured OpenAI-compatible server
    avail = get_available_models(api_base)
    chosen_model = args.model or os.environ.get("MODEL")
    if not chosen_model:
        if args.thinking and "gemini-pro" in avail:
            chosen_model = "gemini-pro"
        elif "gemini-flash" in avail:
            chosen_model = "gemini-flash"
        elif avail:
            chosen_model = avail[0]
        elif os.environ.get("STRATA_MODEL"):
            chosen_model = os.environ["STRATA_MODEL"]
        else:
            chosen_model = "gemini-pro" if args.thinking else "gemini-flash"
    elif args.thinking and "gemini-pro" in avail and chosen_model != "gemini-pro":
        chosen_model = "gemini-pro"

    os.environ["MODEL"] = chosen_model
    model_kwargs = {}
    if args.thinking and chosen_model != "gemini-pro":
        model_kwargs["reasoning_effort"] = "high"

    model = ThinkingOpenAIServerModel(
        model_id=chosen_model,
        api_base=api_base,
        api_key=auth_token or "not-needed",
        **model_kwargs,
    )
    agent = ToolCallingAgent(
        tools=[quizmaster, execute_bash, bash_tool, agentic_browser_tool, handoff_tool, gemini_consult, vision_tool, web_search, web_fetch],
        model=model,
        max_steps=1500
    )
    global CURRENT_AGENT
    CURRENT_AGENT = agent
    _patch_step_summary(agent)  # consolidated post-step summaries
    _patch_cache_preserving_memory(agent)  # Strata KV-cache reuse across steps

    # Discover the live KV-cache / context window from the running server so
    # the 90% handoff threshold tracks the actual allocation, not a constant.
    ctx_window = get_context_window(api_base)
    Console().print(
        f"[dim]\U0001F9E0 model: {chosen_model} | context window: {ctx_window:,} tokens "
        f"(Strata KV-cache) | auto-handoff at ~{get_handoff_threshold():,} tokens (90%)[/dim]"
    )

    if full_prompt:
        def _run_first():
            response = agent.run(full_prompt, images=loaded_images or None, reset=False)
            print(response)
            _LAST_OUTPUT[0] = str(response)
            session_status(agent)
        run_with_handoff(agent, _run_first, console=None)

    auto_exit = args.non_interactive or (os.environ.get("SMOLAGENT_AUTO_EXIT", "0").lower() in ("1", "true", "yes"))
    if sys.stdin.isatty() and not auto_exit:
        console = Console()
        console.print("\n[bold green]💬 Conversation session active.[/bold green]")
        console.print("[dim]• Press Enter to send, or paste multiline text directly.[/dim]")
        console.print("[dim]• Press Alt+Enter / Esc+Enter for a new line, or end a line with '\\'.[/dim]")
        console.print("[dim]• Type '/image <path> <optional prompt>' to inspect images interactively.[/dim]")
        console.print("[dim]• Up/Down arrows and Ctrl+R recall/search previous prompts; Alt+Shift+C copies the last output.[/dim]")
        console.print("[dim]• Type 'exit', press Ctrl+D, or press Ctrl+C to quit.[/dim]\n")

        prompt_session = None
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.formatted_text import HTML
            from prompt_toolkit.key_binding import KeyBindings

            kb = KeyBindings()
            @kb.add("escape", "enter")
            def _(event):
                event.current_buffer.insert_text("\n")

            @kb.add("escape", "C")  # Alt+Shift+C: copy last output block
            def _copy_last_output(event):
                text = _LAST_OUTPUT[0]
                if text.strip():
                    ok = _copy_to_clipboard(text)
                    msg = "\U0001F4CB copied last output to clipboard" if ok else "clipboard unavailable"
                else:
                    msg = "no output block to copy yet"
                sys.stdout.write("\n\033[2m" + msg + "\033[0m")
                sys.stdout.flush()
                event.app.invalidate()

            from prompt_toolkit.history import FileHistory
            prompt_session = PromptSession(
                key_bindings=kb,
                history=FileHistory(_HISTORY_FILE),
            )
        except Exception:
            prompt_session = None

        def read_input() -> str:
            if prompt_session is not None:
                # prompt_toolkit has native bracketed paste support out of the box
                return prompt_session.prompt(HTML("<b><ansigreen>You:</ansigreen></b> ")).strip()

            # Robust fallback for terminal without prompt_toolkit
            sys.stdout.write("\033[1;32mYou:\033[0m ")
            sys.stdout.flush()
            sys.stdout.write("\033[?2004h")  # enable bracketed paste
            sys.stdout.flush()
            try:
                first = sys.stdin.readline()
                if not first:
                    raise EOFError()
                buf = [first]
                if "\033[200~" in first:
                    raw = first
                    while "\033[201~" not in raw:
                        nxt = sys.stdin.readline()
                        if not nxt:
                            break
                        raw += nxt
                    clean = raw.replace("\033[200~", "").replace("\033[201~", "")
                    return clean.strip()

                while buf[-1].rstrip().endswith("\\"):
                    buf[-1] = buf[-1].rstrip()[:-1] + "\n"
                    sys.stdout.write("\033[2m... \033[0m")
                    sys.stdout.flush()
                    nxt = sys.stdin.readline()
                    if not nxt:
                        break
                    buf.append(nxt)
                return "".join(buf).strip()
            finally:
                sys.stdout.write("\033[?2004l")  # disable bracketed paste
                sys.stdout.flush()

        while True:
            try:
                user_input = read_input()
            except EOFError:
                session_status(agent)
                console.print("\n[dim]Session closed (Ctrl+D).[/dim]")
                os._exit(0)
            except KeyboardInterrupt:
                session_status(agent)
                console.print("\n[dim]Session closed (Ctrl+C).[/dim]")
                os._exit(130)

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q", ":q"):
                session_status(agent)
                console.print("[dim]Session closed.[/dim]")
                os._exit(0)

            step_images = None
            if user_input.startswith(("/image ", "/img ")):
                from PIL import Image as PILImage
                from pathlib import Path
                tokens = user_input.split()[1:]
                found_images = []
                prompt_tokens = []
                parsing_images = True
                for tok in tokens:
                    if parsing_images:
                        p = Path(os.path.expanduser(tok))
                        if p.is_dir():
                            for f in sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")) + list(p.glob("*.jpeg")) + list(p.glob("*.webp"))):
                                try:
                                    im = PILImage.open(f)
                                    im.load()
                                    found_images.append(im)
                                except Exception:
                                    pass
                            continue
                        elif p.is_file():
                            try:
                                im = PILImage.open(p)
                                im.load()
                                found_images.append(im)
                                continue
                            except Exception:
                                pass
                    parsing_images = False
                    prompt_tokens.append(tok)

                if found_images:
                    step_images = found_images
                    user_input = " ".join(prompt_tokens).strip() or "Describe and compare these images in detail, answering any questions."
                else:
                    console.print(f"[bold red]No valid image files found in:[/bold red] {user_input}")
                    continue

            try:
                def _run_turn(ui=user_input, imgs=step_images):
                    response = agent.run(ui, images=imgs, reset=False)
                    print(response)
                    _LAST_OUTPUT[0] = str(response)
                    session_status(agent)
                run_with_handoff(agent, _run_turn, console=console)
            except KeyboardInterrupt:
                console.print("\n[yellow]Task cancelled by user (Ctrl+C). Ready for next query or type exit.[/yellow]")
            except Exception as e:
                console.print(f"\n[bold red]Error:[/bold red] {e}")
                # Context-overflow generation errors (HTTP 400 "request exceeds
                # the context window") are raised as AgentGenerationError OUTSIDE
                # the per-step try/except in smolagents, so they abort the whole
                # agent.run(). They are exactly what the handoff is for: compact
                # the context and start a fresh session seeded with the roster.
                is_ctx_overflow = (
                    is_ctx_overflow_error(e)
                    or (
                        _AgentGenerationError is not None
                        and isinstance(e, _AgentGenerationError)
                        and _ctx_tokens(agent) >= get_handoff_threshold()
                    )
                )
                if is_ctx_overflow:
                    console.print(
                        "[bold yellow]\u21aa Context-overflow detected \u2014 "
                        "handing off: roster saved, dialogue dropped, fresh "
                        "session starting with the compacted knowledge.\u21a9[/bold yellow]"
                    )
                    handoff_to_fresh_session(agent, console)
                else:
                    maybe_handoff(agent, console)


# ---------------------------------------------------------------------------
# Cache-preserving agent memory — Strata KV-cache reuse across steps (task.txt)
# ---------------------------------------------------------------------------
# The engine reuses a parked prefill only when the next rendered request starts
# with the parked sequence as an exact prefix. Stock smolagents breaks that:
# ActionStep.to_messages renders the assistant turn as plain text
# ("Calling tools:\n[...]") and the observation as USER text
# ("Observation:\n..."), and get_clean_message_list keeps only {role, content},
# dropping tool_calls / tool_call_id / reasoning_content. Every step then
# re-renders history in a shape no earlier request used -> cached=0.
# The patch restores the native shape: assistant turns carry reasoning_content
# + tool_calls, results are role=tool messages matched by tool_call_id, which
# the server template renders identically step over step (cache_exp2: native
# echo => cached=225; text variants => 0).


def _action_step_to_messages_native(self, summary_mode: bool = False):
    """ActionStep.to_messages with native tool-calling shape."""
    from smolagents.models import MessageRole

    messages = []
    out_msg = self.model_output_message
    if out_msg is not None:
        content = out_msg.content
        if isinstance(content, list):
            content = "\n".join(
                el.get("text", "")
                for el in content
                if isinstance(el, dict) and el.get("type") == "text"
            )
        msg = ChatMessage(role=MessageRole.ASSISTANT, content=content or "")
        if out_msg.tool_calls:
            msg.tool_calls = list(out_msg.tool_calls)
        reasoning = getattr(out_msg, "reasoning_content", None)
        if reasoning:
            msg.reasoning_content = reasoning
        messages.append(msg)
    elif self.model_output is not None and not summary_mode:
        text = (
            self.model_output.strip()
            if isinstance(self.model_output, str)
            else str(self.model_output)
        )
        messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=text))
    if self.observations_images:
        messages.append(
            ChatMessage(
                role=MessageRole.USER,
                content=[{"type": "image", **img} for img in self.observations_images],
            )
        )
    if self.tool_calls:
        obs = self.observations
        if self.error is not None:
            obs = (
                f"Call id: {self.tool_calls[0].id}\n"
                f"Error:\n{self.error}\n"
                "Now let's retry: take care not to repeat previous errors! "
                "If you have retried several times, try a completely different approach.\n"
            )
        obs = (obs or "").strip() or "(no output)"
        for tc in self.tool_calls:
            msg = ChatMessage(role=MessageRole.TOOL_RESPONSE, content=obs)
            msg.tool_call_id = tc.id  # dynamic: ChatMessage has no such field
            messages.append(msg)
    return messages


def _get_clean_message_list_native(
    message_list,
    role_conversions={},
    convert_images_to_image_urls=False,
    flatten_messages_as_text=False,
):
    """get_clean_message_list that also passes through tool_calls,
    tool_call_id and reasoning_content so replayed memory keeps the exact
    native shape the server template rendered for the parked request."""
    import copy

    from smolagents.models import ChatMessage, MessageRole
    from smolagents.utils import encode_image_base64, make_image_url

    output_message_list = []
    message_list = copy.deepcopy(message_list)
    for message in message_list:
        if isinstance(message, dict):
            message = ChatMessage.from_dict(message)
        role = message.role
        if role not in MessageRole.roles():
            raise ValueError(
                f"Incorrect role {role}, only {MessageRole.roles()} are supported for now."
            )
        if role in role_conversions:
            message.role = role_conversions[role]
        if isinstance(message.content, list):
            for element in message.content:
                if element.get("type") == "image":
                    if convert_images_to_image_urls:
                        element.update(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": make_image_url(
                                        encode_image_base64(element.pop("image"))
                                    )
                                },
                            }
                        )
                    else:
                        element["image"] = encode_image_base64(element["image"])
        tc_list = getattr(message, "tool_calls", None)
        tc_id = getattr(message, "tool_call_id", None)
        reasoning = getattr(message, "reasoning_content", None)
        if tc_list or tc_id:
            # Native assistant(tool_calls) / tool(result) turn: emit as-is.
            # Bypasses the same-role merge below (its assert requires list
            # content) so consecutive tool results each keep their own id.
            content = message.content
            if isinstance(content, list):
                content = "\n".join(
                    el.get("text", "")
                    for el in content
                    if isinstance(el, dict) and el.get("type") == "text"
                )
            entry = {"role": message.role, "content": content or None}
            if tc_list:
                entry["tool_calls"] = [
                    {
                        "id": t.id,
                        "type": getattr(t, "type", "function"),
                        "function": {
                            "name": t.function.name,
                            "arguments": (
                                json.dumps(t.function.arguments)
                                if isinstance(t.function.arguments, (dict, list))
                                else t.function.arguments
                            ),
                        },
                    }
                    for t in tc_list
                ]
            if tc_id:
                entry["tool_call_id"] = tc_id
            if reasoning:
                entry["reasoning_content"] = reasoning
            output_message_list.append(entry)
            continue
        if len(output_message_list) > 0 and message.role == output_message_list[-1]["role"]:
            assert isinstance(message.content, list), "Error: wrong content:" + str(message.content)
            if flatten_messages_as_text:
                output_message_list[-1]["content"] += "\n" + message.content[0]["text"]
            else:
                for el in message.content:
                    if el["type"] == "text" and output_message_list[-1]["content"][-1]["type"] == "text":
                        output_message_list[-1]["content"][-1]["text"] += "\n" + el["text"]
                    else:
                        output_message_list[-1]["content"].append(el)
        else:
            if flatten_messages_as_text:
                content = message.content[0]["text"]
            else:
                content = message.content
            output_message_list.append({"role": message.role, "content": content})
    return output_message_list


def _patch_cache_preserving_memory(agent) -> None:
    """Install the cache-preserving memory replay on a live agent."""
    import smolagents.memory as _mem
    import smolagents.models as _sm
    from smolagents.models import MessageRole

    _mem.ActionStep.to_messages = _action_step_to_messages_native
    _sm.get_clean_message_list = _get_clean_message_list_native
    agent.model.custom_role_conversions = {
        MessageRole.TOOL_CALL: "assistant",
        MessageRole.TOOL_RESPONSE: "tool",
    }


if __name__ == "__main__":
    main()
