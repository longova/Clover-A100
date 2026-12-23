"""Stateless chat adapter for the pinned Clover XML and thinking template."""

import copy
import json
import math
import re
import time
import uuid

from .checkpoint import NAME, REPO

FIELDS = {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "temperature",
    "top_p",
    "seed",
    "max_completion_tokens",
    "max_tokens",
    "n",
    "stream",
    "stop",
}


def history(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Provide a nonempty messages array")
    result = copy.deepcopy(messages)
    for turn, msg in enumerate(result):
        if not isinstance(msg, dict) or msg.get("role") not in (
            "system",
            "assistant",
            "user",
            "tool",
        ):
            raise ValueError(f"Invalid role at turn {turn}")
        content = msg.get("content")
        if isinstance(content, list):
            if not all(
                isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                for p in content
            ):
                raise ValueError("Only text parts are supported")
            content = "".join(p["text"] for p in content)
        if content is None and msg["role"] == "assistant":
            content = ""
        if not isinstance(content, str):
            raise ValueError(f"Expected text at turn {turn}")
        msg["content"] = content
        if msg["role"] == "assistant":
            thought = msg.get("reasoning_content") or msg.get("reasoning")
            if thought:
                if not isinstance(thought, str):
                    raise ValueError("reasoning_content must be text")
                msg["reasoning_content"] = thought
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list) or (calls and msg["role"] != "assistant"):
            raise ValueError("Expected assistant tool_calls array")
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise ValueError("Invalid historical function")
            args = fn.get("arguments")
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must encode a JSON object")
            fn["arguments"] = args
    return result


def request(body, mode):
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    if extra := set(body) - FIELDS:
        raise ValueError("Unsupported fields: " + ", ".join(sorted(extra)))
    if body.get("model", NAME) not in (NAME, REPO):
        raise ValueError("Unknown model")
    if body.get("stream") or body.get("n", 1) != 1 or body.get("stop") is not None:
        raise ValueError("Only one non-streaming response with native stops is supported")
    if body.get("tool_choice", "auto") not in ("auto", None):
        raise ValueError("Only automatic tool selection is supported")
    tools = body.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError("Expected a tools array")
    names = set()
    for tool in tools:
        fn = (
            tool.get("function")
            if isinstance(tool, dict) and tool.get("type") == "function"
            else None
        )
        if (
            not isinstance(fn, dict)
            or not isinstance(fn.get("name"), str)
            or not fn["name"]
            or fn["name"] in names
        ):
            raise ValueError("Expected distinct named function tools")
        names.add(fn["name"])
        schema = fn.get("parameters", {})
        if not isinstance(schema, dict) or not isinstance(schema.get("properties", {}), dict):
            raise ValueError("Invalid parameter schema")
    if body.get("max_tokens") is not None and body.get("max_completion_tokens") is not None:
        raise ValueError("Specify only one token limit")
    cap = body.get("max_completion_tokens")
    if cap is None:
        cap = body.get("max_tokens")
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError("Expected a positive token limit")
    temp = body.get("temperature")
    if temp is None:
        temp = 0.0 if mode == "diffusion" else 1.0
    p = body.get("top_p", 1.0)
    seed = body.get("seed", 42)
    if type(temp) not in (int, float) or not 0 <= temp <= 2 or not math.isfinite(temp):
        raise ValueError("temperature must be in [0,2]")
    if type(p) not in (int, float) or not 0 < p <= 1:
        raise ValueError("top_p must be in (0,1]")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative signed 64-bit seed")
    return (
        history(body.get("messages")),
        tools,
        cap,
        seed,
        dict(do_sample=temp > 0, temperature=temp if temp else 1.0, top_p=p, top_k=None),
    )


def parse_tools(text, tools):
    """Only parse complete calls after </think>. Preserve ambiguous output as text."""
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    calls = []
    rest = text.strip()
    while rest:
        if not rest.startswith("<tool_call>"):
            raise ValueError("Extra text")
        payload, end, rest = rest[len("<tool_call>") :].partition("</tool_call>")
        if not end:
            raise ValueError("Truncated tool call")
        rest = rest.strip()
        header, sep, body = payload.strip().partition(">")
        name = header.removeprefix("<function=")
        if (
            not sep
            or not header.startswith("<function=")
            or name not in schemas
            or not body.endswith("</function>")
        ):
            raise ValueError("Unknown or incomplete function")
        body = body.removesuffix("</function>").strip()
        props = schemas[name].get("properties", {})
        args = {}
        while body:
            match = re.match(r"<parameter=([^<>\n]+)>", body)
            if not match or match[1] in args:
                raise ValueError("Malformed parameter")
            key = match[1]
            raw, end, body = body[match.end() :].partition("</parameter>")
            if not end:
                raise ValueError("Truncated parameter")
            raw = raw.removeprefix("\n").removesuffix("\n")
            field = props.get(key)
            kind = field.get("type") if isinstance(field, dict) else None
            value = (
                json.loads(raw)
                if kind in ("integer", "number", "boolean", "array", "object", "null")
                else raw
            )
            args[key] = value
            body = body.strip()
        calls.append(
            {
                "type": "function",
                "id": "call_" + uuid.uuid4().hex,
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False),
                },
            }
        )
    return calls


def completion(text, tools, ended, prompt_tokens, output_tokens):
    reasoning, close, answer = text.partition("</think>")
    msg = {
        "role": "assistant",
        "content": answer.strip() or None,
        "reasoning_content": reasoning.removeprefix("<think>").strip() or None,
    }
    reason = "stop" if ended else "length"
    if tools and ended and close and "<tool_call>" in answer:
        preamble, _, tail = answer.partition("<tool_call>")
        try:
            calls = parse_tools("<tool_call>" + tail, tools)
        except (ValueError, RecursionError):
            pass
        else:
            msg["tool_calls"] = calls
            msg["content"] = preamble.strip() or None
            reason = "tool_calls"
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": NAME,
        "choices": [{"index": 0, "message": msg, "finish_reason": reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        },
    }
