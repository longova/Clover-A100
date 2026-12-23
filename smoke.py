"""Exercise a running local server. No tools are executed on your computer."""

import argparse
import json
from time import perf_counter
from urllib.request import Request, urlopen

from clover_a100.checkpoint import NAME

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_stock",
            "description": "Find current stock by SKU",
            "parameters": {
                "type": "object",
                "required": ["sku"],
                "properties": {"sku": {"type": "string"}},
            },
        },
    }
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def send(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(base + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=300) as r:
            return json.load(r)

    def complete(messages, cap, tools):
        start = perf_counter()
        response = send(
            "/v1/chat/completions", dict(model=NAME, messages=messages, tools=tools, max_tokens=cap)
        )
        seconds = perf_counter() - start
        choice = response["choices"][0]
        usage = response["usage"]
        if not 0 < usage["completion_tokens"] <= cap:
            raise RuntimeError("Unexpected output length")
        print(
            json.dumps(
                dict(
                    usage=usage,
                    seconds=round(seconds, 3),
                    finish=choice["finish_reason"],
                    content=choice["message"].get("content"),
                    tool_calls=choice["message"].get("tool_calls"),
                ),
                ensure_ascii=False,
            )
        )
        return choice["message"]

    print(json.dumps(send("/health")))
    user = {
        "role": "user",
        "content": "Call lookup_stock once to check the stock for SKU A17. Once you have the result, reply with the quantity only.",
    }
    message = complete([user], 256, TOOLS)
    calls = message.get("tool_calls") or []
    if (
        len(calls) != 1
        or calls[0]["function"]["name"] != "lookup_stock"
        or json.loads(calls[0]["function"]["arguments"]) != {"sku": "A17"}
    ):
        raise RuntimeError("No matching stock call. Inspect the first response.")
    reply = {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"quantity":7}'}
    answer = complete([user, message, reply], 128, TOOLS)
    if "7" not in (answer.get("content") or "") or answer.get("tool_calls"):
        raise RuntimeError("Expected the supplied quantity in the answer")
    complete([{"role": "user", "content": "item " * 4300 + "Write a story."}], 33, [])


if __name__ == "__main__":
    main()
