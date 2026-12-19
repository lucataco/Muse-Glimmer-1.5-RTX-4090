#!/usr/bin/env python3
"""Quick end-to-end smoke test for the Muse Glimmer 1.5 server.

Checks: /v1/models, deterministic arithmetic, streaming response, reasoning_effort, and tool calling.
Standard library only. Set API_KEY in the environment if the server requires one.
"""
import argparse
import json
import os
import sys
import urllib.request


def headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    key = os.environ.get("API_KEY")
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=headers())
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers())
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    args = ap.parse_args()
    url = args.url.rstrip("/")

    # 1. /v1/models
    models = get_json(url + "/v1/models")
    model_id = models["data"][0]["id"]
    n_ctx = (models["data"][0].get("meta") or {}).get("n_ctx")
    print(f"[ok] /v1/models -> id={model_id}, n_ctx={n_ctx}")

    # 2. Deterministic arithmetic + reasoning_effort
    r = post_json(
        url + "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with only the number."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "seed": 42,
            "reasoning_effort": "low",
        },
    )
    content = (r["choices"][0]["message"].get("content") or "").strip()
    assert "391" in content, f"unexpected arithmetic output: {content!r}"
    print(f"[ok] arithmetic -> {content!r} ({r['usage']['completion_tokens']} tok)")

    # 3. Streaming response
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "seed": 42,
                "reasoning_effort": "low",
                "stream": True,
            }
        ).encode(),
        headers=headers(),
    )
    chunks = 0
    out = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            chunks += 1
            for ch in ev.get("choices") or []:
                out.append((ch.get("delta") or {}).get("content") or "")
    streamed = "".join(out).strip()
    assert chunks > 0 and "5" in streamed, f"unexpected stream output: {streamed!r}"
    print(f"[ok] streaming  -> {chunks} chunks, {streamed!r}")

    # 4. Tool calling
    r = post_json(
        url + "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 256,
            "reasoning_effort": "low",
        },
    )
    tc = r["choices"][0]["message"].get("tool_calls") or []
    assert tc and tc[0]["function"]["name"] == "get_weather", f"missing tool call: {r}"
    print(f"[ok] tool call  -> {tc[0]['function']['name']}({tc[0]['function']['arguments']})")
    print("ALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"SMOKE FAILED: {e}", file=sys.stderr)
        sys.exit(1)
