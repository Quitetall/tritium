"""Compare a running local Foundation instance through CLI, Python and HTTP.

Run with the installed wheel and the same alias, context and port used by
tritium serve --detach. Does not start a service, download, or write a receipt.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from http.client import HTTPConnection

import tritium as tt


def http_chat(args, stream):
    conn = HTTPConnection("127.0.0.1", args.port, timeout=120)
    body = dict(model=args.model, messages=[dict(role="user", content=args.prompt)],
                temperature=0, max_tokens=args.max_tokens, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("TRITIUM_AUTH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(512)!r}")
        if not stream:
            obj = json.load(response)
            choice = obj["choices"][0]
            return summary(choice["message"]["content"], choice["finish_reason"], obj["usage"])
        pieces = []
        finish = usage = None
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if not finish or not usage:
                    raise RuntimeError("stream ended without finish reason or usage")
                return summary("".join(pieces), finish, usage)
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                pieces.append(choice["delta"].get("content") or "")
                finish = choice.get("finish_reason") or finish
        raise RuntimeError("stream ended without [DONE]")
    finally:
        conn.close()


def summary(text, finish, usage):
    return (text, finish, usage["prompt_tokens"], usage["completion_tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cli", default="tritium")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--prompt", default="Hello")
    args = parser.parse_args()
    run = subprocess.run(
        [args.cli, "--evidence", "off", "run", args.model, "--json", "--connect",
         "--context", str(args.context), "--max-tokens", str(args.max_tokens)],
        input=args.prompt, text=True, stdout=subprocess.PIPE, check=True, timeout=120,
    )
    obj = json.loads(run.stdout)
    expected = summary(obj["text"], obj["finish_reason"], obj)
    if not expected[0] or expected[1] not in {"length", "stop"} or expected[3] < 1:
        raise RuntimeError(f"no normal completion: {expected!r}")
    with tt.load(args.model, context_length=args.context, execution="connect") as model:
        chunks = list(model.stream(args.prompt, max_tokens=args.max_tokens))
        result = chunks[-1].result
        if not result or "".join(c.text for c in chunks) != result.text:
            raise RuntimeError("Python deltas and terminal result differ")
        actual = summary(result.text, result.finish_reason, vars(result))
        if actual != expected:
            raise RuntimeError(f"Python {actual!r} differs from CLI {expected!r}")
    for stream in (False, True):
        actual = http_chat(args, stream)
        if actual != expected:
            raise RuntimeError(f"HTTP stream={stream} {actual!r} differs from CLI {expected!r}")
    print(json.dumps(dict(model=args.model, text=expected[0], finish_reason=expected[1],
                          prompt_tokens=expected[2], completion_tokens=expected[3])))


if __name__ == "__main__":
    main()
