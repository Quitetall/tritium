"""Local synthetic Qwen4 session conformance and cold replay timings.

Run against an isolated, already admitted engine. For LAMU use --lamu,
the model ID, and secrets run. No prompts, credentials or session keys logged.
"""

import argparse
import json
import os
import secrets
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--lamu", action="store_true")
    parser.add_argument("--repeat", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def reused():
        if args.lamu:
            return None
        with opener.open(url + "/metrics", timeout=5) as r:
            return next(
                int(line.split()[1])
                for line in r.read().splitlines()
                if line.startswith(b"tritium_tokens_reused_total ")
            )

    def ask(name, messages, owner=None, hit=False, **fields):
        body = dict(
            model=args.model, messages=messages, max_tokens=96, temperature=0, **fields
        )
        headers = {"Content-Type": "application/json"}
        if args.lamu:
            headers["Authorization"] = "Bearer " + os.environ["LAMU_API_TOKEN"]
            if owner:
                headers["x-lamu-conversation-id"] = owner
        elif owner:
            body["tritium_session"] = owner
        request = urllib.request.Request(
            url + "/v1/chat/completions", json.dumps(body).encode(), headers
        )
        before = reused()
        start = time.monotonic()
        with opener.open(request, timeout=600) as r:
            data = json.load(r)
        elapsed = time.monotonic() - start
        delta = None if before is None else reused() - before
        message = data["choices"][0]["message"]
        usage = data["usage"]
        print(
            json.dumps(
                {
                    "case": name,
                    "seconds": elapsed,
                    "prompt": usage["prompt_tokens"],
                    "generated": usage["completion_tokens"],
                    "reused": delta,
                }
            ),
            flush=True,
        )
        if delta is not None and (delta > 0) != hit:
            raise RuntimeError(f"unexpected reuse in {name}")
        if not usage["completion_tokens"]:
            raise RuntimeError("empty completion")
        return message

    for _ in range(args.rounds):
        a, b = secrets.token_hex(32), secrets.token_hex(32)
        text = (
            "The code is sapphire."
            + " hello" * args.repeat
            + " What is the code? One word."
        )
        first = [{"role": "user", "content": text}]
        answer = ask("first", first, a)
        if "sapphire" not in answer["content"].lower():
            raise RuntimeError("retrieval failed")
        extended = first + [
            answer,
            {"role": "user", "content": "Repeat the code. One word."},
        ]
        if args.restore:
            ask("evict", [{"role": "user", "content": "Say hello."}], b)
        warm = ask("restore" if args.restore else "extend", extended, a, True)
        other = ask("other-owner", extended, b)
        edited = [{"role": "user", "content": text.replace("sapphire", "amber")}]
        changed = ask("edited", edited, b)
        cold = ask("cold-replay", extended)
        if warm != cold or warm != other or "amber" not in changed["content"].lower():
            raise RuntimeError("cold comparison or edit failed")
        tool = {
            "type": "function",
            "function": {
                "name": "lookup_station",
                "description": "Get a station code",
                "parameters": {
                    "type": "object",
                    "properties": {"station": {"type": "string"}},
                    "required": ["station"],
                    "additionalProperties": False,
                },
            },
        }
        question = [
            {
                "role": "user",
                "content": "Use lookup_station for Ottawa and tell me the returned code.",
            }
        ]
        call = ask("tool", question, a, tools=[tool])
        c = call["tool_calls"][0]
        if c["function"]["name"] != "lookup_station" or json.loads(
            c["function"]["arguments"]
        ) != {"station": "Ottawa"}:
            raise RuntimeError("incorrect tool selection")
        follow = question + [
            call,
            {"role": "tool", "tool_call_id": c["id"], "content": '{"code":"ZINC-782"}'},
        ]
        result = ask("tool-result", follow, a, True, tools=[tool])
        if "ZINC-782" not in result["content"]:
            raise RuntimeError("tool result lost")


if __name__ == "__main__":
    main()
