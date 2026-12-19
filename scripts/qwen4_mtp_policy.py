"""Short-context greedy speculative rounds; only target decisions are returned."""

from time import perf_counter as now

STOP = (248044, 248046)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def policy(costs, survival, remaining):
    """Expected verified decisions / paid wall time; depth zero can win."""
    best = 0
    for k in range(1, min(3, remaining - 1) + 1):
        if (1 + sum(survival[:k])) / costs[k] > (1 + sum(survival[:best])) / costs[
            best
        ]:
            best = k
    return best


def generate(target, model, request, depth, costs=None, prior=None):
    cap = request["max_new_tokens"]
    started = now()
    if depth == 0 or (depth == "auto" and policy(costs, prior, cap) == 0):
        row = target.ask(op="serial", **request)
        return {
            "tokens": row["tokens"],
            "seconds": now() - started,
            "position": row["position"],
            "times": row["sample_times"],
            "prompt": row["prompt"],
            "rounds": [],
            "depth": depth,
        }
    first = target.ask(op="start", **request)
    tokens = first["tokens"]
    prompt = first["prompt"]
    times = [now() - started]
    model.pos = 0
    shifted = prompt[1:] + tokens
    states = first["h"]
    rounds = []
    position = len(prompt)
    survival = list(prior or [1.0, 1.0, 1.0])
    while len(tokens) < cap and tokens[-1] not in STOP:
        remaining = cap - len(tokens)
        k = (
            policy(costs, survival, remaining)
            if depth == "auto"
            else min(depth, remaining - 1)
        )
        start = now()
        if k:
            chain = model.propose(states, shifted, k)
            require(model.pos == position, "draft cache diverged")
            if chain[-1] in STOP:
                chain.pop()
        else:
            chain = []
        sent = now()
        block = target.ask(op="verify", tokens=[tokens[-1], *chain])
        ids = block["tokens"]
        require(
            block["position"] == position + len(ids)
            and ids[:-1] == chain[: len(ids) - 1],
            "target watermark mismatch",
        )
        require(not any(t in STOP for t in ids[:-1]), "continued after stop")
        if not k and remaining > 1:
            model.advance(states, shifted, False)
        position = block["position"]
        tokens.extend(ids)
        states = block["h"]
        shifted = ids
        done = now()
        times.extend([done - started] * len(ids))
        rounds.append(
            {
                "depth": k,
                "proposed": len(chain),
                "accepted": len(ids) - 1,
                "draft": sent - start,
                "verify": done - sent,
                "seconds": done - start,
            }
        )
        for j in range(len(chain)):
            survival[j] = 0.8 * survival[j] + 0.2 * (j < len(ids) - 1)
    require(
        position == len(prompt) + len(tokens) - 1 and len(tokens) <= cap,
        "incorrect final state",
    )
    return {
        "tokens": tokens,
        "seconds": now() - started,
        "position": position,
        "times": times,
        "prompt": prompt,
        "rounds": rounds,
        "depth": depth,
    }
