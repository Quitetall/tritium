"""List block barriers that generated PTX reaches only through a thread-dependent branch.

A static screen, not a proof. It follows %tid and related registers through
registers and control flow, treats every local memory load as thread-dependent
and ignores paths that can only trap. A loop whose counter is updated inside a
thread-dependent region is reported even when all threads agree on it. Confirm
a finding with Compute Sanitizer synccheck.
"""

import re
import sys
from pathlib import Path

VARIES = re.compile(r"%(tid|laneid|warpid|lanemask_\w+)\b")
GUARD = re.compile(r"@!?(%\w+) ")
REGISTER = re.compile(r"%\w+")
NO_RESULT = ("st", "bar", "ret", "call", "prefetch", "fence", "membar")


def functions(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    for match in re.finditer(r"\.(entry|func)\b[^{;]*\{", text):
        depth, end = 1, match.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        head = match.group(0)
        name = re.search(r"\.entry\s+([\w$]+)", head) or re.search(
            r"([\w$]+)\s*\([^()]*\)\s*(?:\.\w+\s*)*\{$", head
        )
        yield name.group(1) if name else "?", text[match.end() : end - 1]


def basic_blocks(body):
    blocks = [(None, [])]
    for part in re.findall(r"\s*\$?[\w$]+:(?!:)|[^;{}]+;|[{}]", body):
        line = " ".join(part.split())
        if line.endswith(":"):
            blocks.append((line[:-1], []))
        elif line not in "{}" and not line.startswith("."):
            line = line.rstrip(";").strip()
            blocks[-1][1].append(line)
            if re.match(r"(@!?%\w+ )?(bra|ret|exit|trap|brx)\b", line):
                blocks.append((None, []))
    return [block for block in blocks if block[0] or block[1]]


def successors(blocks):
    leave = len(blocks)
    index = {label: i for i, (label, _) in enumerate(blocks) if label}
    result = []
    for i, (_, lines) in enumerate(blocks):
        last = lines[-1] if lines else ""
        branch = re.match(r"(@!?%\w+ )?bra(?:\.uni)? (\S+)$", last)
        if branch:
            following = {index[branch.group(2)]} | (
                {i + 1} if branch.group(1) else set()
            )
        elif re.match(r"(ret|exit|trap)\b", last):
            following = {leave}
        elif re.match(r"(@!?%\w+ )?brx", last):
            following = set(range(leave))
        else:
            following = {i + 1}
        result.append(following)
    # A path that can only trap never rejoins the block.
    traps = [any(re.search(r"\btrap\b", x) for x in lines) for _, lines in blocks]
    live = {i for i in range(leave) if leave in result[i] and not traps[i]}
    size = -1
    while size != len(live):
        size = len(live)
        live |= {i for i in range(leave) if result[i] & live and not traps[i]}
    return [
        {t for t in following if t in live or (t == leave and i in live)} or following
        for i, following in enumerate(result)
    ]


def control_dependence(following):
    leave = len(following)
    reached, pending = {0}, [0]
    while pending:
        for target in following[pending.pop()] - reached - {leave}:
            reached.add(target)
            pending.append(target)
    after = {i: reached | {leave} for i in reached} | {leave: {leave}}
    changed = True
    while changed:
        changed = False
        for i in sorted(reached, reverse=True):
            new = set.intersection(*(after[t] for t in following[i])) | {i}
            changed |= new != after[i]
            after[i] = new
    return {
        i: {
            b
            for b in reached
            if len(following[b]) > 1
            and i not in after[b] - {b}
            and any(i in after[t] for t in following[b])
        }
        for i in reached
    }


def divergent_barriers(body):
    blocks = basic_blocks(body)
    controls = control_dependence(successors(blocks))
    varying, split, changed = set(), set(), True
    while changed:
        changed = False
        for i, branches in controls.items():
            inside = bool(branches & split)
            for line in blocks[i][1]:
                guard = GUARD.match(line)
                guarded = bool(guard) and guard.group(1) in varying
                op, _, rest = line[guard.end() if guard else 0 :].partition(" ")
                if op.startswith(("bra", "brx")):
                    if guarded and i not in split:
                        split.add(i)
                        changed = True
                    continue
                target = re.match(r"\{([^}]*)\}|([^,]+)", rest)
                if op.startswith(NO_RESULT) or not target:
                    continue
                source = rest[target.end() :]
                registers = set(REGISTER.findall(target.group(0)))
                if (
                    inside
                    or guarded
                    or op.startswith(("atom", "ld.local"))
                    or VARIES.search(source)
                    or varying & set(REGISTER.findall(source))
                ) and not registers <= varying:
                    varying |= registers
                    changed = True
    deep = {i for i, branches in controls.items() if branches & split}
    size = -1
    while size != len(deep):
        size = len(deep)
        deep |= {i for i, branches in controls.items() if branches & deep}
    barriers = [
        i
        for i in controls
        for line in blocks[i][1]
        if re.match(r"(@!?%\w+ )?(bar\.sync|barrier)", line)
    ]
    return len(barriers), sum(i in deep for i in barriers)


def main():
    for path in map(Path, sys.argv[1:]):
        for name, body in functions(path.read_text()):
            total, divergent = divergent_barriers(body)
            if divergent:
                print(path.stem, name, f"barriers={total}", f"divergent={divergent}")


if __name__ == "__main__":
    main()
