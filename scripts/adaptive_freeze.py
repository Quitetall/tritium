"""Equal-work schedules and online reversal-based freezing."""

import torch


def schedule(n, periods, arm):
    if periods < 2:
        raise ValueError("need at least two periods")
    plan = [round(n * (1 - 0.94 * i / (periods - 1))) for i in range(periods)]
    if arm == "reverse":
        return plan[::-1]
    if arm == "equal":
        q, r = divmod(sum(plan), periods)
        return [q + int(i < r) for i in range(periods)]
    return plan


class Reversals:
    def __init__(self, n):
        self.direction = torch.zeros(n, 256, dtype=torch.int8)
        self.moves = torch.zeros(n, dtype=torch.int32)
        self.flips = torch.zeros_like(self.moves)
        self.nbytes = sum(v.nbytes for v in (self.moves, self.flips, self.direction))

    def observe(self, ids, prev, updated):
        d = (updated - prev).sign()
        old = self.direction[ids]
        self.moves[ids] += (d != 0).sum(1, dtype=torch.int32)
        self.flips[ids] += (d * old < 0).sum(1, dtype=torch.int32)
        self.direction[ids] = torch.where(d != 0, d, old)

    def select(self, ids, target):
        rate = self.flips[ids] / self.moves[ids].clamp_min(1)
        if target is None:
            drop = float((rate > 0.25).float().mean())
            target = max(
                round(0.06 * len(self.moves)),
                round(len(ids) * (1 - min(0.3, max(0.05, drop)))),
            )
        keep = ids[torch.argsort(rate, stable=True)[:target]].sort().values
        self.flips.zero_()
        self.moves.zero_()
        return keep
