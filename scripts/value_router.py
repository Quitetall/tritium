"""Historical prediction value and delayed admission with a fixed-size directory."""

import torch
from rank_router import Router
from value_bank import effective_merge


class ValueRouter(Router):
    def __init__(self, slots, policy):
        super().__init__(slots, policy)
        self.value = [0.0] * slots
        self.pending = None
        self.probes = 0
        self.skipped = 0

    def observe(self, t, batch, bank, rate, predict):
        if self.pending is not None:
            self.history.append(
                torch.bincount(batch[:, 1:].flatten(), minlength=256).short()
            )
            self.consider(t, bank, rate, predict)
            return
        super().observe(t, batch, bank, rate, predict)
        if (
            self.policy in ("history", "guard", "retry")
            and t % 8 == 0
            and self.current >= 0
        ):
            losses = predict()
            self.probes += 1
            k = self.current
            alternative = min(
                [losses[-1]]
                + [losses[i] for i in range(self.slots) if self.visits[i] and i != k]
            )
            self.value[k] = 0.8 * self.value[k] + 0.2 * max(
                0.0, alternative - losses[k]
            )

    def change(self, t, h, tv, bank, rate, predict):
        distance, _ = self.nearest(h)
        if (
            distance <= 0.115
            or 0 in self.visits
            or self.policy not in ("history", "guard", "effective", "retry")
        ):
            super().change(t, h, tv, bank, rate, predict)
            return
        if self.policy in ("guard", "retry"):
            self.pending = (h, tv, t, [])
            self.consider(t, bank, rate, predict)
            return
        if self.policy == "effective":
            # Same trigger and fallback as the legacy merge for paired comparison.
            dist = float((self.centres[0] - self.centres[1]).abs().sum() * 0.5)
            if dist >= 0.22:
                super().change(t, h, tv, bank, rate, predict)
                return
            w = self.visits[0] / sum(self.visits)
            effective_merge(bank, 1, 0, w)
            self.centres[1].lerp_(self.centres[0], w)
            self.visits[1] += self.visits[0]
            self.last[1] = max(self.last)
            self.install(t, h, tv, bank, rate, 0, "merge")
        else:
            self.install(t, h, tv, bank, rate, self.victim(t), "evict")

    def victim(self, t):
        return min(
            range(self.slots),
            key=lambda i: (
                self.value[i] / (1 + (t - self.last[i]) / 500),
                self.last[i],
            ),
        )

    def install(self, t, h, tv, bank, rate, k, action):
        if action in ("evict", "merge"):
            bank.reset(k)
            self.visits[k] = 0
            self.value[k] = 0.0
        self.visits[k] += 1
        self.last[k] = t
        self.centres[k].lerp_(h, 1 / self.visits[k])
        self.current = k
        bank.activate(k, rate)
        self.events.append(
            {
                "step": t,
                "slot": k,
                "action": action,
                "tv": tv,
                "value": list(self.value),
            }
        )

    def consider(self, t, bank, rate, predict):
        h, tv, start, samples = self.pending
        samples.append(predict())
        self.probes += 1
        self.current = -1
        if len(samples) < 3:
            return
        self.pending = None
        best = [min(range(self.slots), key=lambda i: row[i]) for row in samples]
        k = best[0]
        if all(
            i == k and row[k] <= row[-1] - 0.1
            for i, row in zip(best, samples, strict=True)
        ):
            self.install(t, h, tv, bank, rate, k, "admit")
        elif (
            all(min(row[:-1]) >= row[-1] for row in samples)
            and self.value[self.victim(t)] < 0.05
        ) or self.policy == "retry":
            self.install(t, h, tv, bank, rate, self.victim(t), "evict")
        else:
            self.events.append(
                {
                    "step": t,
                    "slot": -1,
                    "action": "bypass",
                    "tv": tv,
                    "value": list(self.value),
                }
            )
        self.events[-1].update(step=start, decision=t, losses=samples)
