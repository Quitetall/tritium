"""No boundary labels. Two adjacent windows and a bounded centroid directory."""

from collections import deque

import torch


class Router:
    def __init__(self, slots, policy):
        self.slots = slots
        self.policy = policy
        self.history = deque(maxlen=28)
        self.centres = torch.zeros(slots, 256)
        self.visits = [0] * slots
        self.last = [-1] * slots
        self.current = -1
        self.events = []

    def nearest(self, h):
        d = 0.5 * (self.centres - h).abs().sum(1)
        return min((float(d[i]), i) for i in range(self.slots) if self.visits[i])

    def observe(self, t, batch, bank, rate, predict=None):
        self.history.append(
            torch.bincount(batch[:, 1:].flatten(), minlength=256).to(torch.int16)
        )
        if t == 0:
            self.current = 0
            self.visits[0] = 1
            self.last[0] = 0
            self.centres[0] = self.history[0].float() / 512
            bank.activate(0, rate)
            return
        if len(self.history) == 8 and self.current >= 0:
            self.centres[self.current].lerp_(
                torch.stack(list(self.history)).float().mean(0) / 512,
                1 / self.visits[self.current],
            )
        if len(self.history) < 28:
            return
        x = torch.stack(list(self.history)).float() / 512
        h = x[-4:].mean(0)
        tv = float((x[:-4].mean(0) - h).abs().sum() * 0.5)
        if tv <= 0.16:
            return
        self.change(t, h, tv, bank, rate, predict)
        self.history.clear()

    def change(self, t, h, tv, bank, rate, predict=None):
        distance, k = self.nearest(h)
        action = "reuse"
        pair = None
        losses = None
        if distance > 0.115:
            if 0 in self.visits:
                k = self.visits.index(0)
                action = "allocate"
            elif self.policy in ("admit", "protect"):
                losses = predict()
                choice = min(range(self.slots), key=lambda i: losses[i])
                if losses[choice] <= losses[-1] - 0.1:
                    action = "admit"
                    k = choice
                else:
                    if self.policy == "protect":
                        self.current = -1
                        self.events.append(
                            {
                                "step": t,
                                "slot": -1,
                                "action": "bypass",
                                "pair": None,
                                "tv": tv,
                                "distance": distance,
                                "losses": losses,
                            }
                        )
                        return
                    action = "evict"
                    k = max(range(self.slots), key=lambda i: losses[i])
                    self.visits[k] = 0
                    bank.reset(k)
            else:
                if self.policy == "merge":
                    dist, a, b = min(
                        (
                            float(
                                (self.centres[i] - self.centres[j]).abs().sum() * 0.5
                            ),
                            i,
                            j,
                        )
                        for i in range(self.slots)
                        for j in range(i)
                    )
                    if dist < 0.22:
                        action = "merge"
                        pair = [a, b]
                        weight = self.visits[b] / (self.visits[a] + self.visits[b])
                        bank.merge(a, b, weight)
                        self.centres[a].lerp_(self.centres[b], weight)
                        self.visits[a] += self.visits[b]
                        self.last[a] = max(self.last[a], self.last[b])
                        k = b
                if pair is None:
                    action = "evict"
                    if self.policy == "lru":
                        k = self.last.index(min(self.last))
                    else:
                        k = min(
                            range(self.slots),
                            key=lambda i: (
                                self.visits[i] / (1 + (t - self.last[i]) / 100)
                            ),
                        )
                self.visits[k] = 0
                bank.reset(k)
        self.visits[k] += 1
        self.last[k] = t
        self.centres[k].lerp_(h, 1 / self.visits[k])
        self.current = k
        bank.activate(k, rate)
        self.events.append(
            {
                "step": t,
                "losses": losses,
                "slot": k,
                "action": action,
                "pair": pair,
                "tv": tv,
                "distance": distance,
            }
        )
