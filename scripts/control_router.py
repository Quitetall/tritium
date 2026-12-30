"""History-valued writes. During probation no raw example is kept."""

from rank_router import Router
from value_bank import effective_merge


class ControlRouter(Router):
    def __init__(self, policy, bank):
        super().__init__(2, policy)
        self.values = [0.0, 0.0]
        self.details = []
        self.probes = 0
        self.multiplier = 1.0
        self.trial = None
        self.confidence = 1.0
        if policy in ("trial", "future", "joint", "restart", "resume"):
            bank.reserve = bank.payload.nbytes + (
                self.centres.nbytes if policy != "future" else 0
            )
            if bank.used + bank.reserve > bank.cap:
                raise ValueError("rollback capacity")
        self.snapshot = None

    def costs(self, t):
        return [v / (1 + (t - self.last[k]) / 500) for k, v in enumerate(self.values)]

    def observe(self, t, batch, bank, rate, predict):
        losses = None

        def probe():
            nonlocal losses
            if losses is None:
                losses = predict()
                self.probes += 1
            return losses

        # Vote on a later batch, before training on it, never on a test stream.
        if self.trial is not None and t == self.trial["step"] + 8:
            trial = self.trial
            current = probe()[self.current]
            previous = self.snapshot["payload"]
            proposed = bank.payload
            bank.payload = previous
            try:
                previous_losses = predict()
                old = min(previous_losses)
                self.probes += 1
            finally:
                bank.payload = proposed
            margin = 0.05 * self.trial["risk"]
            self.details.append(
                {
                    "step": t,
                    "trial_step": trial["step"],
                    "old": old,
                    "current": current,
                    "margin": margin,
                    "committed": current + margin < old,
                }
            )
            self.resolve(bank, current + margin < old)
            if self.multiplier == 0 and self.policy in ("restart", "resume"):
                self.current = min(range(2), key=lambda i: previous_losses[i])
                bank.activate(self.current, rate)
                self.multiplier = 0.15
            losses = None
        super().observe(t, batch, bank, rate, probe)
        if t % 8 == 0:
            scores = probe()
            k = self.current
            benefit = max(
                0.0,
                min(
                    [scores[-1]]
                    + [scores[j] for j in range(2) if j != k and self.visits[j]]
                )
                - scores[k],
            )
            self.values[k] = 0.8 * self.values[k] + 0.2 * benefit

    def change(self, t, h, tv, bank, rate, predict):
        distance, k = self.nearest(h)
        if distance <= 0.115 or 0 in self.visits:
            self.multiplier = 1.0
            super().change(t, h, tv, bank, rate, predict)
            return
        costs = self.costs(t)
        victim = min(range(2), key=lambda i: (costs[i], self.last[i]))
        if self.policy in ("lru", "recency"):
            victim = self.last.index(min(self.last))
        scores = predict()
        best = min(range(2), key=lambda j: scores[j])
        gain = scores[-1] - scores[best]
        confidence = max(0.0, gain) / (max(0.0, gain) + 0.10 + costs[best])
        if self.policy == "current":
            confidence = max(0.0, gain) / (max(0.0, gain) + 0.10)
        self.multiplier = 1.0
        action = "evict"
        k = victim
        self.details.append(
            {
                "step": t,
                "values": list(self.values),
                "costs": costs,
                "losses": list(scores),
                "confidence": confidence,
                "victim": victim,
            }
        )
        if self.policy in ("trial", "joint", "restart", "resume"):
            self.snapshot = {
                "payload": bank.payload.clone(),
                "centres": self.centres.clone(),
                "visits": self.visits.copy(),
                "last": self.last.copy(),
                "values": self.values.copy(),
            }
            self.trial = {"step": t, "risk": costs[k]}
        if self.policy == "slow":
            k = best
            action = "admit"
            self.multiplier = 0.15
        elif (
            self.policy
            in ("continuous", "joint", "resume", "fixed", "current", "recency")
            and gain > 0
        ):
            k = best
            action = "admit"
            self.multiplier = (
                1.0 if self.policy == "fixed" else 0.10 + 0.90 * confidence
            )
            if self.trial:
                self.trial["risk"] = costs[k]
        elif self.policy in ("future", "joint", "resume"):
            # Estimate loss of a future return by historical advantage times
            # fractional distortion of each merged correction, capped at one.
            original = (
                bank.payload.clone() if self.trial is None else self.snapshot["payload"]
            )
            w = (costs[k] + 0.01) / (sum(costs) + 0.02)
            other = 1 - k
            effective_merge(bank, other, k, w)
            merged = bank.correction(other)
            candidate = bank.payload
            bank.payload = original
            try:
                risk = 0.0
                for j in range(2):
                    old = bank.correction(j)
                    error = float(
                        (merged - old).square().sum()
                        / old.square().sum().clamp_min(1e-8)
                    )
                    risk += costs[j] * min(1.0, error)
            finally:
                bank.payload = candidate
            self.details[-1]["merge_risk"] = risk
            if risk < costs[k]:
                self.centres[other].lerp_(self.centres[k], w)
                self.visits[other] += self.visits[k]
                self.last[other] = max(self.last)
                self.values[other] = max(self.values)
                action = "merge"
                if self.trial:
                    self.trial["risk"] = risk
            else:
                bank.payload[other].copy_(original[other])
        if action != "admit":
            bank.reset(k)
            self.visits[k] = 0
            self.values[k] = 0.0
            self.multiplier = 1.0
        self.current = k
        self.visits[k] += 1
        self.last[k] = t
        self.centres[k].lerp_(h, 1 / self.visits[k])
        bank.activate(k, rate)
        self.events.append(
            {
                "step": t,
                "action": action,
                "slot": k,
                "distance": distance,
                "tv": tv,
                "multiplier": self.multiplier,
            }
        )

    def resolve(self, bank, commit):
        if not commit:
            s = self.snapshot
            bank.payload = s["payload"]
            self.centres = s["centres"]
            self.visits = s["visits"]
            self.last = s["last"]
            self.values = s["values"]
            # Deliberately keep the chosen slot active after rollback, but
            # protect its restored bytes for the rest of this segment.
            bank.state.zero_()
            self.multiplier = 0.0
        self.trial = None
        self.snapshot = None

    def finish(self, bank):
        if self.trial:
            self.details.append(
                {
                    "trial_step": self.trial["step"],
                    "committed": False,
                    "unfinished": True,
                }
            )
            self.resolve(bank, False)
