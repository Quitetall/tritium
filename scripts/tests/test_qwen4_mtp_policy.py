"""Test round invariants without a GPU."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_mtp_policy import generate, policy

sys.path.pop(0)


def test_policy_can_refuse_speculation_or_choose_any_horizon():
    choose = policy
    for k in range(4):
        costs = [9.0] * 4
        costs[k] = 1.0
        assert choose(costs, [0.9, 0.7, 0.3], 8) == k
        assert choose(costs, [0.9, 0.7, 0.3], 1) == 0
        assert choose(costs, [0.9, 0.7, 0.3], 2) <= 1
    assert choose([1, 2, 3, 4], [1, 1, 1], 200) == 0


@pytest.mark.parametrize("cap", range(1, 10))
@pytest.mark.parametrize("eos", (248044, 248046))
@pytest.mark.parametrize("hits", range(4))
def test_live_round_boundaries(cap, eos, hits):
    sequence = [5, 7, 9, 8, 2, 3, eos]

    class Model:
        def propose(self, states, shifted, k):
            self.pos += len(shifted)
            assert shifted[-1] == sequence[self.pos - 2]
            draft = sequence[self.pos - 1 : self.pos - 1 + k]
            return draft[:hits] + [77] * (len(draft) - hits if len(draft) > hits else 0)

    class Target:
        position = 2

        def ask(self, op, **kwargs):
            if op == "start":
                return {"tokens": sequence[:1], "prompt": [1, 2], "h": None}
            accepted = []
            for t in kwargs["tokens"]:
                if accepted and accepted[-1] != t:
                    break
                assert t == sequence[self.position - 2]
                assert t != eos
                self.position += 1
                accepted.append(sequence[self.position - 2])
                if accepted[-1] == eos:
                    break
            return {"position": self.position, "tokens": accepted, "h": None}

    result = generate(Target(), Model(), {"max_new_tokens": cap}, 3)
    assert result["tokens"] == sequence[:cap]
    assert result["position"] == 1 + len(sequence[:cap])
