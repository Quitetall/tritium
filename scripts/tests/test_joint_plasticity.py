import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joint_plasticity as j
from joint_results import detection


def test_replay_exposure():
    for age in (0, 25, 60, 500):
        for p in (0.0, 0.2, 1.0):
            n, r = j.control(age, p)
            assert j.FLOOR <= n <= j.CAP
            for arm in j.REPLAY:
                k, v = j.replay(arm, n, r)
                assert abs(k * v - n * r) <= 512


def test_detector_direction_and_cooldown():
    batch = torch.ones(8, 65, dtype=torch.long)
    for arm, expected in [("loss", True), ("up", False), ("off", False)]:
        d = j.Detector()
        d.observe(0, 4.0, batch, arm)
        assert d.observe(30, 2.0, batch, arm)[0] == expected
        if expected:
            assert not d.observe(35, 7.0, batch, arm)[0]
    d = j.Detector()
    d.observe(0, 4.0, batch, "joint")
    assert d.observe(30, 4.0, batch + 1, "joint")[0]


def test_reversal_rank():
    old = torch.zeros((2, 256), dtype=torch.int8)
    x = j.Evidence(j.pack(old), torch.arange(2))
    x.update(old, old + 1)
    final = old + 1
    final[0] = 0
    x.update(old + 1, final)
    assert x.pressure() == 1 / 3
    assert x.rank(old, final, False)[0] < x.rank(old, final, False)[1]


def test_schedule_and_hits():
    assert len({tuple(j.lengths(s)) for s in (91, 92, 93)}) == 3
    assert detection([65, 80, 95, 110, 125], [64, 65, 154, 250, 350]) == (1, 2, 2)


def test_retention_and_reopening():
    order = torch.tensor([2, 1, 3, 0])
    keep = j.select(torch.tensor([1, 2]), 1, order, torch.tensor([2.0, 1.0]))
    assert keep.tolist() == [1]
    assert j.select(keep, 3, order, None).tolist() == [1, 2, 3]


def test_window_waits_for_disjoint_samples_and_resets():
    detector = j.Window()
    x = torch.ones(8, 65, dtype=torch.long)
    for _ in range(40):
        assert not detector.observe(x)[0]
    assert detector.observe(2 * x)[0]
    assert not detector.history
    for _ in range(40):
        assert not detector.observe(2 * x)[0]
    assert detector.observe(x)[0]


def test_campaign_inventory(tmp_path):
    from joint_campaign import commands

    runs = [
        item
        for s in range(91, 103)
        for item in commands(tmp_path, tmp_path, tmp_path, tmp_path, s)
    ]
    assert len(runs) == len({p for p, _ in runs}) == 93
    seen = set()
    for p, cmd in runs:
        if "--reference" in cmd:
            assert Path(cmd[-1]) in seen
        seen.add(p)
