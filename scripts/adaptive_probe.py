"""Online projected descent control with disjoint train/probe streams."""

import torch


def project(train, probe, score, order, first):
    """Use agreement of two independent gradients as a local loss-change estimate."""
    if train.shape != probe.shape or train.ndim != 2 or len(score) != len(train):
        raise ValueError("invalid paired gradients")
    gain = (train * probe).mean(1)
    if not torch.isfinite(gain).all():
        raise ValueError("nonfinite agreement")
    score.lerp_(gain, 1.0 if first else 0.2)
    n = len(order)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(n)
    evidence = torch.empty_like(order)
    evidence[torch.argsort(score, descending=True, stable=True)] = torch.arange(n)
    priority = torch.argsort(4 * ranks + evidence, stable=True)
    sizes = torch.tensor([max(1, round(n * f / 100)) for f in (2, 4, 6, 8, 10)])
    objective = score[priority].double().cumsum(0)[sizes - 1] / sizes.double().sqrt()
    return priority, int(sizes[objective.argmax()]), objective.tolist()
