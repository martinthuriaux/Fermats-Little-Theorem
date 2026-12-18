"""When each base is learned (Finding 3), from the accuracy per base that training logs at every evaluation."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .analysis import load_metrics
from .clock import Clock, base_group, groups_of


def first_steps(run_dir, threshold: float = 0.99) -> Dict[int, Optional[int]]:
    """For each base, the first evaluated step at which its accuracy on unseen problems reaches the threshold
    (None: never)."""
    rows = load_metrics(run_dir)
    steps = np.array([r["step"] for r in rows])
    out = {}
    for b in rows[0]["test_acc_by_base"]:
        acc = np.array([r["test_acc_by_base"][b] for r in rows])
        out[int(b)] = int(steps[np.argmax(acc >= threshold)]) if (acc >= threshold).any() else None
    return out


def group_first_steps(p: int, first: Dict[int, Optional[int]]) -> Dict[str, Dict]:
    """For each group of bases (by the digits of k they need): the median first step at 99% over the bases that got
    there, how many got there, and how many bases the group has."""
    out = {}
    for group, bases in groups_of(p).items():
        reached = [first[b] for b in bases if first.get(b) is not None]
        out[group] = {"median_step": float(np.median(reached)) if reached else None,
                      "last_step": max(reached) if reached else None,
                      "reached": len(reached), "bases": len(bases)}
    return out


def group_curves(run_dir, p: int, threshold: float = 0.99) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """Steps, the share of each group's bases at or above the threshold at each step, and the overall accuracy on
    unseen problems at each step."""
    rows = load_metrics(run_dir)
    steps = np.array([r["step"] for r in rows])
    shares = {}
    for group, bases in groups_of(p).items():
        acc = np.array([[r["test_acc_by_base"][str(b)] for b in bases] for r in rows])
        shares[group] = (acc >= threshold).mean(1)
    return steps, shares, np.array([r["test_acc"] for r in rows])


def accuracy_without_k_mod_3(p: int) -> float:
    """Accuracy of a model that has every small clock except k mod 3: right on the bases that do not need k mod 3,
    and right one time in three on the others (0.56 at p = 31)."""
    clock = Clock(p)
    need3 = [b for b in range(1, p) if clock.order(b) % 3 == 0]
    return (p - 1 - len(need3) + len(need3) / 3) / (p - 1)


def plateau(run_dir, p: int, threshold: float = 0.99) -> Optional[Dict]:
    """The stretch of training after every base that needs only the last digit has reached the threshold and before
    any base that needs k mod 3 has: its first and last step and the median overall accuracy over it."""
    first = first_steps(run_dir, threshold)
    clock = Clock(p)
    last_digit = [first[b] for b in range(1, p) if base_group(clock, b) == "needs the last digit"]
    k3 = [first[b] for b in range(1, p) if clock.order(b) % 3 == 0]
    if not last_digit or not k3 or any(s is None for s in last_digit):
        return None
    start = max(last_digit)
    reached = [s for s in k3 if s is not None]
    end = min(reached) if reached else None
    rows = load_metrics(run_dir)
    inside = [r["test_acc"] for r in rows if r["step"] >= start and (end is None or r["step"] < end)]
    if not inside:
        return None
    return {"start": start, "end": end, "accuracy": float(np.median(inside)),
            "expected": accuracy_without_k_mod_3(p)}
