"""Tests of the readout (Finding 5): do the neurons keep the small clocks apart, and does the readout add one vote
per small clock?

Mixing. A neuron's *curve* is its mean activation over the unseen problems whose answer sits at each position c.
A neuron that reads one small clock has a curve that depends only on c mod m; a sum of such curves, one per small
clock, can describe any neuron that never combines two small clocks. What such a sum cannot describe is the part
of the curves that *mixes* small clocks. (This is the same as splitting each curve into waves by a discrete Fourier
transform and adding up the waves whose period needs two or more small clocks.)

Votes. If each small clock votes, then moving the neurons along one small clock's directions changes each answer's
score by an amount that depends only on that answer's own residue, pos(y) mod m. And the scores, averaged over the
problems at each position, should be fitted by one bias per answer plus one table V_m[c mod m, pos(y) mod m] per
small clock.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from .interventions import Swapper


def neuron_curves(sw: Swapper) -> torch.Tensor:
    """Mean activation of each neuron over the unseen problems at each position c: shape (p - 1, d_mlp), float64."""
    n, t = sw.clock.n, sw.test
    c = sw.C[t].cpu()
    sums = torch.zeros(n, sw.HID.shape[1], dtype=torch.float64)
    for s in range(0, len(t), 8192):  # in chunks, to keep memory low at large primes
        sums.index_add_(0, c[s : s + 8192], sw.HID[t[s : s + 8192]].double().cpu())
    counts = torch.bincount(c, minlength=n).double()
    return sums / counts.clamp(min=1)[:, None]


def mixing_parts(curves: torch.Tensor, mods: List[int]):
    """Split curves (positions x neurons) into the best sum of one curve per small clock, and the rest (the part
    that mixes small clocks). Both are returned with the curves' mean removed."""
    curves = torch.as_tensor(curves, dtype=torch.float64)
    n = curves.shape[0]
    crt = np.zeros(mods, dtype=np.int64)
    for c in range(n):
        crt[tuple(c % m for m in mods)] = c
    T = curves[torch.as_tensor(crt)]  # (m1, m2, ..., neurons): the same curves, indexed by residues
    T = T - T.reshape(n, -1).mean(0)
    axes = list(range(len(mods)))
    additive = torch.zeros_like(T)
    for ax in axes:
        others = [o for o in axes if o != ax]
        additive = additive + (T.mean(dim=others, keepdim=True) if others else T)
    rest = T - additive
    order = torch.as_tensor(crt.reshape(-1)).argsort()
    return additive.reshape(n, -1)[order], rest.reshape(n, -1)[order]


def mixing_share(curves: torch.Tensor, mods: List[int]) -> float:
    """Share of the neurons' variation with c (summed over neurons) in the part that mixes small clocks."""
    additive, rest = mixing_parts(curves, mods)
    total = (additive**2).sum() + (rest**2).sum()
    return float((rest**2).sum() / total) if total > 0 else float("nan")


def mixing_chance(mods: List[int]) -> float:
    """The share a curve with no structure would put in the mixing part: the number of mixing components over all
    components, (n - 1 - sum(m - 1)) / (n - 1) with n = prod(m). 0.40 at p = 7, 0.44 at 11, 0.55 at 13, 0.76 at 31."""
    n = int(np.prod(mods))
    return (n - 1 - sum(m - 1 for m in mods)) / (n - 1)


def grouped_r2(E: torch.Tensor, groups: torch.Tensor):
    """Share of the spread of E's rows (one per answer) that their group means explain, and those means."""
    E = E - E.mean(0)
    k = int(groups.max()) + 1
    sums = torch.zeros(k, E.shape[1], dtype=E.dtype, device=E.device).index_add_(0, groups, E)
    means = sums / torch.bincount(groups, minlength=k).clamp(min=1).to(E.dtype)[:, None]
    return float(1 - ((E - means[groups]) ** 2).sum() / (E**2).sum()), means[groups]


def own_residue(sw: Swapper, dirs_neurons: Dict[int, torch.Tensor]) -> Dict[int, Dict[str, float]]:
    """For each small clock: how moving the neurons along its directions changes the answer scores (through W_out
    and W_U, each direction scaled by how much the activations spread along it), and the share of that change that
    the answers' own residues pos(y) mod m explain. 'chance': what effects unrelated to the residue would give."""
    ys = torch.arange(1, sw.p, device=sw.device)
    pos_y = sw.POS[ys]
    M = sw.W_out @ sw.W_U
    out = {}
    for m, Q in dirs_neurons.items():
        Q = Q.to(sw.device)
        spread = torch.cat([sw.HID[sw.test[s : s + 8192]] @ Q for s in range(0, len(sw.test), 8192)]).std(0)
        E = ((Q.T @ M)[:, ys].T * spread).double()  # answers x directions
        share, means = grouped_r2(E, pos_y % m)
        out[m] = {"share": share, "chance": (m - 1) / (len(ys) - 1),
                  "size": float(((means - means.mean(0)) ** 2).sum(1).mean().sqrt())}
    return out


def vote_fit(sw: Swapper, shuffle: bool = False, seed: int = 0) -> Dict:
    """Fit the answer scores on unseen problems with one bias per answer plus one vote table per small clock, then
    answer each problem with the highest fitted score. shuffle=True gives the answers wrong positions first.

    Returns: 'accuracy' of the votes alone; 'explained', the share of the scores' spread that the votes explain
    divided by the share that c explains at all; and the vote 'tables'."""
    ck, p, t = sw.clock, sw.p, sw.test
    n = ck.n
    with torch.no_grad():
        L = torch.cat([sw.readout(sw.MID[t[s : s + 8192]], sw.HID[t[s : s + 8192]])[:, 1:]
                       for s in range(0, len(t), 8192)]).double().cpu()
    L = L - L.mean(1, keepdim=True)  # scores of the answers 1..p-1, centred within each problem
    c = sw.C[t].cpu()
    pos_y = np.array(ck.pos[1:])
    if shuffle:
        pos_y = pos_y[np.random.default_rng(seed).permutation(p - 1)]
    counts = torch.bincount(c, minlength=n).double()
    T = torch.zeros(n, p - 1, dtype=torch.float64).index_add_(0, c, L) / counts.clamp(min=1)[:, None]
    ss_total = ((L - L.mean(0)) ** 2).sum().item()
    ss_within = ((L - T[c]) ** 2).sum().item()
    cc, yy = np.repeat(np.arange(n), p - 1), np.tile(np.arange(p - 1), n)  # one row per (position, answer)
    X = np.concatenate([np.eye(p - 1)[yy]] + [np.eye(m * m)[(cc % m) * m + pos_y[yy] % m] for m in ck.mods], 1)
    w = np.sqrt(counts.numpy()[cc])
    beta = np.linalg.lstsq(X * w[:, None], T.numpy().reshape(-1) * w, rcond=None)[0]
    fit = torch.as_tensor((X @ beta).reshape(n, p - 1))
    ss_votes = ss_within + (counts[:, None] * (T - fit) ** 2).sum().item()
    tables, at = {}, p - 1
    for m in ck.mods:
        V = beta[at : at + m * m].reshape(m, m)
        at += m * m
        tables[m] = V - V.mean(0, keepdims=True) - V.mean(1, keepdims=True) + V.mean()
    answers = torch.arange(1, p)[fit[c].argmax(1)]
    ceiling = 1 - ss_within / ss_total
    return {"accuracy": float((answers == sw.answer[t].cpu()).float().mean()),
            "explained": (1 - ss_votes / ss_total) / ceiling if ceiling > 0 else float("nan"),
            "tables": tables}
