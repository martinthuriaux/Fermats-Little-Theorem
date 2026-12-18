"""Causal tests on a trained one-layer model: distributed alignment search (DAS), swaps, keeping and erasing.

A *direction* is a fixed vector in the space of activations, and a problem's value along it is the projection of its
activations onto that vector. DAS (Geiger et al., 2024) learns a few orthonormal directions Q such that giving a
problem i the values of another problem j along them,

    h'(i) = h(i) + Q Q^T (h(j) - h(i)),

changes the model's answer the way a chosen variable would: here, one small clock (see ``clock.py``). The two sites
are the MLP input (the residual stream at "=" after attention, 128 numbers) and the neurons (the 512 ReLU outputs).

Everything here works on cached activations: the model is one layer without LayerNorm, so after the neurons the
answer scores are a fixed linear map (the readout), and after the MLP input the rest is the MLP and the readout.

Two rules say how the answer should change when problem i takes the small clock of size m from problem j:

- the *exponent rule*: the small clock holds k mod m (for one-token a*b: pos(b) mod m);
- the *clock rule*: it holds c mod m, the residue of the answer's position c = pos(a) * k.

On pairs with the same base the two agree; on pairs with different bases they do not.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .analysis import Run
from .clock import Clock

SITES = {"input": "blocks.0.hook_resid_mid", "neurons": "blocks.0.mlp.hook_post"}
RULES = ("exponent", "clock")
DAS_STEPS = 1_500  # optimisation steps of each DAS search
DAS_BATCH = 1_024
DAS_LR = 1e-2
N_PRACTICE = 20_000  # pairs of problems with training exponents, to learn directions on
N_TEST_PAIRS = 30_000  # new pairs of problems with unseen exponents, to score on
CHUNK = 8_192


class Swapper:
    """One trained model, its activations at "=" for every problem, and the answers each rule predicts.

    Works for a^k mod p with the exponent in digits (task "power") and for a*b mod p with one token per factor
    (task "mul", where the answer's position is c = pos(a) + pos(b)).
    """

    def __init__(self, run: Run, device=None, seed: int = 0) -> None:
        if run.spec.task not in ("power", "mul"):
            raise ValueError(f"swaps are defined for the tasks power and mul, not {run.spec.task!r}")
        model, data = run.model, run.data
        if model.cfg.n_layers != 1 or model.cfg.normalization:
            raise ValueError("the swaps assume one layer without LayerNorm")
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        model = model.to(self.device).eval()
        self.run, self.task, self.p, self.data, self.step = run, run.spec.task, run.spec.p, data, run.step
        self.reseed(seed)
        n_all, cfg = len(data.tokens), model.cfg
        self.MID = torch.empty(n_all, cfg.d_model, device=self.device)  # filled in place: at p = 31 the two
        self.HID = torch.empty(n_all, cfg.d_mlp, device=self.device)  # tables already take about 0.8 GB
        with torch.no_grad():
            for s in range(0, n_all, CHUNK):
                _, cache = model.run_with_cache(torch.as_tensor(data.tokens[s : s + CHUNK], device=self.device),
                                                names_filter=list(SITES.values()))
                self.MID[s : s + CHUNK] = cache[SITES["input"]][:, -1]
                self.HID[s : s + CHUNK] = cache[SITES["neurons"]][:, -1]
                del cache
        mlp = model.blocks[0].mlp
        self.W_in, self.b_in, self.act = mlp.W_in.detach(), mlp.b_in.detach(), mlp.act
        self.W_out, self.b_out, self.W_U = mlp.W_out.detach(), mlp.b_out.detach(), model.W_U.detach()
        with torch.no_grad():  # the cached parts reproduce the model
            ref = model.last_logits(torch.as_tensor(data.tokens[:512], device=self.device))
            assert torch.allclose(self.readout(self.MID[:512], self.HID[:512]), ref, atol=1e-3, rtol=1e-4)
            assert torch.allclose(self.neurons_from_input(self.MID[:512]), self.HID[:512], atol=1e-4, rtol=1e-4)
        dev = self.device
        self.a = torch.as_tensor(data.a, device=dev)
        self.k = torch.as_tensor(data.k, device=dev)
        self.answer = torch.as_tensor(data.labels, device=dev)
        self.test = torch.as_tensor(np.asarray(data.test_idx), device=dev)
        self.clock = ck = Clock(self.p)
        self.mods = ck.mods
        self.POW = torch.tensor([[pow(b, r, ck.p) for r in range(ck.n)] for b in range(ck.p)], device=dev)
        self.NUMBERS = torch.tensor(ck.numbers, device=dev)
        self.POS = torch.tensor(ck.pos, device=dev)
        self.CRT = torch.as_tensor(ck.crt, device=dev)
        if self.task == "mul":
            self.X = self.POS[self.k]  # the second factor's own position
            self.C = (self.POS[self.a] + self.X) % ck.n
        else:
            self.X = self.k
            self.C = self.POS[self.a] * self.k % ck.n
        assert (self.NUMBERS[self.C] == self.answer).all(), "c should be the answer's position on every problem"

    # ------------------------------------------------------------------ basics
    def reseed(self, seed: int) -> None:
        """Fresh random generators, so that each test gives the same result whatever ran before it."""
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)

    def readout(self, mid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Answer scores from the MLP input (through the skip connection) and the neurons (through W_out)."""
        return (mid + h @ self.W_out + self.b_out) @ self.W_U

    def neurons_from_input(self, mid: torch.Tensor) -> torch.Tensor:
        return self.act(mid @ self.W_in + self.b_in)

    def dims(self, site: str) -> int:
        return (self.HID if site == "neurons" else self.MID).shape[1]

    def predicted(self, m: int, i: torch.Tensor, j: torch.Tensor, rule: str = "clock") -> torch.Tensor:
        """Problem i's answer after it takes the small clock of size m from problem j, under the rule."""
        n = self.clock.n
        x = self.X if rule == "exponent" else self.C
        r = self.CRT[tuple(x[j] % q if q == m else x[i] % q for q in self.mods)]
        if rule == "clock":
            return self.NUMBERS[r]
        if self.task == "mul":
            return self.NUMBERS[(self.POS[self.a[i]] + r) % n]
        return self.POW[self.a[i], r]

    def pairs(self, split: str, kind: str, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """n random pairs (i, j) of 'train' or 'test' problems, with the 'same', a 'different' or 'any' base."""
        idx = np.asarray(self.data.train_idx if split == "train" else self.data.test_idx)
        a = self.data.a
        i = self.rng.choice(idx, n)
        if kind == "same":
            j = np.empty(n, dtype=np.int64)
            for b in np.unique(a[i]):
                sel = a[i] == b
                j[sel] = self.rng.choice(idx[a[idx] == b], sel.sum())
        else:
            j = self.rng.choice(idx, n)
            if kind == "different":
                bad = a[j] == a[i]
                while bad.any():
                    j[bad] = self.rng.choice(idx, bad.sum())
                    bad = a[j] == a[i]
        return torch.as_tensor(i, device=self.device), torch.as_tensor(j, device=self.device)

    def patched(self, Q: torch.Tensor, i: torch.Tensor, j: torch.Tensor, site: str = "neurons") -> torch.Tensor:
        """Answer scores for problem i after it takes problem j's values along the directions Q at the site."""
        if site == "neurons":
            h = self.HID[i] + ((self.HID[j] - self.HID[i]) @ Q) @ Q.T
            return self.readout(self.MID[i], h)
        mid = self.MID[i] + ((self.MID[j] - self.MID[i]) @ Q) @ Q.T
        return self.readout(mid, self.neurons_from_input(mid))

    def outcome(self, Q, i, j, site: str = "neurons") -> torch.Tensor:
        with torch.no_grad():
            return torch.cat([self.patched(Q, i[s : s + CHUNK], j[s : s + CHUNK], site).argmax(1)
                              for s in range(0, len(i), CHUNK)])

    def score(self, got: torch.Tensor, y: torch.Tensor, i: torch.Tensor) -> float:
        """Among the pairs whose answer the rule says should change, the share that end with exactly its answer."""
        should = y != self.answer[i]
        return (got[should] == y[should]).float().mean().item() if should.any() else float("nan")

    def learn(self, y: torch.Tensor, n_dirs: int, i, j, site: str = "neurons") -> torch.Tensor:
        """DAS: n_dirs orthonormal directions at the site that make the swap give the answers y on the pairs."""
        A = torch.randn(self.dims(site), n_dirs, generator=self.gen).to(self.device).requires_grad_(True)
        opt = torch.optim.Adam([A], lr=DAS_LR)
        for _ in range(DAS_STEPS):
            sel = torch.randint(len(i), (DAS_BATCH,), generator=self.gen).to(self.device)
            Q = torch.linalg.qr(A)[0]
            loss = F.cross_entropy(self.patched(Q, i[sel], j[sel], site), y[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return torch.linalg.qr(A.detach())[0]

    def learned_dirs(self, m: int, kind: str = "same", rule: str = "exponent", site: str = "neurons") -> torch.Tensor:
        """m - 1 directions for the small clock of size m, learned on practice pairs of training problems."""
        i, j = self.pairs("train", kind, N_PRACTICE)
        return self.learn(self.predicted(m, i, j, rule), m - 1, i, j, site)

    def swap_score(self, Q, m: int, kind: str = "different", rule: str = "clock", site: str = "neurons") -> float:
        i, j = self.pairs("test", kind, N_TEST_PAIRS)
        return self.score(self.outcome(Q, i, j, site), self.predicted(m, i, j, rule), i)

    def random_dirs(self, n_dirs: int, site: str = "neurons") -> torch.Tensor:
        return torch.linalg.qr(torch.randn(self.dims(site), n_dirs, generator=self.gen).to(self.device))[0]

    def donors(self, kind: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Every test problem, in order, with a random problem that has the 'same' or a 'different' base."""
        a, t = self.data.a, np.asarray(self.data.test_idx)
        j = np.empty(len(t), dtype=np.int64)
        for b in np.unique(a[t]):
            sel = a[t] == b
            pool = np.flatnonzero(a == b) if kind == "same" else np.flatnonzero(a != b)
            j[sel] = self.rng.choice(pool, sel.sum())
        return torch.as_tensor(t, device=self.device), torch.as_tensor(j, device=self.device)

    def mixed_answers(self, base_idx, donor_idx, Q_input=None, Q_neurons=None) -> torch.Tensor:
        """Answers when problem base_idx takes problem donor_idx's values along Q_input at the MLP input (the MLP is
        then run again) and along Q_neurons at the neurons."""
        out = []
        with torch.no_grad():
            for s in range(0, len(base_idx), CHUNK):
                i, j = base_idx[s : s + CHUNK], donor_idx[s : s + CHUNK]
                mid = self.MID[i]
                if Q_input is not None:
                    mid = mid + ((self.MID[j] - mid) @ Q_input) @ Q_input.T
                    h = self.neurons_from_input(mid)
                else:
                    h = self.HID[i]
                if Q_neurons is not None:
                    h = h + ((self.HID[j] - h) @ Q_neurons) @ Q_neurons.T
                out.append(self.readout(mid, h).argmax(1))
        return torch.cat(out)

    def accuracy_by_base(self, got: torch.Tensor, whose: torch.Tensor) -> Dict[int, float]:
        """Accuracy base by base, for answers `got` that should be the answers of problems `whose`."""
        right = (got == self.answer[whose]).cpu().numpy()
        a = self.a[whose].cpu().numpy()
        return {int(b): float(right[a == b].mean()) for b in np.unique(a)}


# ---------------------------------------------------------------------- directions, learned once and saved
def _trained(run: Run) -> str:
    return json.loads((Path(run.run_dir) / "config.json").read_text()).get("created", "")


def directions(sw: Swapper, which: str, redo: bool = False, seed: int = 0) -> Dict:
    """The small clocks' DAS directions, saved in <run>/analysis/ so that later tests reuse them.

    which="clock": m - 1 directions per small clock at the MLP input and at the neurons, learned on pairs of
        problems with any two bases, aiming at the clock rule. Used to keep, erase and compare sites.
        Returns {"input": {m: Q}, "neurons": {m: Q}}.
    which="same_base": m - 1 directions per small clock at the neurons, learned on pairs with the same base
        (where both rules agree). Used for the same-base and cross-base swaps. Returns {"neurons": {m: Q}}.
    """
    path = Path(sw.run.run_dir) / "analysis" / f"directions_{which}.pt"
    if path.exists() and not redo:
        saved = torch.load(path, map_location=sw.device, weights_only=True)
        if saved.get("trained") == _trained(sw.run):
            return saved["dirs"]
    sw.reseed(seed)
    if which == "clock":
        dirs = {site: {m: sw.learned_dirs(m, "any", "clock", site) for m in sw.mods} for site in ("input", "neurons")}
    elif which == "same_base":
        dirs = {"neurons": {m: sw.learned_dirs(m, "same", "exponent", "neurons") for m in sw.mods}}
    else:
        raise ValueError(f"which must be 'clock' or 'same_base', not {which!r}")
    path.parent.mkdir(exist_ok=True)
    torch.save({"trained": _trained(sw.run), "dirs": {s: {m: Q.cpu() for m, Q in d.items()} for s, d in dirs.items()}},
               path)
    return dirs


def stack(dirs: Dict[int, torch.Tensor]) -> torch.Tensor:
    """One orthonormal basis for the directions of all small clocks together."""
    return torch.linalg.qr(torch.cat(list(dirs.values()), 1))[0]


# ---------------------------------------------------------------------- the tests
def keep_only(sw: Swapper, dirs: Dict, seed: int = 2) -> Dict:
    """Each test problem keeps only its values along the small clocks' directions; everything else comes from a
    problem with another base. At the MLP input first (then the MLP is run again), then at the neurons, because the
    skip connection carries the MLP input straight to the readout. Baseline: as many random directions."""
    sw.reseed(seed)
    Qi, Qn = stack(dirs["input"]), stack(dirs["neurons"])
    test, other = sw.donors("different")
    # the other-base problem is the base of the mix and takes the test problem's values along the directions
    kept = sw.accuracy_by_base(sw.mixed_answers(other, test, Qi, Qn), test)
    rand = sw.accuracy_by_base(
        sw.mixed_answers(other, test, sw.random_dirs(Qi.shape[1], "input"), sw.random_dirs(Qn.shape[1])), test)
    return {"n_directions": Qn.shape[1], "kept": kept, "random": rand}


def same_base_swaps(sw: Swapper, dirs: Dict, seed: int = 3) -> Dict[int, Dict[str, float]]:
    """Swap one small clock between new pairs of unseen problems with the same base, along its directions learned on
    same-base pairs; and along as many random directions."""
    sw.reseed(seed)
    return {m: {"swap": sw.swap_score(dirs["neurons"][m], m, "same", "clock"),
                "random": sw.swap_score(sw.random_dirs(m - 1), m, "same", "clock")} for m in sw.mods}


def cross_base_swaps(sw: Swapper, dirs: Dict, seed: int = 4) -> Dict[int, Dict[str, float]]:
    """The same-base directions used unchanged on pairs with different bases, scored under each rule. A model that
    follows the clock rule exactly would score 1 under it and, under the exponent rule, only the share of pairs on
    which the two rules agree ('exponent_if_clock')."""
    sw.reseed(seed)
    out = {}
    for m in sw.mods:
        i, j = sw.pairs("test", "different", N_TEST_PAIRS)
        got = sw.outcome(dirs["neurons"][m], i, j)
        y_clock, y_exp = sw.predicted(m, i, j, "clock"), sw.predicted(m, i, j, "exponent")
        out[m] = {"clock": sw.score(got, y_clock, i), "exponent": sw.score(got, y_exp, i),
                  "exponent_if_clock": sw.score(y_clock, y_exp, i)}
    return out


def erase(sw: Swapper, dirs: Dict, seed: int = 5) -> Dict[int, Dict[str, float]]:
    """Erase one small clock: every test problem takes a random same-base problem's values along that clock's
    directions (MLP input, then neurons). Bases that need the clock should fall to chance (1 over the number of
    values it takes for them); bases that ignore it should stay right."""
    sw.reseed(seed)
    test, same = sw.donors("same")
    out = {}
    for m in sw.mods:
        acc = sw.accuracy_by_base(sw.mixed_answers(test, same, dirs["input"][m], dirs["neurons"][m]), test)
        need = [b for b in acc if sw.clock.needs(b, m)]
        ignore = [b for b in acc if not sw.clock.needs(b, m)]
        out[m] = {"need": float(np.mean([acc[b] for b in need])) if need else float("nan"),
                  "ignore": float(np.mean([acc[b] for b in ignore])) if ignore else float("nan"),
                  "chance": float(np.mean([1 / sw.clock.values(b, m) for b in need])) if need else float("nan")}
    return out


def two_sites(sw: Swapper, dirs: Dict, seed: int = 6) -> Dict[int, Dict[str, float]]:
    """Swap each small clock between new pairs of unseen problems with different bases, either at the MLP input
    (the MLP and readout then run on the changed input) or at the neurons; score under the clock rule."""
    sw.reseed(seed)
    return {m: {site: sw.swap_score(dirs[site][m], m, "different", "clock", site) for site in ("input", "neurons")}
            for m in sw.mods}


# ---------------------------------------------------------------------- probes
def probes(run: Run, mods=(2, 3, 6, 7), n_train: int = 6_000, n_test: int = 10_000, seed: int = 0,
           steps: int = 300, device=None) -> Dict[int, float]:
    """Linear probes for k mod m on the neurons at "=", all bases together: fitted on problems with training
    exponents, scored on problems with unseen exponents. Returns {m: accuracy}."""
    device = torch.device(device) if device is not None else next(run.model.parameters()).device
    model, d = run.model.to(device).eval(), run.data
    rng = np.random.default_rng(seed)
    tr = rng.choice(d.train_idx, min(n_train, len(d.train_idx)), replace=False)
    te = rng.choice(d.test_idx, min(n_test, len(d.test_idx)), replace=False)
    idx = np.concatenate([tr, te])
    with torch.no_grad():
        _, cache = model.run_with_cache(torch.as_tensor(d.tokens[idx], device=device), names_filter=SITES["neurons"])
    X = cache[SITES["neurons"]][:, -1].float()
    Xtr, Xte = X[: len(tr)], X[len(tr):]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    out = {}
    for m in mods:
        y = torch.as_tensor(d.k[idx] % m, device=device)
        ytr, yte = y[: len(tr)], y[len(tr):]
        W = torch.zeros(X.shape[1], m, device=device, requires_grad=True)
        b = torch.zeros(m, device=device, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=0.05)
        for _ in range(steps):
            loss = F.cross_entropy(Xtr @ W + b, ytr) + 1e-4 * (W**2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[m] = ((Xte @ W + b).argmax(1) == yte).float().mean().item()
    return out
