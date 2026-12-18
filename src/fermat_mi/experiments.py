"""Every model the blog post uses, how to train the missing ones, and where the test results are kept.

    from fermat_mi.experiments import planned_runs, train_runs, runs_table
    runs = planned_runs()                 # 22 runs: a^k mod p for five primes, and two controls
    train_runs(runs, "runs")              # trains only what is missing; run it again after an interruption
    runs_table(runs, "runs")              # state and accuracy on unseen problems of each run
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

from .analysis import list_checkpoints, load_metrics
from .data import TaskSpec, make_dataset
from .model import ModelConfig, Transformer
from .train import TrainConfig, cross_entropy, resolve_device, train


@dataclass(frozen=True)
class RunSpec:
    """One training run: a task, a prime and a seed, with the settings used for the post."""

    condition: str  # e.g. "a^k mod 7"
    task: str
    p: int
    seed: int
    steps: int
    frac_train: float = 0.3
    eval_every: int = 20
    ckpt_every: int = 1_000
    until: float = 0.0  # stop early once accuracy on unseen problems has held at or above this for `hold` steps
    hold: int = 2_000

    @property
    def name(self) -> str:
        return f"{self.task}_p{self.p}_s{self.seed}"

    def config(self, out_dir, device: str = "auto", verbose_every: Optional[int] = None) -> TrainConfig:
        return TrainConfig(
            task=self.task,
            p=self.p,
            frac_train=self.frac_train,
            seed=self.seed,
            steps=self.steps,
            until=self.until,
            hold=self.hold,
            eval_every=self.eval_every,
            ckpt_every=self.ckpt_every,
            print_every=verbose_every or max(self.steps // 5, self.eval_every),
            out_dir=str(out_dir),
            run_name=self.name,
            device=device,
        )


# condition: (task, p, seeds, steps, extra settings). The settings of the runs in the post.
CONDITIONS = {
    "a^k mod 7": ("power", 7, (0, 1, 2), 3_000, {}),
    "a^k mod 11": ("power", 11, (0, 1, 2), 4_000, {}),
    "a^k mod 13": ("power", 13, (0, 1, 2), 5_000, {}),
    "a^k mod 17": ("power", 17, (0, 1, 2), 8_000, {}),
    "a^k mod 31": ("power", 31, (0, 1, 2), 6_000, {}),
    # Same inputs, but the answer depends on k mod 7, not k mod 6: the control for the probes of Finding 1.
    # It trains until accuracy on unseen problems has held at 99% for 2,000 steps (at most 40,000 steps).
    "a·k mod 7 (control)": ("product", 7, (0, 1, 2), 40_000,
                            dict(until=0.99, hold=2_000, eval_every=100, ckpt_every=5_000)),
    # a·b mod 61 with one token per factor: a model that does not split its clock, the control of Figure 7.
    "a·b mod 61 (one token)": ("mul", 61, (0, 1, 2, 3), 40_000, dict(frac_train=0.5, eval_every=100, ckpt_every=5_000)),
}
QUICK = {"a^k mod 7": (0,), "a·k mod 7 (control)": (0,), "a·b mod 61 (one token)": (0,)}


def planned_runs(quick: bool = False, conditions: Optional[Iterable[str]] = None,
                 max_steps: Optional[int] = None) -> List[RunSpec]:
    """The runs of the post. quick=True: one seed of a^k mod 7 and of each control only, to try the notebook out.
    max_steps caps the training steps (only to test the code: the models then do not learn the task)."""
    out = []
    for cond, (task, p, seeds, steps, extra) in CONDITIONS.items():
        if conditions is not None and cond not in conditions:
            continue
        if quick:
            if cond not in QUICK:
                continue
            seeds = QUICK[cond]
        for s in seeds:
            out.append(RunSpec(cond, task, p, s, min(steps, max_steps) if max_steps else steps, **extra))
    return out


def run_state(run_dir) -> str:
    """'missing', 'incomplete' (training was interrupted) or 'complete'."""
    run_dir = Path(run_dir)
    if not (run_dir / "config.json").exists() or not list_checkpoints(run_dir):
        return "missing"
    meta = json.loads((run_dir / "config.json").read_text())
    if meta.get("finished"):
        return "complete"
    last = list_checkpoints(run_dir)[-1]  # runs trained before the "finished" flag existed
    return "complete" if last >= meta["train_config"]["steps"] else "incomplete"


def time_per_step(spec: RunSpec, device: str = "auto", repeats: int = 3) -> float:
    """Seconds per training step for this run's task and prime on this device, measured on a few steps."""
    dev = resolve_device(device)
    task = TaskSpec(spec.task, spec.p)
    data = make_dataset(task, spec.frac_train, seed=spec.seed)
    torch.manual_seed(0)
    model = Transformer(ModelConfig(d_vocab=task.d_vocab, d_vocab_out=task.d_vocab_out, n_ctx=task.n_ctx)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    x = torch.as_tensor(data.tokens[data.train_idx], device=dev)
    y = torch.as_tensor(data.labels[data.train_idx], device=dev)

    def step():
        loss = cross_entropy(model.last_logits(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    step()  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        step()
    per_step = (time.perf_counter() - t0) / repeats
    # evaluating on every train and test problem every eval_every steps costs about this much more
    n_all = len(data.tokens)
    return per_step * (1 + n_all / (3 * len(data.train_idx) * spec.eval_every))


def estimate_minutes(runs: List[RunSpec], out_dir, device: str = "auto") -> Dict[str, float]:
    """Rough training time, in minutes, of each run that is not complete yet (one timing per task and prime)."""
    per_step: Dict[tuple, float] = {}
    out = {}
    for r in runs:
        if run_state(Path(out_dir) / r.name) == "complete":
            continue
        key = (r.task, r.p)
        if key not in per_step:
            per_step[key] = time_per_step(r, device)
        out[r.name] = per_step[key] * r.steps / 60
    return out


def train_runs(runs: List[RunSpec], out_dir, device: str = "auto", verbose: bool = True) -> None:
    """Train every run that is not complete. A complete run is skipped; an interrupted one is trained again from
    step 0 (its checkpoints keep no optimiser state). Interrupting this function loses only the run in progress."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for i, r in enumerate(runs, 1):
        run_dir = out_dir / r.name
        state = run_state(run_dir)
        head = f"[{i}/{len(runs)}] {r.name} ({r.condition})"
        if state == "complete":
            if verbose:
                print(f"{head}: already trained", flush=True)
            continue
        if verbose:
            print(f"{head}: training{' again from step 0' if state == 'incomplete' else ''}", flush=True)
        t0 = time.perf_counter()
        train(r.config(out_dir, device), overwrite=True, verbose=verbose)
        if verbose:
            acc = load_metrics(run_dir)[-1]["test_acc"]
            print(f"{head}: done in {(time.perf_counter() - t0) / 60:.1f} min; accuracy on unseen problems {acc:.4f}",
                  flush=True)
    if verbose:
        print(f"all runs trained ({(time.perf_counter() - t_all) / 60:.1f} min in this session)")


def runs_table(runs: List[RunSpec], out_dir):
    """One row per run: state, last step and accuracy on unseen problems (a pandas DataFrame)."""
    import pandas as pd

    rows = []
    for r in runs:
        run_dir = Path(out_dir) / r.name
        state = run_state(run_dir)
        row = {"condition": r.condition, "run": r.name, "seed": r.seed, "state": state}
        if state != "missing" and (run_dir / "metrics.jsonl").exists():
            last = load_metrics(run_dir)[-1]
            meta = json.loads((run_dir / "config.json").read_text())
            row.update(step=last["step"], acc_unseen=round(last["test_acc"], 4),
                       minutes=round(meta.get("train_seconds", float("nan")) / 60, 1))
        rows.append(row)
    return pd.DataFrame(rows)


def available(runs: List[RunSpec], out_dir, condition: Optional[str] = None) -> List[RunSpec]:
    """The complete runs, optionally of one condition."""
    return [r for r in runs if (condition is None or r.condition == condition)
            and run_state(Path(out_dir) / r.name) == "complete"]


def analysis_device() -> torch.device:
    """CUDA if there is one, else the CPU. The tests use float64 in places, which Apple's MPS does not support."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Results:
    """Test results, one CSV per test in ``folder``, one row per run. A row is reused only if it was computed on
    the same training of the run (same creation time), so retraining a run recomputes its tests."""

    def __init__(self, folder, redo: bool = False) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.redo = redo

    def _path(self, test: str) -> Path:
        return self.folder / f"{test}.csv"

    def table(self, test: str):
        import pandas as pd

        path = self._path(test)
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["run", "trained"])

    @staticmethod
    def trained(run_dir) -> str:
        return json.loads((Path(run_dir) / "config.json").read_text()).get("created", "")

    def has(self, test: str, run_dir) -> bool:
        if self.redo:
            return False
        t = self.table(test)
        hit = t[t["run"] == Path(run_dir).name]
        return len(hit) > 0 and str(hit["trained"].iloc[0]) == self.trained(run_dir)

    def add(self, test: str, run_dir, rows: List[dict]) -> None:
        """Replace the rows of this run in the test's table."""
        import pandas as pd

        name, trained = Path(run_dir).name, self.trained(run_dir)
        new = pd.DataFrame([{"run": name, "trained": trained, **row} for row in rows])
        t = self.table(test)
        t = t[t["run"] != name]
        (pd.concat([t, new], ignore_index=True) if len(t) else new).to_csv(self._path(test), index=False)


def spread(values, fmt: str = ".2f") -> str:
    """'lowest–highest' over seeds (or the single value)."""
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return "–"
    lo, hi = min(v), max(v)
    return format(lo, fmt) if format(lo, fmt) == format(hi, fmt) else f"{lo:{fmt}}–{hi:{fmt}}"
