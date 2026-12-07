"""Load a trained run and make first-pass checks.

    python -m fermat_mi.analysis runs/power_p11_d4_s0 [--step 5000] [--plot]

prints train and test accuracy, test accuracy for each base, which inputs the
model's answer depends on (resample ablation, set beside what the true rule
depends on), and where the "=" position attends. --plot saves the training
curves to <run>/training.png.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .data import TaskData, TaskSpec, make_dataset, order
from .model import ModelConfig, Transformer
from .train import TrainConfig


@dataclass
class Run:
    run_dir: Path
    cfg: TrainConfig
    spec: TaskSpec
    data: TaskData
    model: Transformer
    step: int


def list_checkpoints(run_dir) -> List[int]:
    """Steps at which weights were saved, in order."""
    return sorted(int(f.stem.split("_")[1]) for f in (Path(run_dir) / "ckpts").glob("step_*.pt"))


def load_metrics(run_dir) -> List[dict]:
    with open(Path(run_dir) / "metrics.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(run_dir, step: Optional[int] = None, device: str = "cpu") -> Run:
    """Model (at ``step``, default the last checkpoint) and the exact dataset and split it was trained on."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "config.json").read_text())
    cfg = TrainConfig(**meta["train_config"])
    spec = TaskSpec(cfg.task, cfg.p, cfg.n_digits)
    data_seed = cfg.seed if cfg.data_seed is None else cfg.data_seed
    data = make_dataset(spec, cfg.frac_train, seed=data_seed, split=cfg.split)
    split_file = run_dir / "split.npz"
    if split_file.exists():
        saved = np.load(split_file)
        if not (np.array_equal(saved["train_idx"], data.train_idx) and np.array_equal(saved["test_idx"], data.test_idx)):
            raise RuntimeError(
                f"the split rebuilt from {run_dir / 'config.json'} differs from {split_file}: "
                "the data code has changed since this run was trained"
            )
    steps = list_checkpoints(run_dir)
    if not steps:
        raise FileNotFoundError(f"no checkpoints in {run_dir / 'ckpts'}")
    if step is None:
        step = steps[-1]
    elif step not in steps:
        raise ValueError(f"no checkpoint at step {step}; saved steps: {steps}")
    state = torch.load(run_dir / "ckpts" / f"step_{step:06d}.pt", map_location=device, weights_only=True)
    model = Transformer(ModelConfig(**meta["model_config"]))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return Run(run_dir, cfg, spec, data, model, int(state["step"]))


@torch.no_grad()
def predict(model: Transformer, tokens, chunk: int = 8192) -> np.ndarray:
    """Predicted answer (argmax at the last position) for each token sequence."""
    device = next(model.parameters()).device
    tokens = np.asarray(tokens)
    out = [
        model(torch.as_tensor(tokens[i : i + chunk], device=device))[:, -1].argmax(-1).cpu().numpy()
        for i in range(0, len(tokens), chunk)
    ]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def accuracy(model: Transformer, data: TaskData, idx) -> float:
    return float(np.mean(predict(model, data.tokens[idx]) == data.labels[idx]))


def accuracy_by_base(model: Transformer, data: TaskData, idx) -> Dict[int, float]:
    hit = predict(model, data.tokens[idx]) == data.labels[idx]
    a = data.a[idx]
    return {int(b): float(hit[a == b].mean()) for b in np.unique(a)}


def digit_sensitivity(model: Transformer, data: TaskData, idx, seed: int = 0, max_examples: int = 20_000) -> List[dict]:
    """Resample ablation of each input position (power and product tasks).

    For each position except "=", replace the token by a different random value
    (another base, or another digit) and report, over the examples:

      model_changed  fraction of examples where the model's answer changes
      label_changed  fraction where the true answer changes
      acc_after      accuracy of the model on the modified inputs
      rule_weight    weight of that digit in k mod (p-1) for power, k mod p for
                     product (None for the base); 0 means the true rule ignores it

    A model that computes the true rule has model_changed close to label_changed
    at every position.
    """
    spec = data.spec
    if not spec.uses_digits:
        raise ValueError("digit_sensitivity needs a digit task (power or product)")
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    if len(idx) > max_examples:
        idx = rng.choice(idx, size=max_examples, replace=False)
    tokens, a, k, labels = data.tokens[idx], data.a[idx], data.k[idx], data.labels[idx]
    pred = predict(model, tokens)
    weights = spec.rule_digit_weights()
    names = spec.position_names()
    rows = []
    for pos in range(spec.n_ctx - 1):
        new_a, new_k = a.copy(), k.copy()
        if pos == 0:  # another base, uniformly among the other p - 2
            new_a = (a - 1 + rng.integers(1, spec.p - 1, size=len(a))) % (spec.p - 1) + 1
            weight = None
        else:  # another digit at this position
            place = spec.n_digits - pos  # position 1 is the most significant digit
            old = tokens[:, pos]
            new = (old + rng.integers(1, 10, size=len(a))) % 10
            new_k = k + (new - old) * 10**place
            weight = weights[pos - 1]
        new_labels = spec.label(new_a, new_k)
        new_pred = predict(model, spec.encode(new_a, new_k))
        rows.append(
            {
                "position": pos,
                "name": names[pos],
                "rule_weight": weight,
                "model_changed": float(np.mean(new_pred != pred)),
                "label_changed": float(np.mean(new_labels != labels)),
                "acc_after": float(np.mean(new_pred == new_labels)),
            }
        )
    return rows


@torch.no_grad()
def attention_from_last(model: Transformer, tokens, layer: int = 0, chunk: int = 8192) -> np.ndarray:
    """Mean attention from the last position ("=") to every position: shape (n_heads, n_ctx)."""
    name = f"blocks.{layer}.attn.hook_pattern"
    device = next(model.parameters()).device
    tokens = np.asarray(tokens)
    total, n = None, 0
    for i in range(0, len(tokens), chunk):
        batch = torch.as_tensor(tokens[i : i + chunk], device=device)
        _, cache = model.run_with_cache(batch, names_filter=name)
        part = cache[name][:, :, -1, :].sum(0)
        total = part if total is None else total + part
        n += len(batch)
    return (total / n).cpu().numpy()


def summarize(run: Run, seed: int = 0) -> str:
    spec, data, model = run.spec, run.data, run.model
    what = f"{spec.task}, p = {spec.p}" + (f", {spec.n_digits} digits" if spec.uses_digits else "")
    lines = [
        f"{run.run_dir}  at step {run.step}  ({what})",
        f"train accuracy {accuracy(model, data, data.train_idx):.4f}   "
        f"test accuracy {accuracy(model, data, data.test_idx):.4f}   "
        f"({len(data.train_idx)} train / {len(data.test_idx)} test examples, split by {data.split})",
    ]
    if not spec.uses_digits:
        return "\n".join(lines)

    lines += ["", "test accuracy by base (multiplicative order of a mod p in brackets)"]
    by_base = accuracy_by_base(model, data, data.test_idx)
    lines.append("  " + "   ".join(f"a={b} ({order(b, spec.p)}): {acc:.3f}" for b, acc in by_base.items()))

    lines += [
        "",
        "resample ablation on test examples: one input changed to a different random value",
        f"  rule weight = weight of the digit in k mod {spec.rule_modulus}; 0 means the true answer ignores that digit",
        f"  {'input':>5} {'rule weight':>12} {'model answer changes':>21} {'true answer changes':>20} {'accuracy after':>15}",
    ]
    for r in digit_sensitivity(model, data, data.test_idx, seed=seed):
        w = "-" if r["rule_weight"] is None else str(r["rule_weight"])
        lines.append(
            f"  {r['name']:>5} {w:>12} {r['model_changed']:>21.3f} {r['label_changed']:>20.3f} {r['acc_after']:>15.3f}"
        )

    names = spec.position_names()
    for layer in range(model.cfg.n_layers):
        att = attention_from_last(model, data.tokens[data.test_idx], layer=layer)
        lines += ["", f"attention from '=' in layer {layer}, mean over test examples"]
        lines.append("  head" + "".join(f"{n:>7}" for n in names))
        for h, row in enumerate(att):
            lines.append(f"  {h:>4}" + "".join(f"{v:7.3f}" for v in row))
    return "\n".join(lines)


def plot_training(run_dir, out_path=None):
    """Loss, accuracy and per-base test accuracy against training step (log scale).

    Bases with the same multiplicative order share a colour. Returns (figure, path).
    """
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    rows = [r for r in load_metrics(run_dir) if r["step"] > 0]
    meta = json.loads((run_dir / "config.json").read_text())
    p = meta["train_config"]["p"]
    steps = [r["step"] for r in rows]
    per_base = bool(rows) and "test_acc_by_base" in rows[0]
    test_label = "test (unseen exponents)" if meta["task"]["split"] == "exponent" else "test"

    ncols = 3 if per_base else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.3 * ncols, 3.4), constrained_layout=True)
    ax = axes[0]
    ax.plot(steps, [r["train_loss"] for r in rows], label="train")
    ax.plot(steps, [r["test_loss"] for r in rows], label=test_label)
    ax.set(xscale="log", yscale="log", xlabel="training step", ylabel="cross-entropy loss")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(steps, [r["train_acc"] for r in rows], label="train")
    ax.plot(steps, [r["test_acc"] for r in rows], label=test_label)
    ax.set(xscale="log", xlabel="training step", ylabel="accuracy", ylim=(-0.02, 1.02))
    ax.legend(frameon=False)
    if per_base:
        ax = axes[2]
        bases = sorted(rows[0]["test_acc_by_base"], key=int)
        orders = {b: order(int(b), p) for b in bases}
        colour = {o: plt.get_cmap("tab10")(i % 10) for i, o in enumerate(sorted(set(orders.values())))}
        styles = ["-", "--", ":", "-."]
        seen: Dict[int, int] = {}
        for b in bases:
            o = orders[b]
            style = styles[seen.get(o, 0) % len(styles)]
            seen[o] = seen.get(o, 0) + 1
            ax.plot(steps, [r["test_acc_by_base"][b] for r in rows], style, color=colour[o], label=f"a={b} (order {o})")
        ax.set(xscale="log", xlabel="training step", ylabel="test accuracy", ylim=(-0.02, 1.02))
        ax.legend(frameon=False, fontsize="small", ncol=2 if len(bases) > 6 else 1)
    fig.suptitle(run_dir.name)
    out_path = Path(out_path) if out_path else run_dir / "training.png"
    fig.savefig(out_path, dpi=150)
    return fig, out_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fermat_mi.analysis", description="First-pass checks on a trained run.")
    parser.add_argument("run_dir")
    parser.add_argument("--step", type=int, default=None, help="checkpoint step (default: the last)")
    parser.add_argument("--plot", action="store_true", help="save training curves to <run_dir>/training.png")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0, help="seed for the resample ablation")
    args = parser.parse_args(argv)
    print(summarize(load_run(args.run_dir, step=args.step, device=args.device), seed=args.seed))
    if args.plot:
        import matplotlib.pyplot as plt

        fig, path = plot_training(args.run_dir)
        plt.close(fig)
        print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
