"""Train a transformer on one task, logging what is needed to study grokking.

    python -m fermat_mi.train --task power --p 7 --n-digits 4

creates runs/power_p7_d4_s0/ containing

    config.json        every setting, the model config, dataset sizes, versions
    split.npz          train/test indices, so analyses use exactly the same split
    metrics.jsonl      one line per evaluation: losses, accuracies, test accuracy
                       per base, weight norm, learning rate
    ckpts/step_*.pt    weights every --ckpt-every steps, at step 0 and at the end

Defaults follow Nanda et al. (2023): one layer, d_model 128, 4 heads, d_mlp 512,
ReLU, no LayerNorm, AdamW (lr 1e-3, weight decay 1, betas 0.9 and 0.98), full
batch, 30 percent of the data for training.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .data import SPLITS, TASKS, TaskSpec, make_dataset
from .model import ModelConfig, Transformer


def _opt(default, help: str = "", **extra):
    return field(default=default, metadata={"help": help, **extra})


@dataclass
class TrainConfig:
    # task and data
    task: str = _opt(
        "power",
        "power: a^k mod p | product: a*k mod p (control) | mul: a*b mod p, one token each | add: (a+b) mod p (Nanda et al.)",
        choices=TASKS,
    )
    p: int = _opt(7, "prime modulus")
    n_digits: int = _opt(4, "decimal digits of the exponent k (power, product)")
    frac_train: float = _opt(0.3, "fraction of the exponents (of the pairs, for add) used for training")
    split: str = _opt("auto", "exponent: test exponents never appear in training (default for power, product); pair: random pairs (default for add)", choices=SPLITS)
    seed: int = _opt(0, "seed for weight initialisation and minibatch order")
    data_seed: Optional[int] = _opt(None, "seed for the train/test split (None: use --seed)", type=int)
    # model
    n_layers: int = _opt(1, "transformer blocks")
    d_model: int = _opt(128, "width of the residual stream")
    n_heads: int = _opt(4, "attention heads per block")
    d_mlp: int = _opt(512, "hidden width of the MLP")
    act_fn: str = _opt("relu", "MLP activation", choices=("relu", "gelu"))
    normalization: bool = _opt(False, "use LayerNorm (off in Nanda et al.)")
    # optimisation
    lr: float = _opt(1e-3, "AdamW learning rate")
    wd: float = _opt(1.0, "AdamW weight decay")
    beta1: float = _opt(0.9, "AdamW beta1")
    beta2: float = _opt(0.98, "AdamW beta2")
    warmup_steps: int = _opt(10, "steps of linear learning-rate warm-up")
    steps: int = _opt(40_000, "optimisation steps (at most, with --until)")
    until: float = _opt(0.0, "stop early once test accuracy has stayed at or above this for --hold steps (0: never)")
    hold: int = _opt(2_000, "steps that test accuracy must stay at or above --until before stopping")
    batch_size: int = _opt(0, "examples per step; 0 = full batch")
    # logging
    eval_every: int = _opt(100, "evaluate on the whole train and test sets every N steps")
    ckpt_every: int = _opt(1000, "save weights every N steps")
    print_every: int = _opt(1000, "print a progress line every N steps")
    out_dir: str = _opt("runs", "parent folder of the run folders")
    run_name: str = _opt("", "run folder name (default: <task>_p<p>_d<n_digits>_s<seed>)")
    device: str = _opt("auto", "auto (cuda, else mps on Apple silicon, else cpu), cpu, cuda or mps")

    def __post_init__(self) -> None:
        if not 0 <= self.until <= 1:
            raise ValueError("until must be between 0 and 1")
        for name in ("steps", "hold", "eval_every", "ckpt_every", "print_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.run_name in (".", "..") or "/" in self.run_name or "\\" in self.run_name:
            raise ValueError("run_name must be a plain folder name")


def default_run_name(cfg: TrainConfig) -> str:
    if cfg.task in ("add", "mul"):
        name = f"{cfg.task}_p{cfg.p}_s{cfg.seed}"
    else:
        name = f"{cfg.task}_p{cfg.p}_d{cfg.n_digits}_s{cfg.seed}"
    if cfg.data_seed is not None and cfg.data_seed != cfg.seed:
        name += f"_ds{cfg.data_seed}"
    return name


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy in float64, which stays accurate when the loss gets tiny (MPS has no float64)."""
    if logits.device.type != "mps":
        logits = logits.double()
    return F.cross_entropy(logits, labels, reduction=reduction)


@torch.no_grad()
def evaluate(model: Transformer, tokens: torch.Tensor, labels: torch.Tensor, chunk: int = 8192):
    """Mean loss, accuracy and predictions, all read at the last position."""
    model.eval()
    total, preds = 0.0, []
    for i in range(0, len(tokens), chunk):
        logits = model.last_logits(tokens[i : i + chunk])
        total += cross_entropy(logits, labels[i : i + chunk], reduction="sum").item()
        preds.append(logits.argmax(-1))
    pred = torch.cat(preds)
    return total / len(tokens), (pred == labels).float().mean().item(), pred


def weight_norm(model: torch.nn.Module) -> float:
    # float32 on the device, summed in Python: MPS (Apple GPUs) has no float64
    return sum(w.detach().float().pow(2).sum().item() for w in model.parameters()) ** 0.5


def train(cfg: TrainConfig, overwrite: bool = False, verbose: bool = True) -> Path:
    """Train one model; return its run folder."""
    spec = TaskSpec(cfg.task, cfg.p, cfg.n_digits)
    data_seed = cfg.seed if cfg.data_seed is None else cfg.data_seed
    data = make_dataset(spec, cfg.frac_train, seed=data_seed, split=cfg.split)
    device = resolve_device(cfg.device)

    run_dir = Path(cfg.out_dir) / (cfg.run_name or default_run_name(cfg))
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{run_dir} already exists: pass --overwrite or choose another --run-name")
        shutil.rmtree(run_dir)
    (run_dir / "ckpts").mkdir(parents=True)

    torch.manual_seed(cfg.seed)
    model_cfg = ModelConfig(
        d_vocab=spec.d_vocab,
        d_vocab_out=spec.d_vocab_out,
        n_ctx=spec.n_ctx,
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_mlp=cfg.d_mlp,
        act_fn=cfg.act_fn,
        normalization=cfg.normalization,
    )
    model = Transformer(model_cfg).to(device)

    def on_device(x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, device=device)

    x_train, y_train = on_device(data.tokens[data.train_idx]), on_device(data.labels[data.train_idx])
    x_test, y_test = on_device(data.tokens[data.test_idx]), on_device(data.labels[data.test_idx])
    a_test = data.a[data.test_idx]
    n_train = len(data.train_idx)

    meta = {
        "train_config": asdict(cfg),
        "model_config": asdict(model_cfg),
        "task": {
            "name": spec.task,
            "p": spec.p,
            "n_digits": spec.n_digits if spec.uses_digits else None,
            "positions": spec.position_names(),
            "split": data.split,
            "data_seed": data_seed,
        },
        "n_train": int(n_train),
        "n_test": int(len(data.test_idx)),
        "n_params": model.n_params,
        "device": str(device),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    np.savez(run_dir / "split.npz", train_idx=data.train_idx, test_idx=data.test_idx)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=(cfg.beta1, cfg.beta2))
    warmup = max(cfg.warmup_steps, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 1.0))
    gen = torch.Generator().manual_seed(cfg.seed)
    bases = np.unique(a_test) if spec.task != "add" else None
    stop, since = cfg.steps, None  # with --until: the step where training stops, and since when accuracy held
    t0 = time.perf_counter()

    if verbose:
        print(
            f"{run_dir.name}: {n_train} train / {len(data.test_idx)} test examples, "
            f"{model.n_params:,} parameters, device {device}",
            flush=True,
        )

    with open(run_dir / "metrics.jsonl", "w") as metrics:

        def log(step: int) -> float:
            train_loss, train_acc, _ = evaluate(model, x_train, y_train)
            test_loss, test_acc, pred = evaluate(model, x_test, y_test)
            row = {
                "step": step,
                "lr": sched.get_last_lr()[0],
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "weight_norm": weight_norm(model),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            if bases is not None:
                hit = (pred == y_test).cpu().numpy()
                row["test_acc_by_base"] = {str(int(b)): float(hit[a_test == b].mean()) for b in bases}
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            if verbose and (step % cfg.print_every == 0 or step == cfg.steps):
                print(
                    f"step {step:>7} | train loss {train_loss:.2e} acc {train_acc:.3f} | "
                    f"test loss {test_loss:.2e} acc {test_acc:.3f} | {row['elapsed_s']:.0f} s",
                    flush=True,
                )
            return test_acc

        def save(step: int) -> None:
            torch.save({"step": step, "model": model.state_dict()}, run_dir / "ckpts" / f"step_{step:06d}.pt")

        log(0)
        save(0)
        for step in range(1, cfg.steps + 1):
            model.train()
            if 0 < cfg.batch_size < n_train:
                idx = torch.randint(n_train, (cfg.batch_size,), generator=gen).to(device)
                x, y = x_train[idx], y_train[idx]
            else:
                x, y = x_train, y_train
            loss = cross_entropy(model.last_logits(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % cfg.eval_every == 0 or step == cfg.steps:
                acc = log(step)
                if cfg.until > 0:
                    since = (step if since is None else since) if acc >= cfg.until else None
                    if since is not None and step - since >= cfg.hold:
                        stop = step
            if step % cfg.ckpt_every == 0 or step == stop:
                save(step)
            if step == stop:
                break
    meta["last_step"] = stop
    meta["finished"] = True  # written only once training has ended, so an interrupted run can be told apart
    if stop < cfg.steps:
        meta["stopped_early"] = f"test accuracy >= {cfg.until} held for {cfg.hold} steps"
    meta["train_seconds"] = round(time.perf_counter() - t0, 1)
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    if verbose and stop < cfg.steps:
        print(f"stopped at step {stop}: test accuracy held at or above {cfg.until} for {cfg.hold} steps", flush=True)
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fermat_mi.train",
        description="Train a transformer on a^k mod p (or a control task) and log checkpoints and metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for f in fields(TrainConfig):
        kwargs = {"dest": f.name, "default": f.default, "help": f.metadata.get("help", "")}
        if "choices" in f.metadata:
            kwargs["choices"] = f.metadata["choices"]
        if isinstance(f.default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = f.metadata.get("type", type(f.default))
        parser.add_argument("--" + f.name.replace("_", "-"), **kwargs)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run folder")
    return parser


def main(argv: Optional[List[str]] = None) -> Path:
    args = vars(build_parser().parse_args(argv))
    overwrite = args.pop("overwrite")
    run_dir = train(TrainConfig(**args), overwrite=overwrite)
    print(f"saved to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
