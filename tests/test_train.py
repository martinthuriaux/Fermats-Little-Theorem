import json

import numpy as np
import pytest
import torch

from fermat_mi.analysis import (
    attention_from_last,
    digit_sensitivity,
    list_checkpoints,
    load_metrics,
    load_run,
    summarize,
)
from fermat_mi.data import TaskSpec, make_dataset
from fermat_mi.model import ModelConfig, Transformer
from fermat_mi.train import TrainConfig, main, train


def tiny_config(tmp_path, **kwargs):
    cfg = dict(
        task="power", p=5, n_digits=2, frac_train=0.5, d_model=32, n_heads=2, d_mlp=64, lr=3e-3,
        steps=40, eval_every=10, ckpt_every=20, print_every=1000, out_dir=str(tmp_path), device="cpu",
    )
    cfg.update(kwargs)
    return TrainConfig(**cfg)


def test_training_writes_metrics_and_checkpoints(tmp_path):
    run_dir = train(tiny_config(tmp_path), verbose=False)
    rows = load_metrics(run_dir)
    assert [r["step"] for r in rows] == [0, 10, 20, 30, 40]
    assert rows[-1]["train_loss"] < rows[0]["train_loss"]
    assert set(rows[-1]["test_acc_by_base"]) == {"1", "2", "3", "4"}
    assert list_checkpoints(run_dir) == [0, 20, 40]
    meta = json.loads((run_dir / "config.json").read_text())
    assert meta["n_train"] + meta["n_test"] == 4 * 100


def test_load_run_and_first_analyses(tmp_path):
    run_dir = train(tiny_config(tmp_path), verbose=False)
    run = load_run(run_dir)
    assert run.step == 40
    rows = digit_sensitivity(run.model, run.data, run.data.test_idx)
    assert [r["name"] for r in rows] == ["a", "d1", "d0"]
    assert [r["rule_weight"] for r in rows] == [None, 2, 1]  # 10 mod 4, 1 mod 4
    att = attention_from_last(run.model, run.data.tokens[run.data.test_idx])
    assert att.shape == (2, 4) and np.allclose(att.sum(-1), 1, atol=1e-5)
    assert "test accuracy by base" in summarize(run)
    assert load_run(run_dir, step=20).step == 20


def test_ablation_bookkeeping_for_p11():
    # For p = 11 the true answer never depends on the tens or hundreds digit.
    spec = TaskSpec("power", 11, 3)
    data = make_dataset(spec)
    torch.manual_seed(0)
    model = Transformer(ModelConfig(spec.d_vocab, spec.d_vocab_out, spec.n_ctx, d_model=16, n_heads=2, d_mlp=32))
    rows = {r["name"]: r for r in digit_sensitivity(model, data, data.test_idx)}
    assert rows["d2"]["label_changed"] == 0 and rows["d1"]["label_changed"] == 0
    assert rows["d0"]["label_changed"] > 0 and rows["a"]["label_changed"] > 0


def test_refuses_to_overwrite(tmp_path):
    cfg = tiny_config(tmp_path, steps=2)
    train(cfg, verbose=False)
    with pytest.raises(FileExistsError):
        train(cfg, verbose=False)
    train(cfg, overwrite=True, verbose=False)


def test_command_line(tmp_path):
    main([
        "--task", "product", "--p", "5", "--n-digits", "2", "--d-model", "16", "--n-heads", "2",
        "--d-mlp", "32", "--steps", "5", "--eval-every", "5", "--out-dir", str(tmp_path), "--device", "cpu",
    ])
    assert (tmp_path / "product_p5_d2_s0" / "metrics.jsonl").exists()


def test_plot(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from fermat_mi.analysis import plot_training

    run_dir = train(tiny_config(tmp_path), verbose=False)
    fig, path = plot_training(run_dir)
    assert path.exists()


def test_finished_flag_and_early_stop(tmp_path):
    run_dir = train(tiny_config(tmp_path, run_name="full"), verbose=False)
    meta = json.loads((run_dir / "config.json").read_text())
    assert meta["finished"] and meta["last_step"] == 40 and "stopped_early" not in meta
    # any accuracy is >= 0.01, so it has held from step 10 and training stops at step 30 (held for 20 steps)
    run_dir = train(tiny_config(tmp_path, run_name="early", until=0.01, hold=20), verbose=False)
    meta = json.loads((run_dir / "config.json").read_text())
    assert meta["last_step"] == 30 and "stopped_early" in meta
    assert [r["step"] for r in load_metrics(run_dir)] == [0, 10, 20, 30]
    assert list_checkpoints(run_dir) == [0, 20, 30]


def test_mul_task_trains_and_logs_by_first_factor(tmp_path):
    run_dir = train(tiny_config(tmp_path, task="mul", p=7, run_name="mul"), verbose=False)
    assert set(load_metrics(run_dir)[-1]["test_acc_by_base"]) == {str(a) for a in range(1, 7)}
    run = load_run(run_dir)
    assert run.spec.task == "mul" and len(run.data) == 36
