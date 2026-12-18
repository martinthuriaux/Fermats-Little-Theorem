import numpy as np
import pytest
import torch

from fermat_mi import interventions as iv
from fermat_mi.analysis import Run
from fermat_mi.data import TaskSpec, make_dataset
from fermat_mi.model import ModelConfig, Transformer
from fermat_mi.readout import neuron_curves, own_residue, vote_fit
from fermat_mi.train import TrainConfig


def tiny_run(tmp_path, task="power", p=7):
    spec = TaskSpec(task, p, 2)
    data = make_dataset(spec, frac_train=0.5, seed=0)
    torch.manual_seed(0)
    model = Transformer(ModelConfig(d_vocab=spec.d_vocab, d_vocab_out=spec.d_vocab_out, n_ctx=spec.n_ctx,
                                    d_model=32, n_heads=2, d_mlp=64))
    (tmp_path / "config.json").write_text('{"created": "test"}')
    return Run(tmp_path, TrainConfig(task=task, p=p, n_digits=2), spec, data, model.eval(), 0)


@pytest.mark.parametrize("task,p", [("power", 7), ("power", 13), ("mul", 11)])
def test_answers_predicted_by_the_two_rules(tmp_path, task, p):
    sw = iv.Swapper(tiny_run(tmp_path, task, p), device="cpu")
    i, j = sw.pairs("test", "any", 500)
    for m in sw.mods:
        c_new = sw.POS[sw.predicted(m, i, j, "clock")]
        for q in sw.mods:  # the clock rule copies c mod m from j and keeps the other residues of i
            src = j if q == m else i
            assert torch.equal(c_new % q, sw.C[src] % q)
    i, j = sw.pairs("test", "same", 500)
    assert torch.equal(sw.a[i], sw.a[j])
    for m in sw.mods:  # with the same base, both rules agree
        assert torch.equal(sw.predicted(m, i, j, "clock"), sw.predicted(m, i, j, "exponent"))


def test_swapping_every_neuron_copies_the_donor(tmp_path):
    sw = iv.Swapper(tiny_run(tmp_path), device="cpu")
    i, j = sw.pairs("test", "different", 200)
    full = torch.eye(64)
    expected = sw.readout(sw.MID[i], sw.HID[j]).argmax(1)
    assert torch.equal(sw.outcome(full, i, j, "neurons"), expected)
    got = sw.mixed_answers(i, j, torch.eye(32), None)  # the whole MLP input: the donor's answer
    assert torch.equal(got, sw.readout(sw.MID[j], sw.HID[j]).argmax(1))


def test_tests_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(iv, "DAS_STEPS", 5)
    monkeypatch.setattr(iv, "N_PRACTICE", 300)
    monkeypatch.setattr(iv, "N_TEST_PAIRS", 300)
    run = tiny_run(tmp_path)
    sw = iv.Swapper(run, device="cpu")
    dirs = iv.directions(sw, "clock")
    assert {m: Q.shape for m, Q in dirs["neurons"].items()} == {2: (64, 1), 3: (64, 2)}
    assert (tmp_path / "analysis" / "directions_clock.pt").exists()
    again = iv.directions(sw, "clock")  # read back from the file
    assert torch.allclose(again["input"][3], dirs["input"][3])
    same = iv.directions(sw, "same_base")
    kept = iv.keep_only(sw, dirs)
    assert kept["n_directions"] == 3 and set(kept["kept"]) == set(range(1, 7))
    assert set(iv.same_base_swaps(sw, same)) == {2, 3}
    assert set(iv.cross_base_swaps(sw, same)[3]) == {"clock", "exponent", "exponent_if_clock"}
    erased = iv.erase(sw, dirs)
    assert erased[3]["chance"] == pytest.approx(1 / 3)  # bases 2, 3, 4 and 5 need c mod 3, which takes 3 values
    assert set(iv.two_sites(sw, dirs)[2]) == {"input", "neurons"}
    assert neuron_curves(sw).shape == (6, 64)
    assert set(own_residue(sw, dirs["neurons"])) == {2, 3}
    fit = vote_fit(sw)
    assert 0 <= fit["accuracy"] <= 1 and set(fit["tables"]) == {2, 3}
    assert set(iv.probes(run, mods=(2, 3), n_train=100, n_test=100, steps=5)) == {2, 3}
