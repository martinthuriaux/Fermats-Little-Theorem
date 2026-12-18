import pandas as pd

from fermat_mi.experiments import Results, planned_runs, run_state, runs_table, spread, train_runs


def test_planned_runs():
    runs = planned_runs()
    assert len(runs) == 22 and len({r.name for r in runs}) == 22
    assert {r.condition for r in runs if r.seed == 3} == {"a·b mod 61 (one token)"}
    assert [r.name for r in planned_runs(quick=True)] == ["power_p7_s0", "product_p7_s0", "mul_p61_s0"]
    assert all(r.steps <= 50 for r in planned_runs(max_steps=50))


def test_train_skip_and_results(tmp_path):
    run = planned_runs(conditions=["a^k mod 7"], max_steps=20)[0]
    assert run_state(tmp_path / run.name) == "missing"
    train_runs([run], tmp_path, device="cpu", verbose=False)
    assert run_state(tmp_path / run.name) == "complete"
    table = runs_table([run], tmp_path)
    assert table.loc[0, "state"] == "complete" and table.loc[0, "step"] == 20
    store = Results(tmp_path / "results")
    assert not store.has("demo", tmp_path / run.name)
    store.add("demo", tmp_path / run.name, [{"m": 2, "x": 0.5}, {"m": 3, "x": 0.7}])
    assert store.has("demo", tmp_path / run.name)
    assert list(store.table("demo")["x"]) == [0.5, 0.7]
    assert not Results(tmp_path / "results", redo=True).has("demo", tmp_path / run.name)


def test_spread():
    assert spread([0.991, 0.999]) == "0.99–1.00" and spread([0.5]) == "0.50" and spread([]) == "–"
