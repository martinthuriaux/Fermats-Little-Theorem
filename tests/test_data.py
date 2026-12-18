import numpy as np
import pytest

from fermat_mi.data import (
    TaskSpec,
    digit_weights,
    fermat_residue,
    from_digits,
    make_dataset,
    order,
    to_digits,
)


@pytest.mark.parametrize("p", [5, 7, 11, 13])
def test_power_labels_are_modular_powers(p):
    data = make_dataset(TaskSpec("power", p, 3))
    assert data.labels.tolist() == [pow(int(a), int(k), p) for a, k in zip(data.a, data.k)]


@pytest.mark.parametrize("p", [5, 7, 11, 13])
def test_labels_obey_fermat(p):
    data = make_dataset(TaskSpec("power", p, 3))
    r = fermat_residue(data.k, p)
    assert data.labels.tolist() == [pow(int(a), int(x), p) for a, x in zip(data.a, r)]


def test_worked_example_from_readme():
    spec = TaskSpec("power", 7, 4)
    assert spec.encode(3, 2026).tolist() == [[13, 2, 0, 2, 6, 10]]
    assert spec.label(3, 2026).tolist() == [4]
    assert spec.position_names() == ["a", "d3", "d2", "d1", "d0", "="]


def test_digit_weights_examples():
    assert digit_weights(6, 4) == [4, 4, 4, 1]  # power, p = 7
    assert digit_weights(10, 4) == [0, 0, 0, 1]  # power, p = 11
    assert digit_weights(12, 4) == [4, 4, 10, 1]  # power, p = 13
    assert digit_weights(7, 4) == [6, 2, 3, 1]  # product control, p = 7
    assert TaskSpec("power", 7, 4).rule_digit_weights() == [4, 4, 4, 1]
    assert TaskSpec("product", 7, 4).rule_digit_weights() == [6, 2, 3, 1]


@pytest.mark.parametrize("m", [4, 6, 7, 10, 12])
def test_digit_weights_give_k_mod_m(m):
    k = np.arange(10_000)
    w = np.array(digit_weights(m, 4))
    assert np.array_equal((to_digits(k, 4) * w).sum(-1) % m, k % m)


def test_digits_roundtrip():
    k = np.arange(1000)
    assert np.array_equal(from_digits(to_digits(k, 3)), k)


def test_orders_mod_7():
    assert [order(a, 7) for a in range(1, 7)] == [1, 3, 6, 3, 6, 2]


@pytest.mark.parametrize("task", ["power", "product", "mul", "add"])
def test_encode_decode_roundtrip(task):
    spec = TaskSpec(task, 7, 3)
    data = make_dataset(spec)
    a, k = spec.decode(data.tokens)
    assert np.array_equal(a, data.a) and np.array_equal(k, data.k)


def test_vocabulary_and_shapes():
    spec = TaskSpec("power", 7, 4)
    data = make_dataset(spec)
    assert (spec.d_vocab, spec.d_vocab_out, spec.n_ctx) == (17, 7, 6)
    assert data.tokens.shape == (6 * 10_000, 6)
    assert data.tokens.min() >= 0 and data.tokens.max() < spec.d_vocab
    assert (data.tokens[:, -1] == 10).all()
    assert len(spec.token_names()) == spec.d_vocab


def test_exponent_split():
    data = make_dataset(TaskSpec("power", 7, 3), frac_train=0.3, seed=1)
    assert data.split == "exponent"
    train, test = set(data.train_idx.tolist()), set(data.test_idx.tolist())
    assert train.isdisjoint(test) and len(train | test) == len(data)
    k_train, k_test = set(data.k[data.train_idx].tolist()), set(data.k[data.test_idx].tolist())
    assert k_train.isdisjoint(k_test)  # test exponents never appear in training
    assert len(k_train) == 300  # 30% of the 1000 exponents ...
    assert len(data.train_idx) == 6 * 300  # ... each with every base


def test_split_depends_only_on_seed():
    spec = TaskSpec("power", 7, 3)
    a, b, c = make_dataset(spec, seed=3), make_dataset(spec, seed=3), make_dataset(spec, seed=4)
    assert np.array_equal(a.train_idx, b.train_idx)
    assert not np.array_equal(a.train_idx, c.train_idx)


def test_product_and_add():
    prod = make_dataset(TaskSpec("product", 7, 3))
    assert np.array_equal(prod.labels, (prod.a * prod.k) % 7)
    add = make_dataset(TaskSpec("add", 113), frac_train=0.3)
    assert add.split == "pair" and add.tokens.shape == (113 * 113, 3)
    assert np.array_equal(add.labels, (add.a + add.k) % 113)
    assert len(add.train_idx) == round(0.3 * 113 * 113)


def test_bad_arguments():
    with pytest.raises(ValueError):
        TaskSpec("power", 9)  # not prime
    with pytest.raises(ValueError):
        TaskSpec("sqrt", 7)
    with pytest.raises(ValueError):
        make_dataset(TaskSpec("add", 7), split="exponent")
    with pytest.raises(ValueError):
        make_dataset(TaskSpec("power", 7, 2), frac_train=1.0)


def test_mul_one_token_each():
    spec = TaskSpec("mul", 7)
    data = make_dataset(spec, frac_train=0.5, seed=3)
    assert len(data) == 36 and data.split == "pair" and len(data.train_idx) == 18
    assert spec.d_vocab == 13 and spec.eq_token == 12 and spec.n_ctx == 3
    # b -> b - 1, a -> (p - 1) + (a - 1): the first and second factors never share a token
    assert set(data.tokens[:, 1]) == set(range(6)) and set(data.tokens[:, 0]) == set(range(6, 12))
    assert np.array_equal(data.labels, (data.a * data.k) % 7)
    # the same held-out pairs as a permutation of every (a, b) pair, a first
    perm = np.random.default_rng(3).permutation(36)
    assert np.array_equal(data.train_idx, np.sort(perm[:18]))
