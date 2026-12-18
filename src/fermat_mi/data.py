"""Synthetic datasets for the Fermat-MI experiments.

Four tasks, each a function of two operands:

    power    a^k mod p      main task. By Fermat's little theorem the answer
                            depends on k only through k mod (p - 1).
    product  a*k mod p      control task. Depends on k through k mod p.
    mul      a*b mod p      control with one token per operand, a and b from 1
                            to p - 1 (each operand has its own tokens).
    add      (a + b) mod p  reproduction of Nanda et al. (2023); both operands
                            are single tokens.

For power and product the exponent k is written in base 10, most significant
digit first, zero-padded to ``n_digits``. With n_digits = 4, 3^2026 mod 7 is

    position   0      1   2   3   4   5
    token      a=3    2   0   2   6   =        label 4

and the model gives its answer at the last position ("=").

Labels are computed by direct modular exponentiation (Python's ``pow``), never
through the theorem, so nothing in the data pipeline assumes the rule under test.

Token ids for power/product: 0-9 are the digits, 10 is "=", and 11 + (a - 1) is
the base a, for a = 1, ..., p-1. For add: 0, ..., p-1 are the numbers, p is "=".
For mul: b - 1 for the second operand, (p - 1) + (a - 1) for the first, 2(p - 1)
for "=".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

TASKS = ("power", "product", "mul", "add")
DIGIT_TASKS = ("power", "product")
SPLITS = ("auto", "exponent", "pair")
EQ_TOKEN = 10  # "=" in the digit vocabulary
BASE_OFFSET = 11  # the base a is token BASE_OFFSET + (a - 1)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def order(a: int, p: int) -> int:
    """Multiplicative order of a mod p: the smallest t >= 1 with a^t = 1 (mod p)."""
    a = int(a) % p
    if a == 0:
        raise ValueError("a must not be divisible by p")
    t, x = 1, a
    while x != 1:
        x = x * a % p
        t += 1
    return t


def fermat_residue(k, p: int):
    """k mod (p - 1). Fermat: a^k = a^(k mod (p-1)) (mod p) whenever p does not divide a."""
    return np.asarray(k) % (p - 1)


def digit_weights(modulus: int, n_digits: int) -> List[int]:
    """10^j mod ``modulus`` for each digit position j, most significant digit first.

    Since k = sum_j d_j 10^j, we have k mod m = (sum_j d_j * w_j) mod m with
    w_j = 10^j mod m. With m = p - 1 these are the digit weights that Fermat's
    little theorem implies for a^k mod p:

        digit_weights(6, 4)  == [4, 4, 4, 1]    # p = 7
        digit_weights(10, 4) == [0, 0, 0, 1]    # p = 11: only the units digit matters
        digit_weights(12, 4) == [4, 4, 10, 1]   # p = 13
    """
    return [pow(10, j, modulus) for j in range(n_digits - 1, -1, -1)]


def to_digits(k, n_digits: int) -> np.ndarray:
    """Base-10 digits of k, most significant first: shape (..., n_digits)."""
    k = np.asarray(k, dtype=np.int64)
    powers = 10 ** np.arange(n_digits - 1, -1, -1, dtype=np.int64)
    return (k[..., None] // powers) % 10


def from_digits(digits) -> np.ndarray:
    """Inverse of ``to_digits``."""
    digits = np.asarray(digits, dtype=np.int64)
    powers = 10 ** np.arange(digits.shape[-1] - 1, -1, -1, dtype=np.int64)
    return (digits * powers).sum(-1)


@dataclass(frozen=True)
class TaskSpec:
    """Which task, which prime, how many digits; knows the vocabulary and layout."""

    task: str = "power"
    p: int = 7
    n_digits: int = 4

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {self.task!r}")
        if self.p < 3 or not is_prime(self.p):
            raise ValueError(f"p must be an odd prime, got {self.p}")
        if self.task in DIGIT_TASKS and self.n_digits < 1:
            raise ValueError("n_digits must be at least 1")

    @property
    def uses_digits(self) -> bool:
        return self.task in DIGIT_TASKS

    @property
    def eq_token(self) -> int:
        if self.task == "mul":
            return 2 * (self.p - 1)
        return EQ_TOKEN if self.uses_digits else self.p

    @property
    def d_vocab(self) -> int:
        if self.task == "mul":
            return 2 * (self.p - 1) + 1
        return BASE_OFFSET + (self.p - 1) if self.uses_digits else self.p + 1

    @property
    def d_vocab_out(self) -> int:
        return self.p

    @property
    def n_ctx(self) -> int:
        return self.n_digits + 2 if self.uses_digits else 3

    @property
    def bases(self) -> np.ndarray:
        """Values of the first operand: 1..p-1 for power/product/mul, 0..p-1 for add."""
        return np.arange(self.p) if self.task == "add" else np.arange(1, self.p)

    @property
    def second_operands(self) -> np.ndarray:
        """Values of the second operand: 0..10^n_digits - 1 for power/product, 1..p-1 for mul, 0..p-1 for add."""
        if self.task == "mul":
            return np.arange(1, self.p)
        return np.arange(10**self.n_digits) if self.uses_digits else np.arange(self.p)

    @property
    def rule_modulus(self) -> int:
        """Modulus through which k enters the answer: p - 1 for power (Fermat), p otherwise."""
        return self.p - 1 if self.task == "power" else self.p

    def rule_digit_weights(self) -> List[int]:
        """Weight of each digit of k in the true rule, most significant first."""
        if not self.uses_digits:
            raise ValueError("only power and product have digit inputs")
        return digit_weights(self.rule_modulus, self.n_digits)

    def base_token(self, a) -> np.ndarray:
        a = np.asarray(a, dtype=np.int64)
        if self.task == "mul":
            return (self.p - 1) + (a - 1)
        return BASE_OFFSET + (a - 1) if self.uses_digits else a

    def encode(self, a, k) -> np.ndarray:
        """Token sequences for operand arrays a, k: shape (N, n_ctx)."""
        a = np.atleast_1d(np.asarray(a, dtype=np.int64))
        k = np.atleast_1d(np.asarray(k, dtype=np.int64))
        eq = np.full((len(a), 1), self.eq_token, dtype=np.int64)
        if self.uses_digits:
            return np.concatenate([self.base_token(a)[:, None], to_digits(k, self.n_digits), eq], axis=1)
        if self.task == "mul":
            return np.concatenate([self.base_token(a)[:, None], (k - 1)[:, None], eq], axis=1)
        return np.concatenate([a[:, None], k[:, None], eq], axis=1)

    def decode(self, tokens) -> Tuple[np.ndarray, np.ndarray]:
        """Operands (a, k) from token sequences."""
        tokens = np.atleast_2d(np.asarray(tokens, dtype=np.int64))
        if self.uses_digits:
            return tokens[:, 0] - BASE_OFFSET + 1, from_digits(tokens[:, 1 : 1 + self.n_digits])
        if self.task == "mul":
            return tokens[:, 0] - (self.p - 1) + 1, tokens[:, 1] + 1
        return tokens[:, 0], tokens[:, 1]

    def label(self, a, k) -> np.ndarray:
        """Ground-truth answers, computed directly (the theorem is not used)."""
        a = np.atleast_1d(np.asarray(a, dtype=np.int64))
        k = np.atleast_1d(np.asarray(k, dtype=np.int64))
        if self.task == "power":
            return np.array([pow(int(x), int(y), self.p) for x, y in zip(a, k)], dtype=np.int64)
        if self.task in ("product", "mul"):
            return (a * k) % self.p
        return (a + k) % self.p

    def position_names(self) -> List[str]:
        if self.uses_digits:
            return ["a"] + [f"d{j}" for j in range(self.n_digits - 1, -1, -1)] + ["="]
        return ["a", "b", "="]

    def token_names(self) -> List[str]:
        if self.uses_digits:
            return [str(d) for d in range(10)] + ["="] + [f"a={a}" for a in range(1, self.p)]
        if self.task == "mul":
            return [f"b={b}" for b in range(1, self.p)] + [f"a={a}" for a in range(1, self.p)] + ["="]
        return [str(x) for x in range(self.p)] + ["="]


@dataclass
class TaskData:
    """Every example of a task, with a train/test split.

    ``a`` and ``k`` hold the operands of each row (for add, ``k`` holds b).
    """

    spec: TaskSpec
    tokens: np.ndarray  # (N, n_ctx) int64
    labels: np.ndarray  # (N,) int64
    a: np.ndarray  # (N,) first operand: the base, for power
    k: np.ndarray  # (N,) second operand: the exponent, for power
    train_idx: np.ndarray
    test_idx: np.ndarray
    split: str

    def __len__(self) -> int:
        return len(self.labels)


def make_dataset(spec: TaskSpec, frac_train: float = 0.3, seed: int = 0, split: str = "auto") -> TaskData:
    """All (a, k) pairs of a task, split into train and test.

    split="exponent" (default for power/product) puts a random ``frac_train`` of
    the exponents in training, each with every base; the test exponents never
    appear in training, so the model can only answer them by finding a rule.
    split="pair" (default for mul and add, as in Nanda et al.) splits random pairs.
    """
    if not 0 < frac_train < 1:
        raise ValueError("frac_train must be between 0 and 1")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "auto":
        split = "exponent" if spec.uses_digits else "pair"
    if split == "exponent" and not spec.uses_digits:
        raise ValueError("split='exponent' needs a digit task (power or product)")

    grid_a, grid_k = np.meshgrid(spec.bases, spec.second_operands, indexing="ij")
    a, k = grid_a.ravel().astype(np.int64), grid_k.ravel().astype(np.int64)
    rng = np.random.default_rng(seed)
    if split == "exponent":
        ks = spec.second_operands
        n_train = int(round(frac_train * len(ks)))
        if not 0 < n_train < len(ks):
            raise ValueError("frac_train leaves the train or test set empty")
        is_train = np.isin(k, rng.permutation(ks)[:n_train])
    else:
        n_train = int(round(frac_train * len(a)))
        if not 0 < n_train < len(a):
            raise ValueError("frac_train leaves the train or test set empty")
        is_train = np.zeros(len(a), dtype=bool)
        is_train[rng.permutation(len(a))[:n_train]] = True
    return TaskData(
        spec=spec,
        tokens=spec.encode(a, k),
        labels=spec.label(a, k),
        a=a,
        k=k,
        train_idx=np.flatnonzero(is_train),
        test_idx=np.flatnonzero(~is_train),
        split=split,
    )
