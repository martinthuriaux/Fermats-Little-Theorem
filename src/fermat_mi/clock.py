"""The clock of a prime p, its small clocks, and which digits of k each base needs.

For a prime p, a primitive root g is a number whose powers g^0, ..., g^(p-2) run
through every nonzero residue mod p once. Placing the residues on a circle in that
order gives a clock with p - 1 positions; pos(a) is the position of a (its discrete
logarithm), and the answer to a^k sits at position c = pos(a) * k mod (p - 1).

By the Chinese remainder theorem, c is fixed by its residues modulo the prime-power
factors of p - 1: c mod 2 and c mod 3 at p = 7, c mod 2, 3 and 5 at p = 31, only
c mod 16 at p = 17. Each of these residues is a "small clock".

    >>> clock = Clock(7)
    >>> clock.g, clock.numbers
    (3, [1, 3, 2, 6, 4, 5])
    >>> clock.mods
    [2, 3]
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np


def prime_power_parts(n: int) -> List[int]:
    """n split into prime powers, smallest prime first: 6 -> [2, 3], 12 -> [4, 3], 16 -> [16], 60 -> [4, 3, 5]."""
    parts, q = [], 2
    while n > 1:
        if n % q == 0:
            part = 1
            while n % q == 0:
                n //= q
                part *= q
            parts.append(part)
        q += 1
    return parts


def digits_needed(modulus: int, n_digits: int = 4) -> Optional[int]:
    """How many last digits of k decide k mod ``modulus``: the smallest d with 10^d divisible by the modulus.

    None if no d <= n_digits works, e.g. for any modulus divisible by 3 (k mod 3 is the digit sum mod 3).
    """
    if modulus == 1:
        return 0
    return next((d for d in range(1, n_digits + 1) if 10**d % modulus == 0), None)


class Clock:
    """The clock of a prime p: positions 0, ..., p - 2 hold g^0, ..., g^(p-2) for the smallest primitive root g."""

    def __init__(self, p: int) -> None:
        self.p, self.n = p, p - 1
        self.mods = prime_power_parts(self.n)  # sizes of the small clocks
        self.g = next(g for g in range(2, p) if len({pow(g, c, p) for c in range(self.n)}) == self.n)
        self.numbers = [pow(self.g, c, p) for c in range(self.n)]  # position -> residue
        self.pos = [-1] + [self.numbers.index(x) for x in range(1, p)]  # residue -> position (index 0 unused)
        self.crt = np.zeros(self.mods, dtype=np.int64)  # crt[r1, r2, ...] = the position with these residues
        for c in range(self.n):
            self.crt[tuple(c % m for m in self.mods)] = c

    def order(self, a: int) -> int:
        """Multiplicative order of a: after how many steps a^k comes back to 1."""
        return self.n // math.gcd(self.pos[a], self.n)

    def values(self, a: int, m: int) -> int:
        """How many values the small clock of size m takes for base a (1: the base ignores that small clock)."""
        return m // math.gcd(self.pos[a], m)

    def needs(self, a: int, m: int) -> bool:
        return self.values(a, m) > 1

    def position(self, residues) -> int:
        """The position with these residues, one per small clock in the order of ``mods``."""
        return int(self.crt[tuple(int(r) % m for r, m in zip(residues, self.mods))])


GROUPS = [
    "needs nothing",
    "needs the last digit",
    "needs the last 2 digits",
    "needs the last 3 digits",
    "needs the last 4 digits",
    "needs k mod 3 (all four digits)",
]


def base_group(clock: Clock, a: int, n_digits: int = 4) -> str:
    """Which digits of k base a's answers depend on: nothing (base 1), the last 1 to 4 digits, or all four digits
    because the base needs k mod 3, which every digit changes (10 = 1 mod 3)."""
    o = clock.order(a)
    if o == 1:
        return "needs nothing"
    if o % 3 == 0:
        return "needs k mod 3 (all four digits)"
    d = digits_needed(o, n_digits)
    if d is None:
        return f"needs k mod {o} (all four digits)"
    return "needs the last digit" if d == 1 else f"needs the last {d} digits"


def groups_of(p: int) -> Dict[str, List[int]]:
    """The bases of a prime, grouped by base_group, in the order of GROUPS."""
    clock = Clock(p)
    out: Dict[str, List[int]] = {}
    for a in range(1, p):
        out.setdefault(base_group(clock, a), []).append(a)
    rank = {g: i for i, g in enumerate(GROUPS)}
    return dict(sorted(out.items(), key=lambda kv: rank.get(kv[0], len(GROUPS))))
