import numpy as np
import pytest

from fermat_mi.clock import Clock, base_group, digits_needed, groups_of, prime_power_parts


def test_clock_of_7():
    clock = Clock(7)
    assert clock.g == 3 and clock.numbers == [1, 3, 2, 6, 4, 5] and clock.mods == [2, 3]
    assert clock.pos[4] == 4 and clock.position((0, 1)) == 4  # 3^2026 = 4 sits at position 4
    assert [clock.order(a) for a in range(1, 7)] == [1, 3, 6, 3, 6, 2]
    assert clock.values(6, 3) == 1 and clock.values(2, 2) == 1 and clock.values(3, 3) == 3
    assert not clock.needs(6, 3) and clock.needs(6, 2)


@pytest.mark.parametrize("p,mods", [(7, [2, 3]), (11, [2, 5]), (13, [4, 3]), (17, [16]), (31, [2, 3, 5]),
                                    (61, [4, 3, 5])])
def test_small_clocks(p, mods):
    clock = Clock(p)
    assert clock.mods == mods == prime_power_parts(p - 1)
    for c in range(p - 1):  # the CRT table gives back every position from its residues
        assert clock.position([c % m for m in mods]) == c
    assert sorted(clock.numbers) == list(range(1, p))


def test_digits_needed():
    assert [digits_needed(m) for m in (1, 2, 4, 5, 8, 16, 10)] == [0, 1, 2, 1, 3, 4, 1]
    assert digits_needed(3) is None and digits_needed(6) is None


def test_groups_at_17_and_31():
    clock = Clock(17)
    assert base_group(clock, 16) == "needs the last digit"
    assert {b for b in range(1, 17) if base_group(clock, b) == "needs the last 2 digits"} == {4, 13}
    assert {b for b in range(1, 17) if base_group(clock, b) == "needs the last 3 digits"} == {2, 8, 9, 15}
    assert sum(base_group(clock, b) == "needs the last 4 digits" for b in range(1, 17)) == 8
    sizes = {g: len(b) for g, b in groups_of(31).items()}
    assert sizes == {"needs nothing": 1, "needs the last digit": 9, "needs k mod 3 (all four digits)": 20}
    assert list(groups_of(31)) == ["needs nothing", "needs the last digit", "needs k mod 3 (all four digits)"]
