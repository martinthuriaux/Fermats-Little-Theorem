import math

import numpy as np
import pytest
import torch

from fermat_mi.clock import Clock
from fermat_mi.readout import grouped_r2, mixing_chance, mixing_share


def fourier_mixing_share(curves, mods):
    """The same share computed as in the write-up: waves whose period needs two or more small clocks."""
    n = curves.shape[0]
    E = np.abs(np.fft.rfft(curves - curves.mean(0), axis=0)[1:]) ** 2
    freqs = np.arange(1, n // 2 + 1)
    E = E * np.array([1.0 if 2 * f == n else 2.0 for f in freqs])[:, None]
    mixed = [not any(m % (n // math.gcd(int(f), n)) == 0 for m in mods) for f in freqs]
    return E[mixed].sum() / E.sum()


@pytest.mark.parametrize("p", [7, 11, 13, 31, 61])
def test_mixing_share_matches_the_fourier_definition(p):
    mods = Clock(p).mods
    curves = np.random.default_rng(p).normal(size=(p - 1, 20))
    assert mixing_share(torch.as_tensor(curves), mods) == pytest.approx(fourier_mixing_share(curves, mods), abs=1e-9)


def test_mixing_chance():
    got = [round(mixing_chance(Clock(p).mods), 2) for p in (7, 11, 13, 31, 61)]
    assert got == [0.40, 0.44, 0.55, 0.76, 0.85]
    assert mixing_chance(Clock(17).mods) == 0


def test_curves_that_add_small_clocks_do_not_mix():
    c = np.arange(30)
    curves = np.stack([np.cos(2 * np.pi * c / 2) + 0.5 * np.sin(2 * np.pi * c / 3), np.sin(2 * np.pi * 2 * c / 5)], 1)
    assert mixing_share(torch.as_tensor(curves), [2, 3, 5]) < 1e-20
    one_position = np.zeros((30, 1))
    one_position[1] = 1.0  # fires at a single position: mostly mixing
    assert mixing_share(torch.as_tensor(one_position), [2, 3, 5]) == pytest.approx(22 / 29, abs=1e-9)


def test_grouped_r2():
    E = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]], dtype=torch.float64)
    share, means = grouped_r2(E, torch.tensor([0, 0, 1, 1]))
    assert share == pytest.approx(1.0) and torch.allclose(means, E)
    share, _ = grouped_r2(E, torch.tensor([0, 1, 0, 1]))
    assert share == pytest.approx(0.0)
