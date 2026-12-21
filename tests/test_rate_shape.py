"""rate_shape.fits tells lognormal, gamma and normal rates apart."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "example" / "ensemble"))

from rate_shape import fits  # noqa: E402


def test_fits_pick_the_family_that_drew_the_rates():
    g = torch.Generator().manual_seed(0)
    n = 4000
    logn = torch.exp(0.8 * torch.randn(n, generator=g, dtype=torch.float64))
    gam = torch.distributions.Gamma(torch.tensor(2.0), torch.tensor(2.0)).sample((n,))
    norm = 1 + 0.1 * torch.randn(n, generator=g, dtype=torch.float64)
    assert fits(logn.tolist())["best"] == "lognormal"
    assert fits(gam.tolist())["best"] == "gamma"
    assert fits(norm.tolist())["best"] == "normal"
    f = fits(logn.tolist())
    assert abs(f["log_skew"]) < 0.15 and abs(f["log_exkurt"]) < 0.3
    assert abs(f["log10_sd"] - 0.8 / 2.302585) < 0.02


def test_silent_neurons_are_counted_apart():
    r = [0.0] * 10 + torch.exp(torch.randn(90, dtype=torch.float64)).tolist()
    assert abs(fits(r)["silent"] - 0.1) < 1e-9
