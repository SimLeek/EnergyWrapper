import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "example" / "ensemble"))

from energywrap.scan_energy import ScanEnergy, ScanSite  # noqa: E402
from self_tune import ActorCritic  # noqa: E402


def _ac(**kw):
    en = ScanEnergy([ScanSite(nn.Identity(), mean=1.0)])
    return ActorCritic(en, 3, {"mean": (1.0, 0.1, 10.0)}, window=2, **kw)


def _feed(ac, losses):
    for v in losses:
        for _ in range(ac.window):
            ac.step(torch.full((3,), v))


def test_reset_on_a_task_change_restores_exploration_and_critic():
    ac = _ac(reset_ratio=4.0, sigma_floor=0.05)
    _feed(ac, [1e-3] * 300)
    ac.log_sigma.fill_(-3.0)  # exploration collapsed during the quiet task
    assert int(ac.resets.sum()) == 0  # a steady (or falling) loss never resets
    _feed(ac, [0.7])  # the loss jumps: a new task
    assert int(ac.resets.sum()) == 3
    assert torch.allclose(ac.log_sigma.exp(), torch.full_like(ac.log_sigma, 0.3))
    assert float(ac.w.abs().max()) == 0.0


def test_sigma_floor_and_mu_leak():
    ac = _ac(sigma_floor=0.2, mu_leak=0.5)
    ac.mu.fill_(1.5)
    ac.log_sigma.fill_(-5.0)
    _feed(ac, [0.5, 0.5, 0.5])
    assert float(ac.log_sigma.exp().min()) >= 0.2 - 1e-6
    assert float(ac.mu.abs().max()) < 1.0  # pulled back toward the start (log 1 = 0)
