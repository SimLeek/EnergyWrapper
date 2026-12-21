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


def _knob(ac):
    from self_tune import KNOBS
    kind, attr = KNOBS["mean"]
    return getattr(ac.energy.sites[0] if kind == "site" else ac.energy, attr)


def test_authority_decays_to_a_fixed_dose_with_mixed_setpoints_and_anneal_restores_it():
    ac = _ac(authority_tau=4.0)
    ac.energy.sites[0].rate_source = "blend"
    ac.mu.fill_(1.0)
    ac.log_sigma.fill_(-20.0)  # no exploration: the knob is mu, scaled by the authority
    ac.center()
    assert torch.allclose(_knob(ac).log(), torch.ones(3))  # fresh network: full authority
    _feed(ac, [0.5] * 20)  # 40 steps = 10 tau
    assert float(ac.authority.max()) < 1e-4
    assert float(_knob(ac).log().abs().max()) < 1e-3  # the start (1x): a fixed dose
    assert torch.allclose(ac.energy.sites[0].rate_blend, torch.ones(3), atol=1e-4)  # mixed setpoints
    ac.anneal(torch.tensor([True, False, False]))
    ac.center()
    assert float(ac.authority[0]) == 1.0 and float(ac.authority[1]) < 1e-4
    assert float(ac.energy.sites[0].rate_blend[0]) == 0.0  # output setpoints again for model 0
    assert abs(float(_knob(ac)[0].log()) - float(ac.mu[0, 0])) < 1e-5


def test_no_authority_tau_keeps_full_authority():
    ac = _ac()
    _feed(ac, [0.5] * 20)
    assert torch.equal(ac.authority, torch.ones(3))
