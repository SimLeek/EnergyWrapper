"""EnergyWrapper's first energy system (energywrap/automatic.py), per model for an ensemble.

The same hook as EnergyWrapper.hook on the RNN cell's output, with every model's energy in its own row:
energy (M, H) instead of (H,), and the KL, L1 and |e| > 1 penalties per model, summed over models (each
model's gradient is what it gets alone). Defaults are automatic.py's (delta = 1 / H, gamma 0.05,
lambda_kl 0.01, lambda_l1 0.005, beta 0.05). tests/test_old_energy_ensemble.py checks one row against
wrap_energy_dynamics on BasicRNN.

Interface as ScanEnergy where train.py / delay.py use it: enabled, states, forced_share(); plus
aux_loss (add it to the loss; reset() it before each step, as EnergyWrapper.forward does).
"""

from __future__ import annotations

import torch


class OldEnergyEnsemble:
    def __init__(self, model, gamma: float = 0.05, lambda_kl: float = 0.01, lambda_l1: float = 0.005,
                 beta: float = 0.05):
        self.model = model
        M, H = model.m, model.hidden_size
        self.delta, self.gamma, self.lambda_kl, self.lambda_l1, self.beta = 1.0 / H, gamma, lambda_kl, lambda_l1, beta
        self.energy = torch.zeros(M, H, device=model.w_hh.device)
        self.enabled = True
        self.aux_loss = torch.zeros((), device=model.w_hh.device)
        self.intervened = 0
        self.seen = 0
        self.handle = model.hidden.register_forward_hook(self._hook)

    @property
    def states(self):
        return [self.energy]

    def reset(self) -> None:
        self.aux_loss = torch.zeros((), device=self.energy.device)

    def forced_share(self) -> float:
        share = self.intervened / self.seen if self.seen else 0.0
        self.intervened = self.seen = 0
        return share

    def _hook(self, _module, _inp, h):
        if not self.enabled:
            return None
        M, H = h.shape
        a = h.clamp(min=0)
        rho = a.gt(0).float().mean(dim=1).clamp(1e-5, 1 - 1e-5)  # (M,): per model, as the batch-1 original
        kl = self.lambda_kl * (rho * torch.log(rho / self.beta) + (1 - rho) * torch.log((1 - rho) / (1 - self.beta)))
        l1 = self.lambda_l1 * (self.model.w_ih.abs().sum() + self.model.w_hh.abs().sum())  # RNNCell's 2-D weights
        noise = torch.normal(mean=0.0, std=0.001, size=(M, H), device=h.device)
        e0 = self.energy.detach()
        e = e0 + self.delta + noise - self.gamma * a  # a: (M, H), each model's batch of 1
        aux = kl.sum() + l1
        hi, lo = e > 1, e < -1
        aux = aux + 0.01 * ((e.abs() - 1) * hi).sum() + 0.01 * ((e.abs() - 1) * lo).sum()
        fire, shut = e >= 2, e <= -2
        h = torch.where(fire, torch.full_like(h, 2.0), h)
        h = torch.where(shut, e0 + 2, h)
        e = torch.where(shut, torch.full_like(e, -2.0), e)
        self.energy = e
        self.aux_loss = self.aux_loss + aux
        if not torch.is_grad_enabled():
            self.energy = self.energy.detach()
        self.intervened += int((fire | shut).sum())
        self.seen += M * H
        return h
