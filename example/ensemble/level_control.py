"""The layer level (ScanSite.level: a multiplier on all of a site's setpoints, one per model) moved by
the task's loss, so the layer mean needs no reference and no fixed default. It is kept in log space
(it has to stay > 0: activity is read relative to it) and can start near 0 (e.g. 1e-4), where energy
shuts every ordinary activity off and only the task loss can pull it up. No upper bound.

Two controllers, both on each model's own training loss, averaged over windows of `window` steps:

- jitter: a finite-difference (SPSA) estimate of d loss / d log level. Windows come in pairs, the
  level at exp(theta + s sigma) then exp(theta - s sigma), s = +-1 drawn per pair (so a loss that falls
  over time biases neither way on average); theta -= lr * s (L+ - L-) / (2 sigma E), E the running
  loss (scale free). Has a direction; flat where the loss does not depend on the level.
- frustration: theta += lr * tanh((L - E) / E), E the running expectation of the window loss: above
  expectation raises the level, below lowers it (the RNN's analog of track A's frustration, with the
  loss's running average as the critic). Has no direction of its own; zero drift while L ~ E.

- progress (dose only): theta += lr * (1 - 2 clamp(p / p_ref, 0, 1)), p = (E_slow - E_fast) / E_slow the
  loss's relative fall (E_fast over expect_windows / 4 windows, E_slow over expect_windows): up while the
  loss is stuck or rising, down while it falls by p_ref or more. A solved task also reads as stuck, so it
  raises the dose there (the boredom form); jitter instead lowers a dose that only costs loss.

E: an exponential average of window losses over `expect_windows` windows. Neither controller reads
energy's own forcing or reward (energy is never tied to its own performance).

The same controller moves the per-model dose (ScanSite.dose_mult, attr="dose_mult") with a floor:
dose 0 is energy off, so the loss is not flat there the way it is near level 0; the floor keeps enough
dose to revive a dead or seizing start (dose_5c58f20: 0.01 revived both).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


class LevelController:
    def __init__(self, site, m: int, mode: str, start: float, window: int = 50, sigma: float = 0.5,
                 lr: float = 0.2, expect_windows: float = 20.0, seed: int = 0, device="cpu",
                 attr: str = "level", floor: float | None = None, p_ref: float = 0.02):
        assert mode in ("fixed", "jitter", "frustration", "progress"), mode
        assert start > 0, "the value is read in log space: start near 0 (e.g. 1e-4), not at 0"
        self.site, self.mode, self.window, self.sigma, self.lr = site, mode, window, sigma, lr
        self.attr, self.p_ref = attr, p_ref
        self.log_floor = None if floor is None else math.log(floor)
        self.alpha = 1.0 / expect_windows
        self.alpha_fast = min(1.0, 4.0 / expect_windows)
        self.E_fast: Tensor | None = None
        self.theta = torch.full((m,), math.log(start), device=device)
        self.g = torch.Generator(device="cpu").manual_seed(55_000 + seed)
        self.sign = torch.ones(m, device=device)
        self.phase = 0  # jitter: 0 = the + window of a pair, 1 = the - window
        self.l_plus = None
        self.E: Tensor | None = None
        self.acc = torch.zeros(m, device=device)
        self.n = 0
        if mode == "jitter":
            self._draw()
        self._apply()

    def _draw(self) -> None:
        self.sign = (torch.randint(0, 2, self.sign.shape, generator=self.g) * 2 - 1).float().to(self.theta.device)

    def _clamp(self) -> None:
        if self.log_floor is not None:
            self.theta.clamp_(min=self.log_floor)

    def _apply(self) -> None:
        th = self.theta
        if self.mode == "jitter":
            th = th + (1 if self.phase == 0 else -1) * self.sign * self.sigma
            if self.log_floor is not None:
                th = th.clamp(min=self.log_floor)
        setattr(self.site, self.attr, th.exp())

    @torch.no_grad()
    def step(self, loss_m: Tensor) -> None:
        """One training step's per-model loss (M,)."""
        if self.mode == "fixed":
            return
        self.acc += loss_m.detach().float()
        self.n += 1
        if self.n < self.window:
            return
        L = self.acc / self.n
        self.acc.zero_()
        self.n = 0
        if self.E is None:
            self.E = L.clone()
            self.E_fast = L.clone()
        scale = self.E.clamp_min(1e-8)
        if self.mode == "progress":
            self.E_fast = self.E_fast + self.alpha_fast * (L - self.E_fast)
            p = (self.E - self.E_fast) / scale
            self.theta += self.lr * (1 - 2 * (p / self.p_ref).clamp(0, 1))
        elif self.mode == "frustration":
            self.theta += self.lr * torch.tanh((L - self.E) / scale)
        elif self.phase == 0:
            self.l_plus = L
            self.phase = 1
        else:
            grad = self.sign * (self.l_plus - L) / (2 * self.sigma * scale)
            self.theta -= self.lr * grad.clamp(-10, 10)
            self.phase = 0
            self._draw()
        self.E = self.E + self.alpha * (L - self.E)
        self._clamp()
        self._apply()

    def center(self) -> None:
        """Testing: the level at theta, without the jitter (resume() puts the training level back)."""
        setattr(self.site, self.attr, self.theta.exp())

    def resume(self) -> None:
        self._apply()

    def stats(self) -> dict:
        lv = self.theta.exp().cpu()
        q = torch.quantile(lv.log10(), torch.tensor([0.1, 0.5, 0.9]))
        return {f"{self.attr}_log10_q10_med_q90": [round(float(v), 3) for v in q],
                self.attr: [round(float(v), 6) for v in lv]}
