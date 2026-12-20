"""Energy's knobs set per model during training, by the task loss alone (never energy's own forcing or reward).
Sources: docs/self-tuning-sources.md.

- MetaKL: the KL weight (ScanEnergy.precision_mult, per model) by its hypergradient. The KL enters training only
  as a gradient added in the backward, so its effect on the next step's task loss is a dot product:
  d L(t+1) / d log lambda = g_task(t+1) . z(t), z(t) = d theta(t+1) / d log lambda. Under Adam (its
  preconditioner held fixed) one step gives z(t) = -lr g_kl(t) / (sqrt(v_hat) + eps) (g_kl is linear in
  lambda, so d g_kl / d log lambda = g_kl): hypergradient descent, Baydin et al. 2018. trace > 0 keeps
  z(t) = trace z(t-1) - lr g_kl(t) / (sqrt(v_hat) + eps), the decaying trace of Xu, van Hasselt & Silver 2018
  (less short-horizon bias, Wu et al. 2018). Log lambda moves by a per-model Adam on the hypergradient.
  Costs two extra backwards per step (the task's and the KL's gradients apart).
- ActorCritic: any of dose (ScanSite.dose_mult), activation mean (ScanSite.mean_mult) and KL weight
  (ScanEnergy.precision_mult), per model. Each window of `window` steps, each knob's log value is drawn from
  N(mu, sigma^2) (2 numbers per knob); reward = -log(mean task loss over the window); a linear critic
  V(s) = w s + c on s = the previous window's log loss (2 numbers) gives the TD advantage
  delta = r + gamma V(s') - V(s) (Xu et al. 2017 set a learning rate this way). The actor moves mu by
  lr_mu * A * eps * sigma (the natural gradient of log pi for a Gaussian mean) and log sigma by
  lr_sigma * A * (eps^2 - 1) / 2, A = delta over its running sd. The mean and the drawn value stay in
  [lo, hi]. Testing uses exp(mu).
  Bounce-back options (the task switch): sigma_floor, the least exploration kept (default 0.05);
  mu_leak, a pull of mu toward its start per window (a continuous limit; 0 = none); reset_ratio, when a
  window's loss rises above its running average (over 20 windows) by more than this factor (a new, harder
  task), sigma goes back to sigma0 and the critic and advantage scale restart (mu kept; 0 = never). Only a
  rise resets: a falling loss is learning.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

KNOBS = {  # name -> (owner kind, attribute); bounds are per run (make_tuners)
    "dose": ("site", "dose_mult"),
    "mean": ("site", "mean_mult"),
    "kl": ("energy", "precision_mult"),
}


def _set(energy, knob: str, v: Tensor) -> None:
    kind, attr = KNOBS[knob]
    setattr(energy.sites[0] if kind == "site" else energy, attr, v)


class MetaKL:
    def __init__(self, energy, model, opt, m: int, trace: float = 0.0, meta_lr: float = 1e-3,
                 lo: float = 1e-3, hi: float = 1e2, device="cpu"):
        self.energy, self.opt, self.trace, self.meta_lr = energy, opt, trace, meta_lr
        self.params = list(model.parameters())
        assert all(p.shape[0] == m for p in self.params), "parameters must be stacked per model (M, ...)"
        self.lo, self.hi = math.log(lo), math.log(hi)
        self.theta = torch.zeros(m, device=device)  # log multiplier on precision, start 1
        self.mg_m = torch.zeros(m, device=device)
        self.mg_v = torch.zeros(m, device=device)
        self.n = 0
        self.z: list[Tensor] | None = None
        self.g_kl: list[Tensor] | None = None
        self.last_mg = torch.zeros(m, device=device)
        energy.precision_mult = self.theta.exp()

    def _per_model(self, a: list[Tensor], b: list[Tensor]) -> Tensor:
        return sum((x * y).flatten(1).sum(1) for x, y in zip(a, b))

    def backward(self, loss: Tensor) -> None:
        """Replaces loss.backward(): the same total gradient in .grad, the parts kept apart."""
        e = self.energy
        e.inject = False
        g_task = torch.autograd.grad(loss, self.params, retain_graph=True, allow_unused=True)
        e.inject, e.inject_parts = True, {"kl"}
        zero = loss * 0
        g_kl = torch.autograd.grad(zero, self.params, retain_graph=True, allow_unused=True)
        e.inject_parts = {"sp", "wake"}
        g_ex = torch.autograd.grad(zero, self.params, allow_unused=True)
        e.inject_parts = None
        fix = lambda gs: [torch.zeros_like(p) if g is None else g for g, p in zip(gs, self.params)]  # noqa: E731
        g_task, g_kl, g_ex = fix(g_task), fix(g_kl), fix(g_ex)
        for p, a, b, c in zip(self.params, g_task, g_kl, g_ex):
            p.grad = a + b + c
        if self.z is not None:  # this step's task gradient against the KL's effect so far: the hypergradient
            mg = self._per_model(g_task, self.z)
            self.last_mg = mg
            self.n += 1
            self.mg_m.mul_(0.9).add_(0.1 * mg)
            self.mg_v.mul_(0.999).add_(0.001 * mg * mg)
            mh = self.mg_m / (1 - 0.9 ** self.n)
            vh = self.mg_v / (1 - 0.999 ** self.n)
            self.theta.sub_(self.meta_lr * mh / (vh.sqrt() + 1e-12)).clamp_(self.lo, self.hi)
            self.energy.precision_mult = self.theta.exp()
        self.g_kl = g_kl

    @torch.no_grad()
    def after_step(self) -> None:
        """After opt.step(): z(t) from this step's KL gradient and Adam's second moments."""
        group = self.opt.param_groups[0]
        lr, (_, b2), eps = group["lr"], group["betas"], group["eps"]
        new = []
        for i, (p, gk) in enumerate(zip(self.params, self.g_kl)):
            st = self.opt.state[p]
            vh = st["exp_avg_sq"] / (1 - b2 ** float(st["step"]))
            d = -lr * gk / (vh.sqrt() + eps)
            new.append(d if self.z is None or self.trace == 0 else self.trace * self.z[i] + d)
        self.z = new

    def center(self) -> None:
        pass

    def resume(self) -> None:
        pass

    def stats(self) -> dict:
        lv = self.theta.exp().cpu()
        q = torch.quantile(lv.log10(), torch.tensor([0.1, 0.5, 0.9]))
        return {"kl_mult_log10_q10_med_q90": [round(float(v), 3) for v in q],
                "kl_mult": [round(float(v), 6) for v in lv]}


class ActorCritic:
    def __init__(self, energy, m: int, knobs: dict[str, tuple[float, float, float]], window: int = 100,
                 gamma: float = 0.9, sigma0: float = 0.3, lr_mu: float = 0.1, lr_sigma: float = 0.05,
                 lr_critic: float = 0.05, seed: int = 0, device="cpu", sigma_floor: float = 0.2,
                 mu_leak: float = 0.0, reset_ratio: float = 0.0, authority_tau: float = 0.0):
        """knobs: name -> (start, lo, hi), multipliers. authority_tau > 0: the actor-critic's authority (how
        far its knobs move from their start, 1 = all the way) decays as exp(-steps / authority_tau) since the
        last anneal() (construction counts as one: a fresh network); with a "blend" setpoint source, the
        setpoints' weight on "mixed" is 1 - authority. So a recently annealed network is tuned by the
        actor-critic, one long past its last anneal runs a fixed dose with mixed setpoints."""
        self.energy, self.window, self.gamma = energy, window, gamma
        self.lr_mu, self.lr_sigma, self.lr_critic = lr_mu, lr_sigma, lr_critic
        self.sigma0, self.sigma_floor, self.mu_leak = sigma0, sigma_floor, mu_leak
        self.reset_log = math.log(reset_ratio) if reset_ratio > 0 else 0.0
        self.s_avg: Tensor | None = None
        self.resets = torch.zeros(m, device=device)
        self.names = list(knobs)
        self.lo = torch.tensor([math.log(knobs[k][1]) for k in self.names], device=device)[:, None]
        self.hi = torch.tensor([math.log(knobs[k][2]) for k in self.names], device=device)[:, None]
        self.mu = torch.tensor([math.log(knobs[k][0]) for k in self.names], device=device)[:, None].repeat(1, m)
        self.mu0 = self.mu.clone()
        self.log_sigma = torch.full_like(self.mu, math.log(sigma0))
        self.w = torch.zeros(m, device=device)
        self.c = torch.zeros(m, device=device)
        self.adv_var = torch.ones(m, device=device)
        self.g = torch.Generator(device="cpu").manual_seed(66_000 + seed)
        self.acc = torch.zeros(m, device=device)
        self.cnt = 0
        self.s_prev: Tensor | None = None
        self.eps = torch.zeros_like(self.mu)
        self.authority_tau = authority_tau
        self.authority = torch.ones(m, device=device)
        self.since = torch.zeros(m, device=device)  # steps since the last anneal, per model
        self._draw()

    def anneal(self, which: Tensor | None = None) -> None:
        """The network was just annealed (all models, or a bool mask (m,)): full authority again."""
        if which is None:
            self.since.zero_()
        else:
            self.since[which] = 0.0
        self._authority()

    def _authority(self) -> None:
        if self.authority_tau > 0:
            self.authority = torch.exp(-self.since / self.authority_tau)
        site = self.energy.sites[0]
        if site.rate_source == "blend":
            site.rate_blend = 1.0 - self.authority

    def _draw(self) -> None:
        self.eps = torch.randn(self.mu.shape, generator=self.g).to(self.mu.device)
        self._apply(self.mu + self.eps * self.log_sigma.exp())

    def _apply(self, th: Tensor) -> None:
        th = torch.maximum(torch.minimum(th, self.hi), self.lo)
        th = self.mu0 + self.authority[None] * (th - self.mu0)
        for k, name in enumerate(self.names):
            _set(self.energy, name, th[k].exp())

    @torch.no_grad()
    def step(self, loss_m: Tensor) -> None:
        self.acc += loss_m.detach().float()
        self.cnt += 1
        if self.cnt < self.window:
            return
        self.since += self.cnt
        self._authority()
        s = (self.acc / self.cnt).clamp_min(1e-8).log()
        self.acc.zero_()
        self.cnt = 0
        if self.s_prev is not None:
            r = -s
            v_prev = self.w * self.s_prev + self.c
            delta = r + self.gamma * (self.w * s + self.c) - v_prev
            step = self.lr_critic * delta / (1 + self.s_prev ** 2)  # normalised LMS
            self.w += step * self.s_prev
            self.c += step
            self.adv_var.mul_(0.99).add_(0.01 * delta * delta)
            a = (delta / self.adv_var.sqrt().clamp_min(1e-8)).clamp(-5, 5)
            sig = self.log_sigma.exp()
            self.mu += self.lr_mu * a[None] * self.eps * sig
            if self.mu_leak > 0:
                self.mu += self.mu_leak * (self.mu0 - self.mu)
            self.mu.copy_(torch.maximum(torch.minimum(self.mu, self.hi), self.lo))
            self.log_sigma += self.lr_sigma * a[None] * (self.eps ** 2 - 1) / 2
            self.log_sigma.clamp_(math.log(self.sigma_floor), math.log(1.0))
            if self.reset_log > 0:
                hit = (s - self.s_avg) > self.reset_log  # (m,): the loss rose: a new task for that model
                self.s_avg = torch.where(hit, s, self.s_avg)
                if bool(hit.any()):
                    self.log_sigma[:, hit] = math.log(self.sigma0)
                    self.w[hit] = 0.0
                    self.c[hit] = 0.0
                    self.adv_var[hit] = 1.0
                    self.resets += hit.float()
        self.s_prev = s
        self.s_avg = s.clone() if self.s_avg is None else self.s_avg + 0.05 * (s - self.s_avg)
        self._draw()

    def center(self) -> None:
        self._apply(self.mu)

    def resume(self) -> None:
        self._apply(self.mu + self.eps * self.log_sigma.exp())

    def stats(self) -> dict:
        out = {}
        for k, name in enumerate(self.names):
            lv = self.mu[k].cpu() / math.log(10)
            q = torch.quantile(lv, torch.tensor([0.1, 0.5, 0.9]))
            out[f"{name}_mult_log10_q10_med_q90"] = [round(float(v), 3) for v in q]
            out[f"{name}_mult"] = [round(float(v), 6) for v in (lv * math.log(10)).exp()]
            out[f"{name}_sigma_med"] = round(float(self.log_sigma[k].exp().median()), 4)
        out["ac_critic_w_med"] = round(float(self.w.median()), 4)
        out["ac_authority_med"] = round(float(self.authority.median()), 4)
        out["ac_resets_total"] = int(self.resets.sum())
        return out
