"""Can ScanEnergy train EnergyWrapper's BasicRNN out of a zero or seizure init, at what dose, and with
which setpoints? M seeds of one arm run side by side (ensemble_rnn.py).

    python example/ensemble/train.py --init zero --energy site --dose 1 --variant same \
        --cal CAL.json --out OUT.jsonl [--seeds 32] [--epochs 200] [--device cuda:0]
    python example/ensemble/train.py --init random --energy none --variant same --cal-out CAL.json --out OUT.jsonl

The curriculum is EnergyWrapper's train_example.py: tasks sine, copy, char, rare in order on the same model,
a 150-step sequence per task trained online (one Adam step per time step, lr 1e-3, one-step backprop),
tested every epoch on a held-out sequence. variant "same": the target is the current input, as the
original (learnable by any net that carries signal; the zero and seizure inits carry none, so this tests
escape). "next": the next input (copy and rare need memory, char is unpredictable: chance is the ceiling).
Differences from the original: every task runs all --epochs (no early move after 10 epochs over 90%:
models in a batch would move at different times); the epoch that criterion is first met is recorded.

Energy "old": EnergyWrapper's first system (energywrap/automatic.py, old_energy.py), its penalties added to
each model's loss; no knobs below apply to it. Energy (site / natural / lognormal / self): ScanEnergy on the hidden state, rows_independent, at
set_dose(dose, dose). Its site mean and KL density (the share of steps a neuron is above 0.1 x its model's
mean, clamped to DENSITY_RANGE) are the healthy reference's (random init, no energy; --cal-out writes one
file per variant), not measured on the first call (a zero-init net would set its density to the floor). Setpoints: "site" one per site; "natural" each model's per-neuron rates drawn from the reference's
pooled rates (each neuron's mean |h| over its model's mean), clipped at the pool's 0.001 / 0.999 quantiles;
"lognormal" exp(sigma z - sigma^2 / 2) (mean 1), clipped at z = +-3.09; "self" no reference rates:
each neuron's setpoint starts at the site's and follows its own activity, a running average over
--rate-tau steps clipped to [--self-floor, --self-ceiling] (ScanSite.rate_tau; frozen while testing). Every energy arm sets drive_mult =
div / (div - 1), so a neuron at its own rate sits on the setpoint (actor_objective.apply_rates).
--reactivity 0 turns off only the setpoint error gradient (the no-setpoint ablation). Without --cal (site,
self, lognormal): no reference at all, the site mean is the activation mean E|act(z)|, z ~ N(0, 1)
(activation_mean; --act, tanh 0.556) and the KL density DENSITY_RANGE's ceiling (0.8, where every reference
measurement was clamped anyway); --mean-mult scales the site mean (sensitivity, dose included).
--level-ctl / --level-start: the layer level (ScanSite.level, setpoints only, dose unchanged), fixed or moved
by task loss (level_control.py), from e.g. 1e-4. --dose-ctl / --dose-start: the dose per model
(ScanSite.dose_mult x --dose), fixed or moved by task loss (jitter, progress) above --dose-floor.
--precision 0 turns off both KLs (the latch-cost diagnostic). --tune: energy's knobs per model by the task loss
(self_tune.py). Task "latch": a bistable latch (set / reset pulses, target
= the state), for tiny --hidden (1-4).

Per epoch: each model's test accuracy (sine: share of steps within 0.1; rare: recall of the 1s; else
accuracy). Per task end: accuracy with energy on and off on a second held-out sequence, the criterion
epoch, forced share in training and test, each neuron's mean |h| and duty (|h| > 0.1 x its model's mean)
on that test, and whether a model predicts one class on every step (the original's failure).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]  # the repo root (energywrap)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ensemble_rnn import ACTS, OUTPUT_SIZES, TASKS, EnsembleBasicRNN, latch_target, task_batch  # noqa: E402
from level_control import LevelController  # noqa: E402
from self_tune import ActorCritic, MetaKL  # noqa: E402

from energywrap.scan_energy import DENSITY_RANGE, ScanEnergy, ScanSite  # noqa: E402
from old_energy import OldEnergyEnsemble  # noqa: E402

Z999 = 3.0902  # standard normal 0.999 quantile


def rate_stats(r: torch.Tensor) -> dict:
    """Shape of one model's per-neuron rates (mean |h| over the model's mean)."""
    live = r[r > 1e-3]
    out = {"silent": round(float((r <= 1e-3).float().mean()), 4)}
    if live.numel() >= 3:
        lg = live.log10()
        z = (live - live.mean()) / live.std().clamp_min(1e-12)
        zl = (lg - lg.mean()) / lg.std().clamp_min(1e-12)
        out.update(log10_sd=round(float(lg.std()), 4), skew=round(float(z.pow(3).mean()), 4),
                   log_skew=round(float(zl.pow(3).mean()), 4), max_over_median=round(float(live.max() / live.median()), 3))
    return out


def activation_mean(act: str = "tanh") -> float:
    """E|act(z)|, z ~ N(0, 1): a layer's mean activity at the operating point Xavier/LeCun/Kaiming inits aim
    for (unit-variance pre-activations). Needs no reference network (tanh 0.556, relu 0.399, leaky_relu
    0.403, softplus 0.806)."""
    z = torch.linspace(-12, 12, 200_001, dtype=torch.float64)
    w = torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return float((ACTS[act](z).abs() * w).sum() * (z[1] - z[0]))


def make_energy(model, kind: str, dose: float, sigma: float, cal_path: Path | None, variant: str, seed0: int,
                dev: torch.device, reactivity: float | None = None, rate_tau: float = 1e4,
                self_bounds: tuple[float, float] = (0.1, 10.0), mean_mult: float = 1.0,
                act: str = "tanh", precision: float | None = None, rate_source: str = "mixed") -> ScanEnergy | None:
    """ScanEnergy on model.hidden, one batch row per model, setpoints of `kind` (module docstring)."""
    if kind == "none":
        return None
    if kind == "old":
        return OldEnergyEnsemble(model)
    M, H = model.m, model.hidden_size
    if cal_path is None:  # no reference: the activation mean, the KL density at DENSITY_RANGE's ceiling
        assert kind in ("site", "self", "lognormal"), f"{kind} setpoints need the reference's rates (--cal)"
        cal = {"site_mean": activation_mean(act), "density": DENSITY_RANGE[1]}
    else:
        cal = json.loads(cal_path.read_text())
        assert cal["variant"] == variant, f"{cal_path} is the {cal['variant']} reference"
    site = ScanSite(model.hidden, mean=cal["site_mean"] * mean_mult, density=cal["density"])
    energy = ScanEnergy([site])
    energy.rows_independent = True
    site.drive_mult = energy.decay_div / (energy.decay_div - 1)
    g = torch.Generator().manual_seed(10_000 + seed0)
    r = None
    if kind == "natural":
        pool = torch.tensor(cal["rates"])
        lo, hi = float(torch.quantile(pool, 0.001)), float(torch.quantile(pool, 0.999))
        assert 0 < lo < hi < math.inf, f"natural rate floor {lo}, ceiling {hi}: a 0 floor lets a neuron stay off"
        r = pool[torch.randint(0, pool.numel(), (M * H,), generator=g)].clamp(lo, hi)
    elif kind == "lognormal":
        r = torch.exp(sigma * torch.randn(M * H, generator=g) - sigma * sigma / 2).clamp(
            math.exp(-Z999 * sigma - sigma * sigma / 2), math.exp(Z999 * sigma - sigma * sigma / 2))
    elif kind == "self":
        site.rate_tau = rate_tau
        site.rate_floor, site.rate_ceiling = self_bounds
        site.rate_source = rate_source
    else:
        assert kind == "site", kind
    site.rate = None if r is None else r.to(dev)
    energy.set_dose(cost_scale=dose, noise_scale=dose)
    if reactivity is not None:  # 0: no setpoint error gradient (fire / shut-off, KLs and wake kept)
        energy.reactivity = reactivity
    if precision is not None:  # 0: both KLs off (fire / shut-off, setpoint error and wake kept)
        energy.precision, energy.unit_precision = precision, None
    return energy


def add_level_args(ap) -> None:
    ap.add_argument("--level-ctl", choices=["fixed", "jitter", "frustration"], default="fixed",
                    help="the layer level's controller on task loss (level_control.py)")
    ap.add_argument("--level-start", type=float, default=1.0, help="the layer level at the start (> 0)")
    ap.add_argument("--level-window", type=int, default=50, help="steps per controller window")
    ap.add_argument("--level-sigma", type=float, default=0.5, help="jitter: log-level perturbation")
    ap.add_argument("--level-lr", type=float, default=0.2, help="controller step on log level")
    ap.add_argument("--dose-ctl", choices=["fixed", "jitter", "progress"], default="fixed",
                    help="the per-model dose multiplier's controller on task loss (level_control.py)")
    ap.add_argument("--dose-start", type=float, default=1.0, help="dose multiplier at the start (x --dose)")
    ap.add_argument("--dose-floor", type=float, default=0.01, help="lowest dose multiplier (x --dose)")
    ap.add_argument("--dose-window", type=int, default=100, help="steps per controller window")
    ap.add_argument("--dose-sigma", type=float, default=0.2, help="jitter: log-dose perturbation")
    ap.add_argument("--dose-lr", type=float, default=0.2, help="controller step on log dose")
    ap.add_argument("--precision", type=float, help="both KLs' weight (default ScanEnergy's; 0 = off)")
    ap.add_argument("--tune", choices=["none", "meta_kl", "meta_kl_trace", "ac_dose", "ac_mean", "ac_dose_mean",
                                       "ac_kl"], default="none",
                    help="self_tune.py: the KL weight by its hypergradient (one step, or with a decaying trace), or "
                         "an actor-critic on dose, activation mean, both, or the KL weight; each per model")
    ap.add_argument("--meta-trace", type=float, default=0.99, help="meta_kl_trace: the trace's decay per step")
    ap.add_argument("--meta-lr", type=float, default=1e-3, help="meta_kl: Adam step on log KL weight per step")
    ap.add_argument("--ac-window", type=int, default=100, help="actor-critic: steps per action")
    ap.add_argument("--ac-sigma-floor", type=float, default=0.2, help="actor-critic: least exploration sd (0.2 from bounce_ba653c9)")
    ap.add_argument("--ac-mu-leak", type=float, default=0.0, help="actor-critic: pull toward the start per window")
    ap.add_argument("--ac-reset-ratio", type=float, default=0.0,
                    help="actor-critic: a window loss this many times its running average resets exploration and "
                         "critic (0 = never)")
    ap.add_argument("--ac-authority-tau", type=float, default=0.0,
                    help="actor-critic: its authority decays as exp(-steps / tau) since the start (0 = always full); "
                         "with --rate-source blend the setpoints move from output to mixed as it decays")
    ap.add_argument("--rate-source", choices=["out", "in", "mixed", "blend"], default="mixed",
                    help="self: what the setpoint averages: energy's output, its input, mixed (output, a shut-off "
                         "counts the neuron's own activity; default), or blend (output -> mixed with the "
                         "actor-critic's authority)")


class _Ctls:
    """The level's and the dose's controllers (and --tune's) stepped together."""

    def __init__(self, ctls):
        self.ctls = ctls
        self.meta = next((c for c in ctls if isinstance(c, MetaKL)), None)

    def backward(self, loss) -> None:
        """loss.backward(), or the hypergradient's split backward (MetaKL)."""
        if self.meta is None:
            loss.backward()
        else:
            self.meta.backward(loss)

    def after_opt(self) -> None:
        if self.meta is not None:
            self.meta.after_step()

    def step(self, loss_m):
        for c in self.ctls:
            if not isinstance(c, MetaKL):
                c.step(loss_m)

    def center(self):
        for c in self.ctls:
            c.center()

    def resume(self):
        for c in self.ctls:
            c.resume()

    def stats(self) -> dict:
        out = {}
        for c in self.ctls:
            out.update(c.stats())
        return out

    def quantiles(self) -> dict:
        return {k: v for k, v in self.stats().items() if k.endswith(("_q10_med_q90", "_med", "_total"))}


def make_level(a, energy, M: int, dev, model=None, opt=None) -> _Ctls | None:
    """None: no energy, or level and dose multiplier both fixed at 1 and no --tune (the earlier arms)."""
    if energy is None:
        return None
    if isinstance(energy, OldEnergyEnsemble):
        assert a.tune == "none" and a.level_ctl == "fixed" and a.dose_ctl == "fixed", "old energy has no knobs"
        return None
    ctls = []
    assert a.rate_source != "blend" or a.tune.startswith("ac_"), "blend: the actor-critic's authority sets it"
    if a.tune.startswith("meta_kl"):
        ctls.append(MetaKL(energy, model, opt, M, trace=a.meta_trace if a.tune == "meta_kl_trace" else 0.0,
                           meta_lr=a.meta_lr, device=dev))
    elif a.tune.startswith("ac_"):
        bounds = {"dose": (1.0, 0.01 / a.dose, 10.0 / a.dose), "mean": (1.0, 0.1, 10.0), "kl": (1.0, 1e-3, 1e2)}
        names = {"ac_dose": ["dose"], "ac_mean": ["mean"], "ac_dose_mean": ["dose", "mean"], "ac_kl": ["kl"]}[a.tune]
        ctls.append(ActorCritic(energy, M, {k: bounds[k] for k in names}, window=a.ac_window, seed=a.seed0,
                                device=dev, sigma_floor=a.ac_sigma_floor, mu_leak=a.ac_mu_leak,
                                reset_ratio=a.ac_reset_ratio, authority_tau=a.ac_authority_tau))
    if not (a.level_ctl == "fixed" and a.level_start == 1.0):
        ctls.append(LevelController(energy.sites[0], M, a.level_ctl, a.level_start, a.level_window,
                                    a.level_sigma, a.level_lr, seed=a.seed0, device=dev))
    if not (a.dose_ctl == "fixed" and a.dose_start == 1.0):
        ctls.append(LevelController(energy.sites[0], M, a.dose_ctl, a.dose_start, a.dose_window, a.dose_sigma,
                                    a.dose_lr, seed=a.seed0 + 7, device=dev, attr="dose_mult",
                                    floor=a.dose_floor))
    return _Ctls(ctls) if ctls else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", choices=["zero", "seizure", "random"], required=True)
    ap.add_argument("--energy", choices=["none", "old", "site", "natural", "lognormal", "self"], required=True)
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=1.0, help="lognormal: sd of ln(rate)")
    ap.add_argument("--reactivity", type=float, help="setpoint error gradient (default ScanEnergy's; 0 = off)")
    ap.add_argument("--rate-tau", type=float, default=1e4, help="self: steps the setpoint's running average spans")
    ap.add_argument("--self-floor", type=float, default=0.1, help="self: lowest setpoint, x the site mean")
    ap.add_argument("--self-ceiling", type=float, default=10.0, help="self: highest setpoint, x the site mean")
    ap.add_argument("--mean-mult", type=float, default=1.0, help="x the site mean (sensitivity sweeps)")
    ap.add_argument("--act", choices=list(ACTS), default="tanh", help="the hidden nonlinearity")
    add_level_args(ap)
    ap.add_argument("--variant", choices=["same", "next"], required=True)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--cal", type=Path, help="the healthy reference's --cal-out (energy arms)")
    ap.add_argument("--cal-out", type=Path, help="write site mean and pooled rates (the reference run)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    M, H = a.seeds, a.hidden
    seeds = [a.seed0 + j for j in range(M)]
    model = EnsembleBasicRNN(M, 2, H, max(OUTPUT_SIZES.values()), a.act).to(dev)
    model.init(a.init, seeds)
    model.to(dev)

    energy = make_energy(model, a.energy, a.dose, a.sigma, a.cal, a.variant, a.seed0, dev, a.reactivity,
                         a.rate_tau, (a.self_floor, a.self_ceiling), a.mean_mult, a.act, a.precision, a.rate_source)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ctl = make_level(a, energy, M, dev, model, opt)
    fh = open(a.out, "w")
    fh.write(json.dumps({"kind": "config", **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}) + "\n")
    cal_out = {"site_abs": [], "rates": [], "duty": []}
    t0 = time.time()

    def run_seq(X: torch.Tensor, task: str, train: bool, keep_h: bool = False):
        """One pass over X (M, T, 2). Returns per-model accuracy, predictions (M, steps), |h| (steps, M, H)."""
        o = OUTPUT_SIZES[task]
        Y = latch_target(X) if task == "latch" else None  # the latch's target is its state, either variant
        steps = X.shape[1] - (1 if a.variant == "next" and Y is None else 0)
        h = torch.zeros(M, H, device=dev)
        hit = torch.zeros(M, device=dev)
        cnt = torch.zeros(M, device=dev)
        preds, hs = [], []
        for t in range(steps):
            tgt = Y[:, t] if Y is not None else X[:, t + 1] if a.variant == "next" else X[:, t]
            if train and isinstance(energy, OldEnergyEnsemble):
                energy.reset()  # EnergyWrapper.forward resets its aux loss every call
            with torch.set_grad_enabled(train):
                out, h = model.step(X[:, t], h)
                out = out[:, :o]
                if task == "sine":
                    loss_m = (out[:, 0] - tgt[:, 1]).pow(2)
                else:
                    loss_m = F.cross_entropy(out, tgt.argmax(-1), reduction="none")
            if train:
                opt.zero_grad(set_to_none=True)
                loss = loss_m.sum()  # each model's own loss
                if isinstance(energy, OldEnergyEnsemble):
                    loss = loss + energy.aux_loss  # its penalties, per model, summed
                if ctl is not None:
                    ctl.backward(loss)
                else:
                    loss.backward()
                opt.step()
                if ctl is not None:
                    ctl.after_opt()
                    ctl.step(loss_m)
            with torch.no_grad():
                if task == "sine":
                    hit += ((out[:, 0] - tgt[:, 1]).abs() < 0.1).float()
                    cnt += 1
                else:
                    p = out.argmax(-1)
                    preds.append(p)
                    y = tgt.argmax(-1)
                    if task == "rare":
                        hit += ((p == 1) & (y == 1)).float()
                        cnt += (y == 1).float()
                    else:
                        hit += (p == y).float()
                        cnt += 1
                if keep_h:
                    hs.append(h.detach().abs())
        acc = torch.where(cnt > 0, hit / cnt.clamp_min(1), torch.zeros_like(hit))
        return acc, (torch.stack(preds, 1) if preds else None), (torch.stack(hs) if hs else None)

    def evaluate(X, task, keep_h=False, energy_on=True):
        st = None
        if energy is not None:
            energy.enabled = energy_on
            energy.adapt_rates = False
            if ctl is not None:
                ctl.center()  # testing leaves self-set setpoints as they were
            st = [None if s is None else s.clone() for s in energy.states]
        res = run_seq(X, task, train=False, keep_h=keep_h)
        if energy is not None:
            energy.enabled = True
            energy.adapt_rates = True
            if ctl is not None:
                ctl.resume()
            for s, s0 in zip(energy.states, st):
                if s is not None and s0 is not None:
                    s.copy_(s0)  # testing leaves the training state as it was
        return res

    for ti, task in enumerate(a.tasks):
        X_tr = task_batch(task, a.T, [s * 101 + ti * 7 + 1 for s in seeds]).to(dev)
        X_te = task_batch(task, a.T, [s * 101 + ti * 7 + 2 for s in seeds]).to(dev)
        X_fin = task_batch(task, a.T, [s * 101 + ti * 7 + 3 for s in seeds]).to(dev)
        consec = torch.zeros(M, dtype=torch.long)
        crit = [None] * M
        if energy is not None:
            energy.forced_share()
        forced_tr = 0.0
        for ep in range(a.epochs):
            run_seq(X_tr, task, train=True)
            if energy is not None:
                forced_tr += energy.forced_share() / a.epochs
            acc, _, _ = evaluate(X_te, task)
            if energy is not None:
                energy.forced_share()  # drop the test's count
            acc = acc.cpu()
            consec = torch.where(acc > 0.9, consec + 1, torch.zeros_like(consec))
            for j in range(M):
                if crit[j] is None and consec[j] >= 10:
                    crit[j] = ep
            erow = {"kind": "epoch", "task": task, "epoch": ep, "acc": [round(float(v), 4) for v in acc]}
            if ctl is not None:
                erow.update(ctl.quantiles())
            fh.write(json.dumps(erow) + "\n")
        acc_on, preds, hs = evaluate(X_fin, task, keep_h=True)
        forced_te = energy.forced_share() if energy is not None else 0.0
        acc_off = evaluate(X_fin, task, energy_on=False)[0] if energy is not None else acc_on
        mean_abs = hs.mean(0)  # (M, H)
        model_mean = mean_abs.mean(1, keepdim=True)
        rates = (mean_abs / model_mean.clamp_min(1e-12)).cpu()
        duty = (hs > 0.1 * model_mean[None]).float().mean(0).cpu()
        dead = (mean_abs.cpu() <= 1e-3 * model_mean.cpu().clamp_min(1e-12)).float().mean(1)
        one_class = [] if preds is None else [bool((preds[j] == preds[j, 0]).all()) for j in range(M)]
        row = {"kind": "task_end", "task": task, "seconds": round(time.time() - t0, 1),
               "acc_on": [round(float(v), 4) for v in acc_on], "acc_off": [round(float(v), 4) for v in acc_off],
               "crit_epoch": crit, "forced_train": round(forced_tr, 6), "forced_test": round(forced_te, 6),
               "model_mean_abs_h": [round(float(v), 5) for v in model_mean[:, 0]],
               "dead_share": [round(float(v), 4) for v in dead], "one_class": one_class,
               "rate_stats": [rate_stats(rates[j]) for j in range(M)],
               "rates": [[round(float(v), 4) for v in rates[j]] for j in range(M)],
               "duty": [[round(float(v), 3) for v in duty[j]] for j in range(M)]}
        if isinstance(energy, ScanEnergy) and energy.sites[0].rate_tau is not None:  # where self-set setpoints settled
            sp = energy.sites[0].rate.view(M, H).cpu()
            row["setpoint_stats"] = [rate_stats(sp[j]) for j in range(M)]
            row["setpoints"] = [[round(float(v), 4) for v in sp[j]] for j in range(M)]
        if ctl is not None:
            row.update(ctl.stats())
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print(f"{task}: acc_on {acc_on.mean():.3f} acc_off {acc_off.mean():.3f} crit {sum(c is not None for c in crit)}/{M} "
              f"forced {forced_tr:.4f} one_class {sum(one_class)} {time.time() - t0:.0f}s", flush=True)
        cal_out["site_abs"].append(float(model_mean.mean()))
        cal_out["rates"].extend(float(v) for v in rates.reshape(-1))
        cal_out["duty"].append(float(duty.mean()))
    fh.close()
    if a.cal_out is not None:
        lo, hi = DENSITY_RANGE
        n = len(cal_out["site_abs"])
        a.cal_out.write_text(json.dumps({
            "variant": a.variant, "site_mean": sum(cal_out["site_abs"]) / n,
            "density": min(max(sum(cal_out["duty"]) / n, lo), hi), "rates": cal_out["rates"], "source": str(a.out)}))


if __name__ == "__main__":
    main()
