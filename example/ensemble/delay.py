"""Delayed recall with a growing delay: how long a memory can BasicRNN build with one-step backprop, and
where does energy break it?

    python example/ensemble/delay.py --init zero --energy site --dose 1 --cal CAL.json --out OUT.jsonl
    python example/ensemble/delay.py --init random --energy none --cal-out CAL.json --out OUT.jsonl  # reference

Input: random bits, one-hot (2), a fresh sequence every epoch (nothing to memorize). Target at step t: the
input at t - k (steps before k carry no loss). One-step backprop, as train.py: the net has to build its own
timers (k = 1 first, then 2, 3, ...) rather than receive gradient through time. Each model has its own k:
after --advance consecutive epochs over 0.9 on a held-out sequence, k += 1 (up to --k-max). Chance is 0.5.

Energy as train.py (make_energy); its site mean, KL density and natural rates come from this task's
reference (random init, no energy, --cal-out), measured on its final test; without --cal, the activation mean
(train.activation_mean).

Logged per epoch: each model's k and test accuracy; at the end: each model's largest k passed and the
epoch it passed each k, forced share, the rate shape (train.rate_stats), accuracy with energy off at the
model's current k.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ensemble_rnn import ACTS, EnsembleBasicRNN  # noqa: E402
from old_energy import OldEnergyEnsemble  # noqa: E402
from train import DENSITY_RANGE, add_level_args, make_energy, make_level, rate_stats  # noqa: E402


def bits(M: int, T: int, g: torch.Generator, dev) -> torch.Tensor:
    return F.one_hot(torch.randint(0, 2, (M, T), generator=g), 2).float().to(dev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", choices=["zero", "seizure", "random"], required=True)
    ap.add_argument("--energy", choices=["none", "old", "site", "natural", "lognormal", "self"], required=True)
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--reactivity", type=float, help="setpoint error gradient (default ScanEnergy's; 0 = off)")
    ap.add_argument("--rate-tau", type=float, default=1e4, help="self: steps the setpoint's running average spans")
    ap.add_argument("--self-floor", type=float, default=0.1, help="self: lowest setpoint, x the site mean")
    ap.add_argument("--self-ceiling", type=float, default=10.0, help="self: highest setpoint, x the site mean")
    ap.add_argument("--mean-mult", type=float, default=1.0, help="x the site mean (sensitivity sweeps)")
    ap.add_argument("--act", choices=list(ACTS), default="tanh", help="the hidden nonlinearity")
    add_level_args(ap)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--advance", type=int, default=5, help="consecutive epochs over 0.9 to move to k + 1")
    ap.add_argument("--k-max", type=int, default=40)
    ap.add_argument("--quiet-epochs", type=int, default=0,
                    help="task switch: first this many epochs on 'quiet' (loss = mean h^2, the hidden state silent: "
                         "a task that wants no energy), then delay for --epochs")
    ap.add_argument("--cal", type=Path)
    ap.add_argument("--cal-out", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    M, H = a.seeds, a.hidden
    seeds = [a.seed0 + j for j in range(M)]
    model = EnsembleBasicRNN(M, 2, H, 2, a.act).to(dev)
    model.init(a.init, seeds)
    model.to(dev)
    energy = make_energy(model, a.energy, a.dose, a.sigma, a.cal, "delay", a.seed0, dev, a.reactivity, a.rate_tau,
                         (a.self_floor, a.self_ceiling), a.mean_mult, a.act, a.precision, a.rate_source)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ctl = make_level(a, energy, M, dev, model, opt)
    g = torch.Generator().manual_seed(77_000 + a.seed0)
    X_te = bits(M, a.T, torch.Generator().manual_seed(88_000 + a.seed0), dev)
    k = torch.ones(M, dtype=torch.long, device=dev)
    consec = torch.zeros(M, dtype=torch.long, device=dev)
    passed: list[list[int]] = [[] for _ in range(M)]  # passed[j][i]: epoch model j passed k = i + 1
    ar = torch.arange(M, device=dev)
    fh = open(a.out, "w")
    fh.write(json.dumps({"kind": "config", **{kk: (str(v) if isinstance(v, Path) else v) for kk, v in vars(a).items()}}) + "\n")
    t0 = time.time()

    def run_seq(X, train: bool, keep_h: bool = False, quiet: bool = False):
        h = torch.zeros(M, H, device=dev)
        hit = torch.zeros(M, device=dev)
        cnt = torch.zeros(M, device=dev)
        hs = []
        for t in range(X.shape[1]):
            src = t - k
            live = (src >= 0).float()
            y = X[ar, src.clamp_min(0)].argmax(-1)
            if train and isinstance(energy, OldEnergyEnsemble):
                energy.reset()
            with torch.set_grad_enabled(train):
                out, h = model.step(X[:, t], h)
                loss_m = h.pow(2).mean(1) if quiet else F.cross_entropy(out, y, reduction="none") * live
                loss = loss_m.sum()
                if train and isinstance(energy, OldEnergyEnsemble):
                    loss = loss + energy.aux_loss
            if train:
                opt.zero_grad(set_to_none=True)
                if ctl is not None:
                    ctl.backward(loss)
                else:
                    loss.backward()
                opt.step()
                if ctl is not None:
                    ctl.after_opt()
                    ctl.step(loss_m)
            with torch.no_grad():
                hit += (out.argmax(-1) == y).float() * live
                cnt += live
                if keep_h:
                    hs.append(h.detach().abs())
        return hit / cnt.clamp_min(1), (torch.stack(hs) if hs else None)

    def evaluate(X, keep_h=False, energy_on=True):
        st = None
        if energy is not None:
            energy.enabled = energy_on
            energy.adapt_rates = False
            if ctl is not None:
                ctl.center()
            st = [None if s is None else s.clone() for s in energy.states]
        res = run_seq(X, train=False, keep_h=keep_h)
        if energy is not None:
            energy.enabled = True
            energy.adapt_rates = True
            if ctl is not None:
                ctl.resume()
            for s, s0 in zip(energy.states, st):
                if s is not None and s0 is not None:
                    s.copy_(s0)
        return res

    def setpoint_q():
        if isinstance(energy, OldEnergyEnsemble) or energy is None or energy.sites[0].rate_tau is None:
            return {}
        r = energy.sites[0].rate.view(M, H).median(1).values.float().cpu()
        return {"setpoint_med_log10_q10_med_q90": [round(float(v), 3) for v in torch.quantile(
            r.log10(), torch.tensor([0.1, 0.5, 0.9]))]}

    for ep in range(a.quiet_epochs):  # the task switch's first task: keep the hidden state silent
        run_seq(bits(M, a.T, g, dev), train=True, quiet=True)
        qrow = {"kind": "quiet_epoch", "epoch": ep}
        if energy is not None:
            qrow["forced"] = round(energy.forced_share(), 6)
        _, hs_q = evaluate(X_te, keep_h=True)
        if energy is not None:
            energy.forced_share()
        qrow["mean_abs_h"] = [round(float(v), 5) for v in hs_q.mean((0, 2))]
        if ep % 10 == 0:
            qrow.update(setpoint_q())
            if ctl is not None:
                qrow.update(ctl.quantiles())
        fh.write(json.dumps(qrow) + "\n")
    forced = 0.0
    for ep in range(a.epochs):
        run_seq(bits(M, a.T, g, dev), train=True)
        if energy is not None:
            forced += energy.forced_share() / a.epochs
        acc, _ = evaluate(X_te)
        if energy is not None:
            energy.forced_share()
        consec = torch.where(acc > 0.9, consec + 1, torch.zeros_like(consec))
        adv = (consec >= a.advance) & (k < a.k_max)
        for j in adv.nonzero().flatten().tolist():
            passed[j].append(ep)
        k = k + adv.long()
        consec = torch.where(adv, torch.zeros_like(consec), consec)
        erow = {"kind": "epoch", "epoch": ep, "k": k.tolist(), "acc": [round(float(v), 4) for v in acc]}
        if ep % 10 == 0:
            erow.update(setpoint_q())
            if ctl is not None:
                erow.update(ctl.quantiles())
        fh.write(json.dumps(erow) + "\n")
        if ep % 100 == 0:
            kp = torch.tensor([len(p) for p in passed]).float()
            print(f"ep {ep}: k passed mean {kp.mean():.2f} max {kp.max():.0f} {time.time() - t0:.0f}s", flush=True)
    acc_on, hs = evaluate(X_te, keep_h=True)
    acc_off = evaluate(X_te, energy_on=False)[0] if energy is not None else acc_on
    mean_abs = hs.mean(0)
    model_mean = mean_abs.mean(1, keepdim=True)
    rates = (mean_abs / model_mean.clamp_min(1e-12)).cpu()
    duty = (hs > 0.1 * model_mean[None]).float().mean(0).cpu()
    kp = [len(p) for p in passed]
    extra = {} if ctl is None else ctl.stats()
    if not isinstance(energy, OldEnergyEnsemble) and energy is not None and energy.sites[0].rate_tau is not None:  # where self-set setpoints settled
        sp = energy.sites[0].rate.view(M, H).cpu()
        extra |= {"setpoint_stats": [rate_stats(sp[j]) for j in range(M)],
                 "setpoints": [[round(float(v), 4) for v in sp[j]] for j in range(M)]}
    fh.write(json.dumps({**extra,
        "kind": "end", "seconds": round(time.time() - t0, 1), "k_passed": kp, "passed_epochs": passed,
        "k_now": k.tolist(), "acc_on": [round(float(v), 4) for v in acc_on], "acc_off": [round(float(v), 4) for v in acc_off],
        "forced_train": round(forced, 6), "model_mean_abs_h": [round(float(v), 5) for v in model_mean[:, 0]],
        "rate_stats": [rate_stats(rates[j]) for j in range(M)],
        "rates": [[round(float(v), 4) for v in rates[j]] for j in range(M)]}) + "\n")
    fh.close()
    print(f"end: k passed mean {sum(kp) / M:.2f} median {sorted(kp)[M // 2]} max {max(kp)} forced {forced:.4f} "
          f"{time.time() - t0:.0f}s", flush=True)
    if a.cal_out is not None:
        lo, hi = DENSITY_RANGE
        a.cal_out.write_text(json.dumps({
            "variant": "delay", "site_mean": float(model_mean.mean()), "density": min(max(float(duty.mean()), lo), hi),
            "rates": [float(v) for v in rates.reshape(-1)], "source": str(a.out)}))


if __name__ == "__main__":
    main()
