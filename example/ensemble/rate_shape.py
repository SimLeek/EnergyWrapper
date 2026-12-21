"""Do a healthy net's per-neuron rates come out lognormal on their own? Fits to train.py's logged rates.

    python example/ensemble/rate_shape.py RUN_DIR

The question: should energy's per-neuron setpoints be forced lognormal ("lognormal" arm), or copied from a
healthy net ("natural")? Cortex's rates are lognormal (Buzsaki & Mizuseki 2014). One account (Roxin et al.
2011): a roughly Gaussian input through an expansive nonlinearity gives a lognormal-like rate, while a
saturating one squeezes the tail. tanh saturates at 1, and BasicRNN's tanh rates are narrow and not
lognormal; this checks softplus, leaky ReLU and ReLU at widths up to 1024, trained (no energy) and at
init (--epochs 0), so the shape from training can be told from the shape of the architecture.

Rates as train.py logs them: each neuron's mean |h| on the task's final test, over its model's mean.
Per model, on its live neurons (rate > 1e-3; the silent share is reported apart): the maximum-likelihood
normal, lognormal and gamma (2 parameters each, so the higher log-likelihood is the better fit), and the
moments of log rate (a lognormal has log skew 0 and log excess kurtosis 0).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import torch


def gamma_ll(x: torch.Tensor) -> float:
    """Gamma MLE log-likelihood: shape from ln k - digamma(k) = ln mean - mean ln (Newton), scale mean / k."""
    n, m = x.numel(), x.mean()
    s = float(m.log() - x.log().mean())
    if s <= 1e-9:
        return math.inf  # all equal
    k = torch.tensor((3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s), dtype=torch.float64)
    for _ in range(50):
        f = k.log() - torch.digamma(k) - s
        k = (k - f / (1 / k - torch.polygamma(1, k))).clamp_min(1e-6)
    theta = m / k
    return float((k - 1) * x.log().sum() - x.sum() / theta - n * torch.lgamma(k) - n * k * theta.log())


def fits(r: list[float]) -> dict | None:
    x = torch.tensor(r, dtype=torch.float64)
    live = x[x > 1e-3]
    n = live.numel()
    if n < 8:
        return None
    lg = live.log()
    lo_var, x_var = lg.var(unbiased=False), live.var(unbiased=False)
    if lo_var <= 0 or x_var <= 0:
        return None
    half_log_2pi = 0.5 * math.log(2 * math.pi)
    ll = {"normal": float(-n * (half_log_2pi + 0.5 * x_var.log() + 0.5)),
          "lognormal": float(-lg.sum() - n * (half_log_2pi + 0.5 * lo_var.log() + 0.5)),
          "gamma": gamma_ll(live)}
    z = (lg - lg.mean()) / lo_var.sqrt()
    return {"silent": float((x <= 1e-3).double().mean()), "log10_sd": float(lg.std() / math.log(10)),
            "log_skew": float(z.pow(3).mean()), "log_exkurt": float(z.pow(4).mean() - 3),
            "best": max(ll, key=ll.get), "ll_logn_minus_gamma": (ll["lognormal"] - ll["gamma"]) / n,
            "ll_logn_minus_normal": (ll["lognormal"] - ll["normal"]) / n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    a = ap.parse_args()
    rows = []
    for f in sorted(a.run_dir.glob("*.jsonl")):
        lines = [json.loads(v) for v in f.read_text().splitlines() if v.strip()]
        if not lines or lines[0].get("kind") != "config":
            continue
        cfg = lines[0]
        for r in lines[1:]:
            if r["kind"] != "task_end":
                continue
            fs = [v for v in (fits(m) for m in r["rates"]) if v is not None]
            if not fs:
                continue
            rows.append({"act": cfg.get("act", "tanh"), "width": cfg["hidden"], "variant": cfg["variant"],
                         "trained": cfg["epochs"] > 0, "task": r["task"], "models": len(fs),
                         "acc": st.mean(r["acc_on"]), **{k: st.mean(v[k] for v in fs) for k in
                         ("silent", "log10_sd", "log_skew", "log_exkurt", "ll_logn_minus_gamma", "ll_logn_minus_normal")},
                         **{f"best_{b}": sum(v["best"] == b for v in fs) for b in ("lognormal", "gamma", "normal")}})
    rows.sort(key=lambda r: (r["variant"], r["task"], r["act"], r["width"], r["trained"]))
    hdr = ("| variant | task | act | width | trained | acc | silent | log10 sd | log skew | log ex. kurt | "
           "best: logn / gamma / normal | LL logn-gamma | LL logn-normal |")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for r in rows:
        print(f"| {r['variant']} | {r['task']} | {r['act']} | {r['width']} | {'yes' if r['trained'] else 'init'} | "
              f"{r['acc']:.3f} | {r['silent']:.3f} | {r['log10_sd']:.3f} | {r['log_skew']:.2f} | {r['log_exkurt']:.2f} | "
              f"{r['best_lognormal']} / {r['best_gamma']} / {r['best_normal']} | {r['ll_logn_minus_gamma']:+.3f} | "
              f"{r['ll_logn_minus_normal']:+.3f} |")


if __name__ == "__main__":
    main()
