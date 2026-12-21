"""Tables from an energy RNN sweep (train.py outputs in one directory): per arm and task, seeds pooled.

    python examples/energy_rnn/summarize.py RUN_DIR [--variant same|next]

Columns per task: accuracy with energy on and off (mean, and the seeds' 10th percentile), seeds that met
the criterion (10 epochs over 0.9) and its median epoch, seeds predicting one class throughout, dead
neurons, forced share in training, and the shape of the per-neuron rates (silent share, log10 sd, skew of
the rates and of their logs: a lognormal has skew > 0 and log skew ~ 0, a normal skew ~ 0).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def q10(v):
    v = sorted(v)
    return v[int(0.1 * len(v))] if v else float("nan")


def mean_key(stats, k):
    v = [s[k] for s in stats if k in s]
    return st.mean(v) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--variant", default=None)
    a = ap.parse_args()
    rows = []
    for f in sorted(a.run_dir.glob("*.jsonl")):
        lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        if not lines or lines[0].get("kind") != "config":
            continue
        cfg = lines[0]
        if a.variant and cfg["variant"] != a.variant:
            continue
        arm = f"{cfg['init']}/{cfg['energy']}" + ("" if cfg["energy"] == "none" else f"/d{cfg['dose']:g}")
        if cfg.get("reactivity") is not None:
            arm += f"/r{cfg['reactivity']:g}"
        for r in lines[1:]:
            if r["kind"] != "task_end":
                continue
            crit = [c for c in r["crit_epoch"] if c is not None]
            rs = r["rate_stats"]
            rows.append({
                "variant": cfg.get("variant", "delay"), "arm": arm, "init": cfg["init"], "energy": cfg["energy"],
                "dose": cfg["dose"] if cfg["energy"] != "none" else 0, "task": r["task"], "n": len(r["acc_on"]),
                "on": st.mean(r["acc_on"]), "on_q10": q10(r["acc_on"]), "off": st.mean(r["acc_off"]),
                "crit": len(crit), "crit_ep": st.median(crit) if crit else None,
                "one_class": sum(r["one_class"]), "dead": st.mean(r["dead_share"]),
                "forced": r["forced_train"], "silent": mean_key(rs, "silent"), "log10_sd": mean_key(rs, "log10_sd"),
                "skew": mean_key(rs, "skew"), "log_skew": mean_key(rs, "log_skew")})
    order = {"none": 0, "old": 1, "site": 2, "natural": 3, "lognormal": 4, "self": 5}
    rows.sort(key=lambda r: (r["variant"], r["task"], r["init"], order[r["energy"]], r["dose"]))
    hdr = "| variant | task | arm | seeds | acc on | 10th pct | acc off | met crit | crit epoch | one class | dead | forced | silent | log10 sd | skew | log skew |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for r in rows:
        ce = "-" if r["crit_ep"] is None else f"{r['crit_ep']:.0f}"
        print(f"| {r['variant']} | {r['task']} | {r['arm']} | {r['n']} | {r['on']:.3f} | {r['on_q10']:.3f} | {r['off']:.3f} | "
              f"{r['crit']} | {ce} | {r['one_class']} | {r['dead']:.3f} | {r['forced']:.4f} | {r['silent']:.3f} | "
              f"{r['log10_sd']:.3f} | {r['skew']:.2f} | {r['log_skew']:.2f} |")


if __name__ == "__main__":
    main()
