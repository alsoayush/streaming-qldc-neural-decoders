"""Stage 3 headline: accuracy vs compute per round, swept over the cache-refresh interval k.

    python -m stage2.stage3_eval --ckpt checkpoints/s3_cache.npz --split test

For each refresh interval k (refresh after rounds k, 2k, ... and before readout) and each p:
  LER/shot, LER/round, transformer-layer applications per round (analytic compute), and
  measured GPU time per round per shot (batched). Writes results/stage3.csv and
  results/stage3_accuracy_vs_compute.png (BP+OSD on the same rounds as dashed references).
"""
import argparse
import time

import numpy as np

from .backends import make_backend
from .common import (append_csv, bposd_reference, layers_per_round, load_ckpt,
                     logical_failures, n_refreshes)
from .data import ShotSet

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rounds", type=int, default=None, help="default: the training rounds")
    ap.add_argument("--ps", type=float, nargs="+", default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=None, help="0 = final refresh only")
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--bposd-csv", default="results/stage1_stim.csv")
    ap.add_argument("--out", default="results/stage3.csv")
    ap.add_argument("--plot", default="results/stage3_accuracy_vs_compute.png")
    a = ap.parse_args()

    mc, params, meta = load_ckpt(a.ckpt)
    t = meta["args"]
    code, basis = t["code"], t["basis"]
    rounds = a.rounds or t["rounds"]
    ps = a.ps or t["val_ps"]
    ks = a.ks if a.ks is not None else t.get("refresh_choices", [0])
    shots = ShotSet(code, rounds, basis, ps, a.split, max_per_p=a.max_shots,
                    pauli_p=t.get("pauli_p"), heralds=t.get("heralds", "none"))
    T = shots.layout.n_rounds
    b = make_backend("torch", mc, shots.layout.adj, device=a.device)
    b.load_params(params)
    ref = bposd_reference(a.bposd_csv, rounds=rounds, code=code)
    ref_win = bposd_reference(a.bposd_csv, decoder="window", rounds=rounds, code=code)

    rows = []
    print(f"{a.ckpt} | {code} r{rounds} ({T} detector rounds) | {a.split} | "
          f"{mc.n_layers} fast layers/round + {mc.n_refine} refresh layers")
    for k in ks:
        kk = k or None
        lpr = layers_per_round(mc, T, kk)
        b.predict(shots.batch(np.arange(min(a.batch, len(shots))))[0], kk)   # warm-up
        for p in ps:
            idx = shots.indices_for(p)
            fails, secs = 0, 0.0
            for s in range(0, len(idx), a.batch):
                x, y = shots.batch(idx[s:s + a.batch])
                b.sync()
                t0 = time.perf_counter()
                probs = b.predict(x, kk)
                b.sync()
                secs += time.perf_counter() - t0
                fails += int(logical_failures(probs, y).sum())
            n = len(idx)
            ler = fails / n
            us_round = 1e6 * secs / n / T
            row = dict(ckpt=a.ckpt, split=a.split, code=code, rounds=rounds, p=p,
                       k=k or "final", refreshes=n_refreshes(T, kk), layers_per_round=lpr,
                       us_per_round_per_shot=us_round, shots=n, errors=fails, ler_shot=ler,
                       ler_round=1 - (1 - ler) ** (1 / rounds),
                       bposd_full=ref.get(p, ""), bposd_window=ref_win.get(p, ""))
            rows.append(row)
            append_csv(a.out, row)
            r = f" | BP+OSD {ref[p]:.4f}" if p in ref else ""
            print(f"k={str(k or 'final'):>5s} p={p:<7g} LER/shot {ler:.4f} ({fails}/{n}) | "
                  f"{lpr:5.2f} layers/round | {us_round:6.2f} us/round/shot{r}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for i, p in enumerate(ps):
        pts = sorted((r["layers_per_round"], r["ler_shot"], r["k"]) for r in rows if r["p"] == p)
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        c = SERIES[i % len(SERIES)]
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=6, label=f"p = {p}")
        for x_, y_, k_ in pts:
            ax.annotate(f"k={k_}", (x_, y_), xytext=(4, 4), textcoords="offset points",
                        fontsize=8, color=MUTED)
        if p in ref:
            ax.axhline(ref[p], color=c, lw=1.2, ls="--", alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("transformer layers per round (compute)", color=MUTED)
    ax.set_ylabel(f"LER per shot ({rounds} rounds)", color=MUTED)
    ax.set_title("Cache refresh: accuracy vs compute  (dashed: BP+OSD)", color=INK, fontsize=11)
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(a.plot, dpi=150, facecolor="white")
    print(f"saved {a.out} and {a.plot}")


if __name__ == "__main__":
    main()
