"""Relay-BP logical error rate on many shots, using only its parallel batch call (fast).

    RAYON_NUM_THREADS=4 python relay_ler.py --rounds 12 --ps 0.0015 0.002 0.003 --shots 20000 \
        --out results/repro/relay_ler_r12.csv

compare_fast_decoders.py times every decoder one shot at a time (comparable ms/shot) and runs Relay-BP's
batch calls only on --relay-batch shots. This script is for accuracy: it decodes --shots shots per p with
ObservableDecoderRunner.decode_batch(parallel=True) in chunks, with the same decoder settings and the
same DEM as compare_fast_decoders.py, and reports LER with a Wilson 95% interval. Set RAYON_NUM_THREADS
to limit the cores it uses. Wall time is reported but is not a per-core timing.
"""
import argparse
import csv
import os
import time

import numpy as np
import scipy.sparse as sp

import compare_fast_decoders as cfd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb72")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--ps", type=float, nargs="+", default=[0.0015, 0.002, 0.003])
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", default="results/repro/relay_ler_r12.csv")
    a = ap.parse_args()
    a.decoders = ["relay"]

    import relay_bp
    for i, p in enumerate(a.ps):
        circ, L, decs = cfd.setup(a, p)
        runner = relay_bp.ObservableDecoderRunner(decs["relay"], sp.csr_matrix(L, dtype=np.uint8))
        sampler = circ.compile_detector_sampler(seed=a.seed + 1000 * i)
        fails = n = 0
        t0 = time.perf_counter()
        while n < a.shots:
            m = min(a.chunk, a.shots - n)
            dets, obs = sampler.sample(m, separate_observables=True)
            dets, obs = dets.astype(np.uint8), obs.astype(np.uint8)
            res = np.asarray(runner.decode_batch(dets, parallel=True, progress_bar=False), dtype=np.uint8)
            pred = res if res.shape == obs.shape else ((L @ res.T) % 2).T
            fails += int((pred != obs).any(axis=1).sum())
            n += m
            print(f"  p={p}: {n}/{a.shots} shots | relay: {fails}", flush=True)
        secs = time.perf_counter() - t0
        lo, hi = cfd.wilson(fails, n)
        print(f"RESULT p={p} relay batch-parallel LER={100 * fails / n:.3f}% ({100 * lo:.3f}%-{100 * hi:.3f}%) "
              f"[{fails}/{n}] wall {secs:.0f}s", flush=True)
        new = not os.path.exists(a.out)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["code", "rounds", "p", "decoder", "mode", "threads", "shots", "fails", "ler",
                            "wilson_lo", "wilson_hi", "wall_s"])
            w.writerow([a.code, a.rounds, p, "relay", "batch-parallel", os.environ.get("RAYON_NUM_THREADS", "all"),
                        n, fails, fails / n, lo, hi, secs])


if __name__ == "__main__":
    main()
