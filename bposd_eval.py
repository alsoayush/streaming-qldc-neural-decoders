"""BP+OSD baselines for any code / noise setting (Stages 4 and 5). Runs on CPU.

    Stage 4 (erasure; points are erasure rates pe, Pauli strength fixed):
      python bposd_eval.py --code bb72 --rounds 6 --pauli-p 0.001 --ps 0.005 0.01 0.02 0.03 --decoders aware blind --out results/stage4_bposd.csv
    Stage 5 (lifted-product code, Pauli noise):
      python bposd_eval.py --code lp200 --rounds 6 --ps 0.002 0.003 0.004 --decoders full --out results/stage5_bposd.csv

Decoders (all BP+OSD-CS7, serial min-sum, 100 iterations, full syndrome history):
  full / aware : decode with every detector, including herald detectors (loss-aware)
  blind        : herald detectors deleted from the error model and the syndrome (loss-blind);
                 erasure mechanisms then look like ordinary depolarising errors at their base rate
CSV columns match results/stage1_stim.csv (p = Pauli strength, or pe in erasure mode).
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp

_W = {}


def dem_matrices(dem, drop=frozenset()):
    """(H, L, priors) from a DEM, with detectors in `drop` removed; merges duplicate columns."""
    dem = dem.flattened()
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if t.val not in drop:
                    dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        if not dets:
            continue
        key = (frozenset(dets), frozenset(obs))
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)
    keep = [d for d in range(dem.num_detectors) if d not in drop]
    remap = {d: i for i, d in enumerate(keep)}
    keys = list(merged)
    pri = np.array([merged[k] for k in keys])
    hr, hc, lr, lc = [], [], [], []
    for col, (dets, obs) in enumerate(keys):
        hr += [remap[d] for d in dets]; hc += [col] * len(dets)
        lr += list(obs); lc += [col] * len(obs)
    H = sp.csc_matrix((np.ones(len(hr), np.uint8), (hr, hc)), shape=(len(keep), len(keys)))
    L = sp.csc_matrix((np.ones(len(lr), np.uint8), (lr, lc)), shape=(dem.num_observables, len(keys)))
    return H, L, pri, np.array(keep)


def _init(code, rounds, basis, point, pauli_p, decoders):
    from circuit_loss import herald_mask
    from decoders import make_bposd
    from noise import dem_of, make_circuit
    circ = make_circuit(code, rounds, basis, point, pauli_p)
    dem = dem_of(circ)
    hm = herald_mask(circ)
    _W.update(circ=circ, dec={})
    for d in decoders:
        drop = frozenset(np.nonzero(hm)[0].tolist()) if d == "blind" else frozenset()
        H, L, pri, keep = dem_matrices(dem, drop)
        _W["dec"][d] = (make_bposd(H, pri), L.tocsr(), keep)


def _batch(args):
    seed, n = args
    dets, obs = _W["circ"].compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
    out = {}
    for name, (dec, L, keep) in _W["dec"].items():
        t = time.time()
        fails = 0
        for i in range(n):
            e = dec.decode(dets[i, keep].astype(np.uint8))
            fails += int((((L @ e) % 2) != obs[i]).any())
        out[name] = (fails, time.time() - t)
    return n, out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb72")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--basis", default="Z")
    ap.add_argument("--ps", type=float, nargs="+", required=True)
    ap.add_argument("--pauli-p", type=float, default=None)
    ap.add_argument("--decoders", nargs="+", default=["full"])
    ap.add_argument("--max-errors", type=int, default=50)
    ap.add_argument("--max-shots", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    new = not os.path.exists(a.out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["code", "rounds", "basis", "p", "decoder", "window", "commit", "osd_order",
                        "shots", "errors", "ler_shot", "ler_round", "ms_per_shot", "pauli_p"])
        for p in a.ps:
            t0 = time.time()
            with ProcessPoolExecutor(a.workers, initializer=_init,
                                     initargs=(a.code, a.rounds, a.basis, p, a.pauli_p,
                                               a.decoders)) as pool:
                shots, errs, secs = 0, {d: 0 for d in a.decoders}, {d: 0.0 for d in a.decoders}
                seed = a.seed * 1_000_003 + int(p * 1e7)
                while shots < a.max_shots and min(errs.values()) < a.max_errors:
                    nb = max(1, min(a.workers, (a.max_shots - shots + a.batch - 1) // a.batch))
                    for n, out in pool.map(_batch, [(seed + k, a.batch) for k in range(nb)]):
                        shots += n
                        for d, (e, t) in out.items():
                            errs[d] += e; secs[d] += t
                    seed += nb
                    print(f"  {a.code} r{a.rounds} point={p}: {shots} shots | " +
                          " | ".join(f"{d}: {errs[d]}" for d in a.decoders) +
                          f" | {time.time() - t0:.0f}s", flush=True)
            for d in a.decoders:
                ler = errs[d] / shots
                print(f"RESULT {a.code} r{a.rounds} point={p} {d:6s} LER/shot={ler:.4e} "
                      f"({errs[d]}/{shots}) {1e3 * secs[d] / shots:.0f} ms/shot", flush=True)
                w.writerow([a.code, a.rounds, a.basis, p, d, "", "", 7, shots, errs[d], ler,
                            1 - (1 - ler) ** (1 / a.rounds), 1e3 * secs[d] / shots,
                            a.pauli_p if a.pauli_p is not None else ""])
                f.flush()


if __name__ == "__main__":
    main()
