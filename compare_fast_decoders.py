"""
Compare classical decoders on identical bb72 samples: accuracy (with Wilson 95% intervals) and CPU time.

  bposd  - BP+OSD-CS (ldpc), our Stage 1 baseline           (Roffe et al. 2020)
  bplsd  - BP+LSD (ldpc 2.x; the released version is serial) (Hillmann et al. 2025)
  relay  - Relay-BP (pip install relay-bp, Rust core)        (Mueller et al. 2025)

Every decoder sees the same shots. Timing is per shot, one shot at a time, in one process, so the
numbers are comparable with each other and with run_stage1.py output. Shots are split across
worker processes only to save wall-clock time; each worker still decodes one shot at a time.
Relay-BP is also timed on a whole batch with its own batch call, on one core and in parallel
(--relay-batch); the parallel number uses all cores, so it is not comparable with the others.

    python compare_fast_decoders.py --ps 0.0015 0.002 0.003 --shots 2000 --workers 8

Writes results/fast_decoders.csv and prints one RESULT line per (p, decoder).
"""
import argparse
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp

from bb_code import get_code
from circuit import build_memory_circuit
from decoders import dem_to_matrices, make_bposd

_CACHE = {}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def make_bplsd(H, priors, max_iter=30, order=7):
    try:
        from ldpc import BpLsdDecoder
    except ImportError:
        from ldpc.bplsd_decoder import BpLsdDecoder
    base = dict(error_channel=list(np.clip(priors, 1e-12, 0.5 - 1e-12)), max_iter=max_iter,
                bp_method="minimum_sum", schedule="serial")
    for extra in (dict(lsd_method="lsd_cs", lsd_order=order), dict(osd_method="lsd_cs", osd_order=order)):
        try:
            return BpLsdDecoder(sp.csr_matrix(H), **base, **extra)
        except TypeError:
            continue
    raise RuntimeError("BpLsdDecoder signature not recognised; run help(BpLsdDecoder) and adjust make_bplsd")


def make_relay(H, priors):
    import relay_bp
    # settings from the relay-bp README example
    return relay_bp.RelayDecoderF32(
        sp.csr_matrix(H, dtype=np.uint8),
        error_priors=np.asarray(priors, dtype=np.float64),
        gamma0=0.65, pre_iter=80, num_sets=100, set_max_iter=60,
        gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)


FACTORIES = {"bposd": lambda H, pr, a: make_bposd(H, pr, max_iter=100, osd_order=a.osd_order),
             "bplsd": lambda H, pr, a: make_bplsd(H, pr, max_iter=a.lsd_iter, order=a.osd_order),
             "relay": lambda H, pr, a: make_relay(H, pr)}


def setup(a, p):
    key = (a.code, a.rounds, p)
    if key not in _CACHE:
        circ = build_memory_circuit(get_code(a.code), a.rounds, p, "Z")
        H, L, priors = dem_to_matrices(circ.detector_error_model(decompose_errors=False))
        decs = {name: FACTORIES[name](H, priors, a) for name in a.decoders}
        _CACHE[key] = (circ, sp.csr_matrix(L), decs)
    return _CACHE[key]


def run_chunk(job):
    a, p, seed, shots = job
    circ, L, decs = setup(a, p)
    dets, obs = circ.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, obs = dets.astype(np.uint8), obs.astype(np.uint8)
    out = {}
    for name, dec in decs.items():
        fails, t0 = 0, time.perf_counter()
        for i in range(shots):
            e = np.asarray(dec.decode(dets[i]), dtype=np.uint8)
            fails += int(((L @ e) % 2 != obs[i]).any())
        out[name] = (fails, time.perf_counter() - t0)
    return shots, out


def relay_batch_time(a, p, seed, shots):
    """Time Relay-BP's own batch calls. Returns [(mode, fails, secs)].

    batch-1core   : RelayDecoder.decode_batch (serial, in Rust; no Python loop per shot)
    batch-parallel: ObservableDecoderRunner(...).decode_batch(parallel=True), all CPU cores.
                    In relay-bp, parallel=True belongs to ObservableDecoderRunner, not to the decoder
                    (github.com/trmue/relay, README and issue #47). In relay-bp 0.2.x it returns fault columns, which we translate with L.
    """
    import relay_bp
    circ, L, decs = setup(a, p)
    dets, obs = circ.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, obs = dets.astype(np.uint8), obs.astype(np.uint8)
    dec = decs["relay"]
    out = []

    t0 = time.perf_counter()
    e = np.asarray(dec.decode_batch(dets), dtype=np.uint8)
    secs = time.perf_counter() - t0
    out.append(("batch-1core", int(((L @ e.T) % 2 != obs.T).any(axis=0).sum()), secs))

    try:
        runner = relay_bp.ObservableDecoderRunner(dec, sp.csr_matrix(L, dtype=np.uint8))
        t0 = time.perf_counter()
        res = np.asarray(runner.decode_batch(dets, parallel=True, progress_bar=False), dtype=np.uint8)
        secs = time.perf_counter() - t0
        # relay-bp 0.2.x returns fault columns (shots x mechanisms); translate with L like everywhere else
        pred = res if res.shape == obs.shape else ((L @ res.T) % 2).T
        out.append(("batch-parallel", int((pred != obs).any(axis=1).sum()), secs))
    except Exception as err:
        print(f"  relay batch-parallel skipped: {type(err).__name__}: {err}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb72")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--ps", type=float, nargs="+", default=[0.0015, 0.002, 0.003])
    ap.add_argument("--decoders", nargs="+", default=["bposd", "bplsd", "relay"], choices=list(FACTORIES))
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--osd-order", type=int, default=7)
    ap.add_argument("--lsd-iter", type=int, default=30, help="BP iterations before LSD (Hillmann et al. use 30)")
    ap.add_argument("--relay-batch", type=int, default=2000, help="shots for the parallel batch timing; 0 skips")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="results/fast_decoders.csv")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["code", "rounds", "p", "decoder", "mode", "shots", "fails", "ler",
                        "wilson_lo", "wilson_hi", "ms_per_shot", "ms_per_round"])
        for p in a.ps:
            seed = a.seed + int(p * 1e7)
            jobs = [(a, p, seed + k, min(a.chunk, a.shots - k * a.chunk))
                    for k in range((a.shots + a.chunk - 1) // a.chunk)]
            shots, fails, secs = 0, {d: 0 for d in a.decoders}, {d: 0.0 for d in a.decoders}
            for s, out in pool.map(run_chunk, jobs):
                shots += s
                for d, (k, t) in out.items():
                    fails[d] += k
                    secs[d] += t
                print(f"  p={p}: {shots}/{a.shots} shots | " +
                      " | ".join(f"{d}: {fails[d]}" for d in a.decoders), flush=True)
            rows = [(d, "one-at-a-time", shots, fails[d], secs[d]) for d in a.decoders]
            if "relay" in a.decoders and a.relay_batch:
                for mode, k, t in relay_batch_time(a, p, seed + 10_000, a.relay_batch):
                    rows.append(("relay", mode, a.relay_batch, k, t))
            for d, mode, n, k, t in rows:
                lo, hi = wilson(k, n)
                ms = 1e3 * t / n
                print(f"RESULT p={p} {d:6s} {mode:16s} LER={k / n:.3%} ({lo:.3%}-{hi:.3%}) "
                      f"[{k}/{n}] {ms:.2f} ms/shot", flush=True)
                w.writerow([a.code, a.rounds, p, d, mode, n, k, k / n, lo, hi, ms, ms / a.rounds])
                f.flush()


if __name__ == "__main__":
    main()
