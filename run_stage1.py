"""
Stage 1: baseline logical error rates for a BB code memory experiment.

Compares, on identical samples:
  * full   - BP+OSD on the whole syndrome history (accuracy reference)
  * window - BP+OSD in sliding windows (the streaming baseline)

Example (quick run, ~minutes):
    python run_stage1.py --code bb72 --rounds 6 --ps 0.002 0.003 0.004

Gross code baseline (slower; use more workers):
    python run_stage1.py --code gross --rounds 12 --ps 0.002 0.003 0.004 0.005 \
        --window 6 --commit 3 --workers 8 --max-errors 100 --max-shots 20000

Results are appended to results/stage1.csv. Plot them with plot_stage1.py.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bb_code import get_code
from circuit import build_memory_circuit, detector_rounds
from decoders import dem_to_matrices, FullDecoder, SlidingWindowDecoder

_CACHE = {}  # per-process cache: settings -> (circuit, decoders)


def _setup(cfg, p):
    key = (cfg["code"], cfg["rounds"], cfg["basis"], p, cfg["window"],
           cfg["commit"], cfg["max_iter"], cfg["osd_order"], tuple(cfg["decoders"]))
    if key in _CACHE:
        return _CACHE[key]
    code = get_code(cfg["code"])
    circ = build_memory_circuit(code, cfg["rounds"], p, cfg["basis"])
    dem = circ.detector_error_model(decompose_errors=False)
    H, L, priors = dem_to_matrices(dem) # 432 x 15840
    kw = dict(max_iter=cfg["max_iter"], osd_order=cfg["osd_order"])
    decs = {}
    if "full" in cfg["decoders"]:
        decs["full"] = FullDecoder(H, L, priors, **kw)
    if "window" in cfg["decoders"]:
        decs["window"] = SlidingWindowDecoder(
            H, L, priors, detector_rounds(circ), cfg["window"], cfg["commit"], **kw)
    
    # cache since they're identical for every shot at a given p, and building them is slow. Stim has to find ~51k faults and sliding window decoder builds a seperate BP+OSD decoder for each window
    _CACHE[key] = (circ, decs)
    return _CACHE[key]


def run_batch(args):
    cfg, p, seed, shots = args
    circ, decs = _setup(cfg, p)

    # Stim simulates the noisy circuit shots times. For each shot it gives:
    # dets[i]: the 432 detector bits (what the decoder sees)
    # obs[i]: the 12 true observable flips (the answer key)

    dets, obs = circ.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True)
    dets = dets.astype(np.uint8)
    obs = obs.astype(np.uint8)
    out = {}
    for name, dec in decs.items():
        t0 = time.perf_counter()
        errors = 0
        for i in range(shots):
            # recieves one shot's 432 detector bits
            pred = dec.decode(dets[i]) # decider sees only the decoder

            # if any of the 12 wrong -> this shot failed
            errors += int((pred != obs[i]).any())
        out[name] = (errors, time.perf_counter() - t0)
    return shots, out


def describe(cfg, p):
    code = get_code(cfg["code"]) # [[72,12,6]]
    circ = build_memory_circuit(code, cfg["rounds"], p, cfg["basis"])
    dem = circ.detector_error_model(decompose_errors=False)  # raises if a detector is non-deterministic
    H, L, priors = dem_to_matrices(dem)
    print(code.summary())
    print(f"circuit: {circ.num_qubits} qubits, {circ.num_detectors} detectors, "
          f"{circ.num_observables} observables, {cfg['rounds']} rounds, basis {cfg['basis']}")
    # 144 qbits, 432 detectors (for 6, 864 for 12 rounds: 72 x num of rounds), 12 observables
    print(f"DEM at p={p}: {H.shape[1]} error mechanisms, "
          f"max column weight {int(H.sum(0).max())}")
    # 15840 mechanisms (for 6 rounds, more for more rounds)
    if "window" in cfg["decoders"]:
        sw = SlidingWindowDecoder(H, L, priors, detector_rounds(circ),
                                  cfg["window"], cfg["commit"],
                                  decoder_factory=lambda *a, **k: None)
        print("windows (rounds):", [(w.start, w.end) for w in sw.windows])
        # 5 for 6 rounds, 11 for 12 rounds
    # input()


def sanity_check(cfg):
    """With p = 0 every detector must stay silent and every decoder must predict no flip."""
    code = get_code(cfg["code"])
    circ = build_memory_circuit(code, cfg["rounds"], 0.0, cfg["basis"])
    dets, obs = circ.compile_detector_sampler(seed=1).sample(20, separate_observables=True)
    assert not dets.any() and not obs.any(), "noiseless circuit fired a detector/observable"
    print("sanity: noiseless circuit is silent  ✓")


def save_samples(cfg, p, n, seed):
    """Dump raw samples for Stage 2 (neural decoder training)."""
    code = get_code(cfg["code"])
    circ = build_memory_circuit(code, cfg["rounds"], p, cfg["basis"])
    dets, obs = circ.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
    coords = circ.get_detector_coordinates()
    coords = np.array([coords[i] for i in range(circ.num_detectors)])
    os.makedirs("data", exist_ok=True)
    path = f"data/{cfg['code']}_r{cfg['rounds']}_{cfg['basis']}_p{p}.npz"

    # np.packbits to pack 8 per byte to save space
    np.savez_compressed(path, dets=np.packbits(dets, axis=1), obs=obs,
                        num_detectors=circ.num_detectors, det_coords=coords,
                        hx=code.hx, hz=code.hz, p=p, rounds=cfg["rounds"])
    print(f"saved {n} samples -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb72", choices=["bb72", "bb90", "gross"])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--basis", default="Z", choices=["Z", "X"])
    ap.add_argument("--ps", type=float, nargs="+", default=[0.002, 0.003, 0.004])
    ap.add_argument("--decoders", nargs="+", default=["full", "window"],
                    choices=["full", "window"])
    ap.add_argument("--window", type=int, default=3, help="window size W in rounds")
    ap.add_argument("--commit", type=int, default=1, help="commit size C in rounds")
    ap.add_argument("--max-iter", type=int, default=100, help="BP iterations")
    ap.add_argument("--osd-order", type=int, default=7)
    ap.add_argument("--max-errors", type=int, default=50,
                    help="stop a p-value once every decoder has this many failures")
    ap.add_argument("--max-shots", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--save-samples", type=int, default=0,
                    help="also save this many raw samples per p to data/ for Stage 2")
    ap.add_argument("--out", default="results/stage1.csv")
    a = ap.parse_args()

    cfg = dict(code=a.code, rounds=a.rounds, basis=a.basis, window=a.window,
               commit=a.commit, max_iter=a.max_iter, osd_order=a.osd_order,
               decoders=a.decoders)
    sanity_check(cfg)
    describe(cfg, a.ps[0])

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new_file = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        w = csv.writer(f)
        if new_file:
            w.writerow(["code", "rounds", "basis", "p", "decoder", "window", "commit",
                        "osd_order", "shots", "errors", "ler_shot", "ler_round",
                        "ms_per_shot"])
        for p in a.ps:
            if a.save_samples:
                save_samples(cfg, p, a.save_samples, a.seed)
            shots = 0
            errs = {d: 0 for d in a.decoders}
            secs = {d: 0.0 for d in a.decoders}
            seed = a.seed + int(p * 1e7)
            t_start = time.time()
            
            """
            Why count failures instead of fixing the number of shots: the precision of an error rate depends on how many failures you've seen, not on how many shots. 
            The relative uncertainty is roughly 1/√(failures):
            """
            
            # default max shots 5k, max errors 50 (should be as long as the time allows, esp at lowest p)
            while shots < a.max_shots and min(errs.values()) < a.max_errors:
                n_batches = max(1, min(a.workers,
                                       (a.max_shots - shots + a.batch - 1) // a.batch))
                jobs = [(cfg, p, seed + k, a.batch) for k in range(n_batches)]
                seed += n_batches
                for s, out in pool.map(run_batch, jobs):
                    shots += s
                    for d, (e, t) in out.items():
                        errs[d] += e
                        secs[d] += t
                print(f"  p={p}: {shots} shots | " +
                      " | ".join(f"{d}: {errs[d]} fails" for d in a.decoders) +
                      f" | {time.time() - t_start:.0f}s", flush=True)
            for d in a.decoders:
                """
                2 ways of reporting error rate


                Per shot: the fraction of whole experiments (all 6 rounds) that failed. Simple, but it depends on how many rounds we run: more rounds, more chances to fail.

                Per round: Surviving all R rounds has probability (1 − ε)^R = 1 − ler, so ε = 1 − (1 − ler)^(1/R). This lets us compare runs with different numbers of rounds, e.g. our 6-round and 12-round results.

                eg: 1.05% per shot over 6 rounds gives 1 − 0.9895^(1/6) ≈ 0.18% per round.
                """
                ler = errs[d] / shots # logical error rate PER SHOT (fraction of whole experiments i.e 6 rounds that failed)
                ler_round = 1 - (1 - ler) ** (1 / a.rounds) # logical error rate PER ROUND; if each round had a failure chance ε, what ε gives this per-shot rate?

                ms = 1e3 * secs[d] / shots
                print(f"RESULT p={p} {d:6s} LER/shot={ler:.3e} "
                      f"LER/round={ler_round:.3e} ({errs[d]}/{shots}) {ms:.1f} ms/shot")
                w.writerow([a.code, a.rounds, a.basis, p, d,
                            a.window if d == "window" else "",
                            a.commit if d == "window" else "",
                            a.osd_order, shots, errs[d], ler, ler_round, ms])
                f.flush()


if __name__ == "__main__":
    main()
