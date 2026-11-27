"""Stage 2 data: raw Stim samples for training a neural decoder (no decoding here).

Each file holds one (code, rounds, basis, p, split) and contains:
  dets        packed detector bits, shape (n, ceil(D/8)) uint8   -> np.unpackbits(..., axis=1)[:, :D]
  obs         logical observable flips, shape (n, k) bool        -> the training labels
  det_coords  (D, 3): [check index, round, type]  type 0 = Z check, 1 = X check
  hx, hz      parity-check matrices (to wire tokens to the code's checks)

Splits use disjoint seed ranges, and none overlap the seeds used by run_stage1.py,
so the BP+OSD numbers in results/ come from samples the network never saw.

Example:
    python gen_data.py --code bb72 --rounds 6 --ps 0.001 0.0015 0.002 0.003 --train 1000000 --val 20000
"""
import argparse
import os
import time

import numpy as np

from bb_code import get_code
from circuit import build_memory_circuit

SPLIT_SEED = {"train": 10_000_000, "val": 20_000_000, "test": 30_000_000}


def generate(code_name, rounds, basis, p, split, n, chunk=100_000):
    code = get_code(code_name)
    circ = build_memory_circuit(code, rounds, p, basis)
    seed = SPLIT_SEED[split] + int(round(p * 1e6)) * 100 + rounds
    sampler = circ.compile_detector_sampler(seed=seed)
    dets, obs = [], []
    for start in range(0, n, chunk):
        d, o = sampler.sample(min(chunk, n - start), separate_observables=True)
        dets.append(np.packbits(d, axis=1))
        obs.append(o)
    dets, obs = np.concatenate(dets), np.concatenate(obs)
    coords = circ.get_detector_coordinates()
    coords = np.array([coords[i] for i in range(circ.num_detectors)], dtype=np.int32)
    os.makedirs("data", exist_ok=True)
    path = f"data/{code_name}_r{rounds}_{basis}_p{p}_{split}.npz"
    np.savez_compressed(path, dets=dets, obs=obs, num_detectors=circ.num_detectors,
                        det_coords=coords, hx=code.hx, hz=code.hz, p=p, rounds=rounds,
                        seed=seed)
    frac_fire = np.unpackbits(dets, axis=1)[:, :circ.num_detectors].mean()
    frac_obs = obs.any(axis=1).mean()
    return path, frac_fire, frac_obs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb72", choices=["bb72", "bb90", "gross"])
    ap.add_argument("--rounds", type=int, nargs="+", default=[6])
    ap.add_argument("--basis", default="Z", choices=["Z", "X"])
    ap.add_argument("--ps", type=float, nargs="+", default=[0.001, 0.0015, 0.002, 0.003])
    ap.add_argument("--train", type=int, default=1_000_000)
    ap.add_argument("--val", type=int, default=20_000)
    ap.add_argument("--test", type=int, default=0)
    a = ap.parse_args()

    for r in a.rounds:
        for p in a.ps:
            for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
                if n <= 0:
                    continue
                t = time.time()
                path, ff, fo = generate(a.code, r, a.basis, p, split, n)
                print(f"{path}: {n} shots | detector firing rate {ff:.4f} | "
                      f"raw obs flipped {fo:.3f} | {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
