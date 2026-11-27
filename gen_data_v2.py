"""Stim samples for the neural decoder, for any code and noise setting (v2 of gen_data.py).

What's new vs gen_data.py (kept unchanged for the record):
  * any code from codes.get_any_code (BB codes and the Stage 5 lifted-product code lp200)
  * Stage 4 erasure mode: --pauli-p fixes the Pauli strength and --ps are erasure rates pe;
    herald detectors are included (coordinate type 2) and file names carry both: p<p0>_e<pe>
Seeds: same split offsets as gen_data.py, plus a code-dependent offset, so no overlap with
training streams (seeds >= 40,000,000) or run_stage1.py / bposd_eval.py.

    python gen_data_v2.py --code bb72 --rounds 6 --pauli-p 0.001 --ps 0.005 0.01 0.02 0.03 --val 20000 --test 20000
    python gen_data_v2.py --code lp200 --rounds 6 --ps 0.001 0.0015 0.002 --val 20000 --test 20000
"""
import argparse
import os
import time
import zlib

import numpy as np

from codes import get_any_code
from noise import make_circuit
from stage2.data import data_path

SPLIT_SEED = {"train": 10_000_000, "val": 20_000_000, "test": 30_000_000}


def generate(code_name, rounds, basis, p, split, n, pauli_p=None, chunk=100_000):
    code = get_any_code(code_name)
    circ = make_circuit(code_name, rounds, basis, p, pauli_p)
    seed = (SPLIT_SEED[split] + int(round(p * 1e6)) * 100 + rounds
            + (zlib.crc32(code_name.encode()) % 997) * 10_000
            + (0 if pauli_p is None else 5_000_000))
    sampler = circ.compile_detector_sampler(seed=seed)
    dets, obs = [], []
    for start in range(0, n, chunk):
        d, o = sampler.sample(min(chunk, n - start), separate_observables=True)
        dets.append(np.packbits(d, axis=1))
        obs.append(o)
    dets, obs = np.concatenate(dets), np.concatenate(obs)
    co = circ.get_detector_coordinates()
    coords = np.array([co[i] for i in range(circ.num_detectors)], dtype=np.int32)
    path = data_path(code_name, rounds, basis, p, split, pauli_p=pauli_p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, dets=dets, obs=obs, num_detectors=circ.num_detectors,
                        det_coords=coords, hx=code.hx, hz=code.hz, p=p, rounds=rounds,
                        seed=seed, pauli_p=-1 if pauli_p is None else pauli_p)
    return path, np.unpackbits(dets, axis=1)[:, :circ.num_detectors].mean(), obs.any(1).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="bb72")
    ap.add_argument("--rounds", type=int, nargs="+", default=[6])
    ap.add_argument("--basis", default="Z")
    ap.add_argument("--ps", type=float, nargs="+", required=True)
    ap.add_argument("--pauli-p", type=float, default=None)
    ap.add_argument("--train", type=int, default=0)
    ap.add_argument("--val", type=int, default=20000)
    ap.add_argument("--test", type=int, default=20000)
    a = ap.parse_args()
    for r in a.rounds:
        for p in a.ps:
            for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
                if n > 0:
                    t = time.time()
                    path, ff, fo = generate(a.code, r, a.basis, p, split, n, a.pauli_p)
                    print(f"{path}: {n} shots | detector firing {ff:.4f} | raw obs flipped {fo:.3f}"
                          f" | {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
