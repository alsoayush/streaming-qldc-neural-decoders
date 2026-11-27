"""Evaluate a checkpoint on any backend: LER/shot and ms/shot.

    python -m stage2.infer --ckpt checkpoints/bb72_r6_Z_mlx.npz --backend mlx --split val
    python -m stage2.infer --ckpt checkpoints/bb72_r6_Z_mlx.npz --backend torch --device mps

Checkpoints are backend-neutral, so a model trained with MLX can be run with torch and v.v.
"""
import argparse
import time

import numpy as np

from .backends import make_backend
from .common import append_csv, bposd_reference, load_ckpt, logical_failures
from .data import ShotSet


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backend", default="torch", choices=["torch", "mlx"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ps", type=float, nargs="+", default=None)
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--out", default="results/stage2_infer.csv")
    a = ap.parse_args()

    mc, params, meta = load_ckpt(a.ckpt)
    targs = meta.get("args", {})
    code, rounds, basis = targs.get("code", "bb72"), targs.get("rounds", 6), targs.get("basis", "Z")
    ps = a.ps or targs.get("val_ps", [0.002])
    shots = ShotSet(code, rounds, basis, ps, a.split, max_per_p=a.max_shots,
                    pauli_p=targs.get("pauli_p"), heralds=targs.get("heralds", "none"))
    b = make_backend(a.backend, mc, shots.layout.adj, device=a.device)
    b.load_params(params)
    ref = bposd_reference()

    b.predict(shots.batch(np.arange(min(a.batch, len(shots))))[0])     # warm-up / compile
    for p in ps:
        idx = shots.indices_for(p)
        fails, secs = 0, 0.0
        for s in range(0, len(idx), a.batch):
            x, y = shots.batch(idx[s:s + a.batch])
            b.sync()
            t = time.perf_counter()
            probs = b.predict(x)
            b.sync()
            secs += time.perf_counter() - t
            fails += int(logical_failures(probs, y).sum())
        n = len(idx)
        ms = 1e3 * secs / n
        r = f" | BP+OSD {ref[p]:.4f}" if p in ref else ""
        print(f"RESULT {b.name} p={p} LER/shot {fails / n:.4f} ({fails}/{n}) "
              f"{ms:.4f} ms/shot (batch {a.batch}){r}", flush=True)
        append_csv(a.out, dict(ckpt=a.ckpt, backend=b.name, split=a.split, code=code,
                               rounds=rounds, basis=basis, p=p, shots=n, errors=fails,
                               ler_shot=fails / n, ms_per_shot=ms, batch=a.batch))


if __name__ == "__main__":
    main()
