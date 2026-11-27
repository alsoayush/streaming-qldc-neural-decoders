"""Re-score a checkpoint on the test split in fp32 and in bf16 autocast, as train.py's TEST lines do.

    CUDA_VISIBLE_DEVICES=0 python -m stage2.rescore_precision --ckpt checkpoints/s4_aware.npz \
        --out results/repro/rescore_precision.csv

Why: train.py scores its final TEST lines with the training backend, i.e. with bf16 autocast when
trained with --amp (and with --compile blocks), while infer.py / stage3_eval score in fp32. This runs
both on the same shots with common.evaluate (the function train.py uses), so any difference in the
failure counts is the precision alone. Modes: fp32 (as infer.py), bf16 (autocast, eager) and
bf16_blocks (autocast + compiled blocks, exactly the train.py TEST setup).
"""
import argparse

from .backends import make_backend
from .common import append_csv, evaluate, load_ckpt
from .data import ShotSet

MODES = {"fp32": dict(amp=False, compile=False),
         "bf16": dict(amp=True, compile=False),
         "bf16_blocks": dict(amp=True, compile="blocks")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ps", type=float, nargs="+", default=None, help="default: the run's val ps")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--out", default="results/repro/rescore_precision.csv")
    a = ap.parse_args()

    mc, params, meta = load_ckpt(a.ckpt)
    t = meta.get("args", {})
    ps = a.ps or t.get("val_ps", [0.002])
    shots = ShotSet(t.get("code", "bb72"), t.get("rounds", 6), t.get("basis", "Z"), ps, a.split,
                    pauli_p=t.get("pauli_p"), heralds=t.get("heralds", "none"))
    for mode in a.modes:
        b = make_backend("torch", mc, shots.layout.adj, device="cuda", **MODES[mode])
        b.load_params(params)
        for p, (f, n) in evaluate(b, shots, ps).items():
            print(f"RESULT {a.ckpt} step {meta.get('step')} {mode:<11s} p={p} "
                  f"LER/shot {f / n:.4f} ({f}/{n})", flush=True)
            append_csv(a.out, dict(ckpt=a.ckpt, step=meta.get("step"), split=a.split, mode=mode,
                                   p=p, shots=n, errors=f, ler_shot=f / n))


if __name__ == "__main__":
    main()
