"""Train the recurrent transformer decoder.

    python -m stage2.train --backend torch --device mps --fresh --readout query --name bb72_r6_v2
    python -m stage2.train --device cuda --amp --compile --fresh --readout query --layers 8 --d-model 256 --batch 2048 --data-workers 8 --name gpu_v4

Outputs for run <name>:
  checkpoints/<name>.npz        best weights by mean val LER (backend-neutral; infer.py etc.)
  checkpoints/<name>_last.pt    full training state every --ckpt-every steps (torch only)
  results/runs/<name>.jsonl     one JSON per log/eval/test event (plot_runs.py reads these)
  stdout                        human-readable progress (redirect to results/<name>.log)

Resuming: rerunning the same command continues from <name>_last.pt (--resume auto). SIGTERM /
Ctrl-C save a checkpoint before exiting, so preempted cloud jobs lose at most a few seconds.
"""
import argparse
import json
import os
import signal
import time

import numpy as np

from .backends import make_backend
from .common import (ModelConfig, TrainConfig, append_csv, bposd_reference, evaluate,
                     load_ckpt, save_ckpt)
from .data import ShotSet, data_path


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("backend")
    g.add_argument("--backend", default="torch", choices=["torch", "mlx"])
    g.add_argument("--device", default="auto", help="torch only: auto|cuda|mps|cpu")
    g.add_argument("--compile", nargs="?", const="model", default=None, choices=["model", "blocks"],
                   help="torch.compile the whole model, or 'blocks' = each layer separately "
                        "(much faster to compile for long unrolled runs); mlx always compiles")
    g.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA only)")
    g = ap.add_argument_group("data")
    g.add_argument("--code", default="bb72")
    g.add_argument("--rounds", type=int, default=6)
    g.add_argument("--basis", default="Z")
    g.add_argument("--train-ps", type=float, nargs="+", default=[0.001, 0.0015, 0.002, 0.003])
    g.add_argument("--val-ps", type=float, nargs="+", default=[0.0015, 0.002, 0.003])
    g.add_argument("--pauli-p", type=float, default=None,
                   help="Stage 4 erasure mode: fixed Pauli strength; --train-ps/--val-ps are then "
                        "erasure rates pe")
    g.add_argument("--heralds", default="none",
                   help="none (loss-blind) | exact (loss-aware) | w<m> (loss known per m-round window)")
    g.add_argument("--fresh", action="store_true",
                   help="new Stim shots every batch instead of data/*_train.npz")
    g.add_argument("--train-rounds", type=int, nargs="+", default=None,
                   help="with --fresh: train on these numbers of rounds (one picked per batch); "
                        "short runs bootstrap learning for long ones. Default: --rounds")
    g.add_argument("--data-workers", type=int, default=0,
                   help="with --fresh: background processes generating batches (0 = inline)")
    g.add_argument("--p-weights", type=float, nargs="+", default=None,
                   help="with --fresh: fraction of each batch per train p")
    g.add_argument("--max-train-per-p", type=int, default=None)
    g.add_argument("--eval-shots", type=int, default=20000, help="val shots per p")
    g = ap.add_argument_group("model")
    g.add_argument("--d-model", type=int, default=128)
    g.add_argument("--heads", type=int, default=4)
    g.add_argument("--layers", type=int, default=3)
    g.add_argument("--d-ff", type=int, default=None, help="default 2 * d-model")
    g.add_argument("--readout", default="mean", choices=["mean", "query"])
    g.add_argument("--refine-layers", type=int, default=0,
                   help="Stage 3: refresh layers applied to the cached state every k rounds")
    g.add_argument("--refresh-choices", type=int, nargs="+", default=[1, 2, 4, 0],
                   help="Stage 3: k values sampled per batch in training and all evaluated "
                        "(0 = refresh only before the final readout)")
    g.add_argument("--bposd-csv", default="results/stage1_stim.csv")
    g = ap.add_argument_group("optimisation")
    g.add_argument("--batch", type=int, default=512)
    g.add_argument("--steps", type=int, default=20000, help="length of the LR schedule")
    g.add_argument("--stop-after", type=int, default=None,
                   help="stop at this step but keep the LR schedule of --steps")
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--warmup", type=int, default=500)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("logging / checkpoints")
    g.add_argument("--name", default=None)
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--eval-every", type=int, default=2000)
    g.add_argument("--ckpt-every", type=int, default=1000)
    g.add_argument("--resume", default="auto", choices=["auto", "never", "must"])
    g.add_argument("--no-test", action="store_true",
                   help="skip the final test-split evaluation of the best checkpoint")
    return ap.parse_args()


class Run:
    """Run bookkeeping: paths, JSONL metrics, stdout."""

    def __init__(self, name):
        self.name = name
        self.best_path = f"checkpoints/{name}.npz"
        self.last_path = f"checkpoints/{name}_last.pt"
        self.metrics_path = f"results/runs/{name}.jsonl"
        os.makedirs("checkpoints", exist_ok=True)
        os.makedirs("results/runs", exist_ok=True)

    def log(self, kind, **kw):
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps({"kind": kind, "time": time.time(), **kw}) + "\n")


def main():
    a = parse()
    d_ff = a.d_ff or 2 * a.d_model
    name = a.name or f"{a.code}_r{a.rounds}_{a.basis}_{a.backend}"
    run = Run(name)

    nkw = dict(pauli_p=a.pauli_p, heralds=a.heralds)
    val = ShotSet(a.code, a.rounds, a.basis, a.val_ps, "val", max_per_p=a.eval_shots, **nkw)
    lay = val.layout
    mc = ModelConfig(n_checks=lay.n_checks, n_logicals=val.n_logicals, d_model=a.d_model,
                     n_heads=a.heads, n_layers=a.layers, d_ff=d_ff, readout=a.readout,
                     n_refine=a.refine_layers, n_tokens=lay.n_tokens)
    tc = TrainConfig(lr=a.lr, weight_decay=a.weight_decay, warmup=a.warmup, steps=a.steps)
    b = make_backend(a.backend, mc, lay.adj, device=a.device, compile=a.compile, amp=a.amp,
                     seed=a.seed)
    b.setup_training(tc)

    # ------------------------------------------------------------ resume
    step, best, train_secs, shots_seen, n_resumes = 0, np.inf, 0.0, 0, 0
    if a.resume != "never" and os.path.exists(run.last_path):
        ex = b.load_full(run.last_path)
        if ex["model_cfg"] != vars(mc):
            raise SystemExit(f"{run.last_path} has a different model config:\n"
                             f"  saved {ex['model_cfg']}\n  now   {vars(mc)}\n"
                             f"use another --name or --resume never")
        step, best = ex["step"], ex["best"]
        train_secs, shots_seen, n_resumes = ex["train_secs"], ex["shots_seen"], ex["n_resumes"] + 1
        print(f"resumed from {run.last_path} at step {step} (resume #{n_resumes})", flush=True)
    elif a.resume == "must":
        raise SystemExit(f"--resume must, but {run.last_path} doesn't exist")

    def save_last():
        if a.backend != "torch":
            return
        b.save_full(run.last_path, dict(step=step, best=best, train_secs=train_secs,
                                        shots_seen=shots_seen, n_resumes=n_resumes,
                                        model_cfg=vars(mc), args=vars(a)))

    # ------------------------------------------------------------ data
    if a.fresh:
        from .prefetch import InlineStream, Prefetcher
        seed = a.seed * 10_000_000 + n_resumes * 100_000 + 1     # new shots after every resume
        tr = a.train_rounds or a.rounds
        src = (Prefetcher(a.data_workers, a.code, tr, a.basis, a.train_ps, a.batch,
                          seed, a.p_weights, nkw=nkw) if a.data_workers > 0 else
               InlineStream(a.code, tr, a.basis, a.train_ps, a.batch, seed, a.p_weights, nkw=nkw))
        next_batch = src.next
        desc = (f"fresh Stim samples, rounds {a.train_rounds or a.rounds} "
                f"({a.data_workers or 'inline'} workers)")
    else:
        train = ShotSet(a.code, a.rounds, a.basis, a.train_ps, "train",
                        max_per_p=a.max_train_per_p, **nkw)
        rng = np.random.default_rng(a.seed + 7919 * n_resumes)
        next_batch = lambda: train.batch(rng.integers(0, len(train), a.batch))
        src, desc = None, f"{len(train):,} stored shots"

    ref = bposd_reference(a.bposd_csv, rounds=a.rounds, code=a.code)
    ks = [k or None for k in a.refresh_choices] if a.refine_layers else [None]
    krng = np.random.default_rng(a.seed + 104729 * (n_resumes + 1))
    ktag = lambda k: "" if not a.refine_layers else f" k={k or 'final'}"
    print(f"run {name} | backend {b.name} | {b.n_params():,} params | {vars(mc)}", flush=True)
    print(f"train: {desc} at p={a.train_ps} | batch {a.batch} | steps {a.steps} | "
          f"val {len(val):,} shots", flush=True)
    if step == 0:
        run.log("start", args=vars(a), model_cfg=vars(mc), n_params=b.n_params(), backend=b.name)

    # ------------------------------------------------------------ graceful stop
    stop = {"flag": False}

    def on_signal(sig, _frame):
        print(f"signal {sig}: saving checkpoint and stopping after this step", flush=True)
        stop["flag"] = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    # ------------------------------------------------------------ train
    last = min(a.steps, a.stop_after or a.steps)
    losses, t_wait, t_mark, seen_mark = [], 0.0, time.time(), shots_seen
    res = None
    try:
        while step < last and not stop["flag"]:
            t0 = time.time()
            x, y = next_batch()
            t_wait += time.time() - t0
            loss = b.train_step(x, y, ks[krng.integers(len(ks))])
            step += 1
            shots_seen += len(y)
            losses.append(loss)
            if not np.isfinite(loss):
                save_last()
                raise SystemExit(f"non-finite loss at step {step}; checkpoint saved")

            if step % a.log_every == 0:
                now = time.time()
                dt = now - t_mark
                train_secs += dt
                rate = (shots_seen - seen_mark) / dt
                print(f"step {step} | loss {np.mean(losses):.4f} | lr {b.lr():.2e} | "
                      f"gnorm {b.last_grad_norm:.2f} | {rate:,.0f} shots/s | "
                      f"data wait {100 * t_wait / dt:.0f}% | {train_secs / 3600:.2f} h", flush=True)
                run.log("train", step=step, loss=float(np.mean(losses)), lr=b.lr(),
                        grad_norm=b.last_grad_norm, shots_per_s=rate,
                        data_wait=t_wait / dt, train_hours=train_secs / 3600,
                        shots_seen=shots_seen)
                losses, t_wait, t_mark, seen_mark = [], 0.0, now, shots_seen

            if step % a.eval_every == 0 or step == last:
                t0 = time.time()
                lers = []
                for k in ks:
                    res = evaluate(b, val, a.val_ps, refresh_every=k)
                    for p, (f, n) in res.items():
                        lers.append(f / n)
                        r = f" | BP+OSD {ref[p]:.4f}" if p in ref else ""
                        print(f"EVAL step {step} p={p}{ktag(k)} LER/shot {f / n:.4f} ({f}/{n}){r}",
                              flush=True)
                        run.log("eval", step=step, p=p, k=k, ler=f / n, fails=f, shots=n,
                                bposd=ref.get(p), train_hours=train_secs / 3600)
                if np.mean(lers) < best:
                    best = float(np.mean(lers))
                    save_ckpt(run.best_path, b.params(), mc,
                              {"step": step, "backend": b.name, "args": vars(a)})
                    print(f"  new best (mean val LER {best:.4f}) -> {run.best_path}", flush=True)
                t_mark += time.time() - t0                     # don't count eval as train time

            if step % a.ckpt_every == 0:
                save_last()
    finally:
        save_last()
        if src is not None:
            src.close()

    if stop["flag"]:
        print(f"stopped at step {step}; rerun the same command to resume", flush=True)
        return

    for p, (f, n) in (res or {}).items():
        append_csv("results/stage2.csv", dict(name=name, backend=b.name, code=a.code,
                                              rounds=a.rounds, basis=a.basis, p=p, steps=step,
                                              shots=n, errors=f, ler_shot=f / n,
                                              ref_bposd=ref.get(p, "")))

    # ------------------------------------------------------------ final test (best ckpt)
    if not a.no_test and all(os.path.exists(data_path(a.code, a.rounds, a.basis, p, "test",
                                                      pauli_p=a.pauli_p))
                             for p in a.val_ps):
        _, params, meta = load_ckpt(run.best_path)
        b.load_params(params)
        test = ShotSet(a.code, a.rounds, a.basis, a.val_ps, "test", **nkw)
        for k in ks:
            for p, (f, n) in evaluate(b, test, a.val_ps, refresh_every=k).items():
                r = f" | BP+OSD {ref[p]:.4f}" if p in ref else ""
                print(f"TEST best@step {meta['step']} p={p}{ktag(k)} LER/shot {f / n:.4f} "
                      f"({f}/{n}){r}", flush=True)
                run.log("test", step=meta["step"], p=p, k=k, ler=f / n, fails=f, shots=n,
                        bposd=ref.get(p))
    print("done", flush=True)


if __name__ == "__main__":
    main()
