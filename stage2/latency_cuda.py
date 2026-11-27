"""True streaming latency of the Stage 3 cache model on CUDA, at batch size 1.

    CUDA_VISIBLE_DEVICES=0 python -m stage2.latency_cuda --ckpt checkpoints/s3_cache.npz \
        --variants eager_fp32 eager_bf16 --out results/repro/latency_cuda_gpu0.csv

What is timed: one shot at a time, one syndrome round at a time, as a real-time decoder would
see it. The state S stays on the GPU between rounds. Each round:
    copy that round's 72 tokens host -> GPU (pinned memory; --no-h2d to skip)
    S = step(S, tokens)              every round
    S = refresh(S)                   after rounds k, 2k, ... and after the last round
    probs = readout(S)               last round only (the decision), copied back to the host
and the wall time from "round's syndrome available" to "GPU done" is one sample
(torch.cuda.synchronize() before and after). Median and p99 are over all rounds of all shots,
after warm-up shots that are not timed.

Variants:
    eager_fp32        plain PyTorch, fp32 weights (TF32 matmuls on, as in TorchBackend / the evals)
    eager_bf16        the same under bf16 autocast
    compile_ro        torch.compile(mode="reduce-overhead"): CUDA graphs via the compiler
    compile_ro_bf16   the same under bf16 autocast
    cudagraph         hand-captured torch.cuda.CUDAGraph per round type (static buffers); a
                      cross-check on compile_ro and the lowest-overhead version

Accuracy check: the same shots are decoded once in a batch with the model's forward()
(fp32, as in stage3_eval); each variant reports its failures and the fraction of shots whose
12 predicted logical flips agree exactly with that reference.
"""
import argparse
import functools
import math
import time

import numpy as np
import torch

from .common import append_csv, layers_per_round, load_ckpt, logical_failures, n_refreshes
from .data import ShotSet
from .model_torch import RecurrentDecoder


def schedule(T, k):
    """Rounds after which the cache is refreshed (k = 0: final only), as in forward()."""
    return [t == T - 1 or (bool(k) and (t + 1) % k == 0) for t in range(T)]


class Runner:
    """Per-round callables for one variant. run_shot(tok_host) -> (probs, per-round seconds)."""

    def __init__(self, model, bias, T, k, variant, dev, h2d=True):
        self.model, self.bias, self.T, self.dev, self.h2d = model, bias, T, dev, h2d
        self.ref = schedule(T, k)
        self.amp = variant.endswith("bf16")
        self.variant = variant
        self.tok_dev = torch.zeros(T, model.check_emb.num_embeddings, dtype=torch.long, device=dev)
        if variant.startswith("compile_ro"):
            self.fns = {(f, r): torch.compile(functools.partial(self._round, final=f, do_refresh=r),
                                              mode="reduce-overhead", fullgraph=True)
                        for f in (False, True) for r in (False, True)}
            self.ro = torch.compile(self._readout, mode="reduce-overhead", fullgraph=True)
        elif variant == "cudagraph":
            self._capture()

    # --- the model maths, shared by all variants
    def _round(self, s, tok, final, do_refresh):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            s = self.model.step(s, tok[None], final, self.bias)
            if do_refresh:
                s = self.model.refresh(s, self.bias)
        return s.float()

    def _readout(self, s):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return torch.sigmoid(self.model.readout(s).float())

    # --- hand-captured CUDA graphs: one per (final, refresh) round type, plus the readout
    def _capture(self):
        m, d = self.model, self.model.state0.shape[1]
        self.s_buf = torch.zeros(1, m.state0.shape[0], d, device=self.dev)
        self.t_buf = torch.zeros(m.check_emb.num_embeddings, dtype=torch.long, device=self.dev)
        self.p_buf = None
        self.graphs = {}
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):                                   # warm-up before capture
                for f in (False, True):
                    for r in (False, True):
                        self._round(self.s_buf, self.t_buf, f, r)
                self._readout(self.s_buf)
        torch.cuda.current_stream().wait_stream(side)
        for f in (False, True):
            for r in (False, True):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.s_buf.copy_(self._round(self.s_buf, self.t_buf, f, r))
                self.graphs[(f, r)] = g
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.p_buf = self._readout(self.s_buf)
        self.g_ro = g

    def run_shot(self, tok_host):
        """tok_host: (T, C) int64 pinned CPU tensor. Returns probs (k,) and (T,) seconds."""
        T, dt = self.T, np.empty(self.T)
        sync = torch.cuda.synchronize
        if self.variant == "cudagraph":
            self.s_buf.copy_(self.model.state0[None])
        else:
            s = self.model.state0[None].float()
        if not self.h2d:
            self.tok_dev.copy_(tok_host)
        sync()
        for t in range(T):
            final, do_r = t == T - 1, self.ref[t]
            t0 = time.perf_counter()
            if self.variant == "cudagraph":
                self.t_buf.copy_(tok_host[t] if self.h2d else self.tok_dev[t], non_blocking=True)
                self.graphs[(final, do_r)].replay()
                if final:
                    self.g_ro.replay()
                    probs = self.p_buf.cpu()
            else:
                tok = (tok_host[t].to(self.dev, non_blocking=True) if self.h2d else self.tok_dev[t])
                if self.variant.startswith("compile_ro"):
                    torch.compiler.cudagraph_mark_step_begin()
                    s = self.fns[(final, do_r)](s, tok).clone()     # clone: graph outputs are reused
                    if final:
                        torch.compiler.cudagraph_mark_step_begin()
                        probs = self.ro(s).cpu()
                else:
                    s = self._round(s, tok, final, do_r)
                    if final:
                        probs = self._readout(s).cpu()
            sync()
            dt[t] = time.perf_counter() - t0
        return probs.numpy().reshape(-1), dt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/s3_cache.npz")
    ap.add_argument("--p", type=float, default=0.002)
    ap.add_argument("--split", default="test")
    ap.add_argument("--shots", type=int, default=2000, help="timed shots per (variant, k)")
    ap.add_argument("--warmup", type=int, default=100, help="untimed shots first")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 0], help="0 = final refresh only")
    ap.add_argument("--variants", nargs="+",
                    default=["eager_fp32", "eager_bf16", "compile_ro", "cudagraph"])
    ap.add_argument("--no-h2d", action="store_true", help="tokens pre-staged on the GPU")
    ap.add_argument("--out", default="results/repro/latency_cuda.csv")
    a = ap.parse_args()

    assert torch.cuda.is_available(), "needs CUDA"
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True          # as TorchBackend does on CUDA
    torch.backends.cudnn.allow_tf32 = True
    gpu = torch.cuda.get_device_name(dev)

    mc, params, meta = load_ckpt(a.ckpt)
    t = meta["args"]
    shots = ShotSet(t["code"], t["rounds"], t["basis"], [a.p], a.split, max_per_p=a.shots + a.warmup,
                    pauli_p=t.get("pauli_p"), heralds=t.get("heralds", "none"))
    assert len(shots) >= a.shots + a.warmup, f"only {len(shots)} shots in the {a.split} set"
    model = RecurrentDecoder(mc).to(dev).eval()
    model.load_state_dict({k: torch.as_tensor(v) for k, v in params.items()})
    for prm in model.parameters():
        prm.requires_grad_(False)
    adj = torch.as_tensor(shots.layout.adj, dtype=torch.long, device=dev)
    bias = model.attn_bias(adj).contiguous()
    T = shots.layout.n_rounds
    x, y = shots.batch(np.arange(a.shots + a.warmup))
    xw, x, y = x[:a.warmup], x[a.warmup:], y[a.warmup:]
    print(f"{a.ckpt} | {gpu} | torch {torch.__version__} | {t['code']} r{t['rounds']} ({T} detector "
          f"rounds) | p={a.p} {a.split} | {a.shots} timed shots + {a.warmup} warm-up | "
          f"h2d={'off' if a.no_h2d else 'on'}", flush=True)

    with torch.no_grad():
        for k in a.ks:
            kk = k or None
            ref_p = []                                      # batched fp32 reference, as stage3_eval
            for s in range(0, len(x), 500):
                xb = torch.as_tensor(x[s:s + 500], dtype=torch.long, device=dev)
                ref_p.append(torch.sigmoid(model(xb, adj, kk).float()).cpu().numpy())
            ref_p = np.concatenate(ref_p)
            ref_fail = int(logical_failures(ref_p, y).sum())
            for v in a.variants:
                r = Runner(model, bias, T, k, v, dev, h2d=not a.no_h2d)
                for i in range(a.warmup):
                    r.run_shot(torch.as_tensor(xw[i], dtype=torch.long).pin_memory())
                host = [torch.as_tensor(xi, dtype=torch.long).pin_memory() for xi in x]
                probs, dts = np.empty_like(ref_p), np.empty((len(x), T))
                for i, h in enumerate(host):
                    probs[i], dts[i] = r.run_shot(h)
                us = 1e6 * dts
                refr = np.array(schedule(T, k))
                fails = int(logical_failures(probs, y).sum())
                agree = float(((probs > 0.5) == (ref_p > 0.5)).all(axis=1).mean())
                row = dict(ckpt=a.ckpt, gpu=gpu, torch=torch.__version__, variant=v, k=k or "final",
                           rounds=t["rounds"], detector_rounds=T, p=a.p, shots=len(x),
                           h2d=not a.no_h2d, layers_per_round=layers_per_round(mc, T, kk),
                           refreshes=n_refreshes(T, kk),
                           median_us=float(np.median(us)), p99_us=float(np.percentile(us, 99)),
                           mean_us=float(us.mean()),
                           median_plain_round_us=float(np.median(us[:, ~refr])) if (~refr).any() else "",
                           median_refresh_round_us=float(np.median(us[:, refr[:-1].nonzero()[0]]))
                           if refr[:-1].any() else "",
                           median_final_round_us=float(np.median(us[:, -1])),
                           median_shot_us=float(np.median(us.sum(1))),
                           errors=fails, ler_shot=fails / len(x), ref_errors=ref_fail,
                           agree_with_ref=agree)
                append_csv(a.out, row)
                print(f"k={str(k or 'final'):>5s} {v:<15s} median {row['median_us']:8.1f} us/round | "
                      f"p99 {row['p99_us']:8.1f} | shot {row['median_shot_us'] / 1e3:6.2f} ms | "
                      f"fails {fails}/{len(x)} (ref {ref_fail}) | agree {agree:.4f}", flush=True)
                del r
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
