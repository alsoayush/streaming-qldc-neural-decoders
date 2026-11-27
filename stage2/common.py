"""Backend-independent pieces: configs, LR schedule, checkpoints, metrics."""
import csv
import json
import math
import os
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ModelConfig:
    n_checks: int            # tokens per round (Z checks + X checks)
    n_logicals: int          # outputs (k)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3        # transformer layers applied after every round (shared weights)
    d_ff: int = 256
    readout: str = "mean"    # "mean": pool all checks -> MLP -> k;  "query": one learned
                             # attention query per logical picks its own checks
    n_tokens: int = 3        # token vocabulary: 3 (silent/fired/absent), 9 with herald counts (Stage 4)
    n_refine: int = 0        # Stage 3: extra "refresh" layers applied to the cached state every
                             # k rounds (and always before readout). 0 = plain recurrent model.


def layers_per_round(cfg: ModelConfig, n_rounds: int, refresh_every):
    """Average transformer-layer applications per round (the Stage 3 compute measure)."""
    return cfg.n_layers + cfg.n_refine * n_refreshes(n_rounds, refresh_every) / n_rounds


def n_refreshes(n_rounds, refresh_every):
    ts = {n_rounds - 1}
    if refresh_every:
        ts |= {t for t in range(n_rounds) if (t + 1) % refresh_every == 0}
    return len(ts)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup: int = 500
    steps: int = 20000
    clip: float = 1.0
    final_lr_frac: float = 0.05


def lr_factor(step, tc: TrainConfig):
    """Linear warmup, then cosine decay to final_lr_frac * lr."""
    if step < tc.warmup:
        return (step + 1) / tc.warmup
    t = min(1.0, (step - tc.warmup) / max(1, tc.steps - tc.warmup))
    return tc.final_lr_frac + (1 - tc.final_lr_frac) * 0.5 * (1 + math.cos(math.pi * t))


# ---------------------------------------------------------------- checkpoints
# One format for both backends: npz of {param name: array} + JSON config.
# Parameter names are identical in model_torch.py and model_mlx.py.

def save_ckpt(path, params: dict, model_cfg: ModelConfig, extra: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    meta = json.dumps({"model": asdict(model_cfg), **(extra or {})})
    np.savez(path, __meta__=np.array(meta), **params)


def load_ckpt(path):
    z = np.load(path)
    meta = json.loads(str(z["__meta__"]))
    params = {k: z[k] for k in z.files if k != "__meta__"}
    return ModelConfig(**meta["model"]), params, meta


# ---------------------------------------------------------------- metrics

def logical_failures(probs, obs):
    """A shot fails if any of the k predicted logical flips is wrong."""
    return ((probs > 0.5) != (obs > 0.5)).any(axis=1)


def evaluate(backend, shots, ps, max_shots=None, batch=4096, refresh_every=None):
    """LER/shot per p. Returns {p: (fails, n)}."""
    out = {}
    for p in ps:
        idx = shots.indices_for(p)
        if max_shots:
            idx = idx[:max_shots]
        fails = 0
        for s in range(0, len(idx), batch):
            x, y = shots.batch(idx[s:s + batch])
            fails += int(logical_failures(backend.predict(x, refresh_every), y).sum())
        out[p] = (fails, len(idx))
    return out


def bposd_reference(path="results/stage1_stim.csv", decoder="full", rounds=6, code="bb72"):
    """{p: LER/shot} of the BP+OSD baseline at this number of rounds, if the CSV exists."""
    ref = {}
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                if (r["decoder"] == decoder and int(r["rounds"]) == rounds
                        and r["code"] == code):
                    ref[float(r["p"])] = float(r["ler_shot"])
    return ref


def append_csv(path, row: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
