"""One interface, two frameworks.

    b = make_backend("torch" | "mlx", model_cfg, adj, device="auto")
    b.setup_training(train_cfg)        # optional; inference doesn't need it
    loss = b.train_step(x, y)          # numpy in, float out
    probs = b.predict(x)               # numpy in, numpy out (sigmoid of logits)
    b.params() / b.load_params(dict)   # numpy dicts with shared names -> common.save_ckpt
    b.sync()                           # wait for the device (for honest timing)

Imports of torch / mlx happen lazily, so either framework can be missing.
"""
import numpy as np

from .common import ModelConfig, TrainConfig, lr_factor


def make_backend(name, model_cfg: ModelConfig, adj, device="auto", **kw):
    if name == "torch":
        return TorchBackend(model_cfg, adj, device, **kw)
    if name == "mlx":
        return MLXBackend(model_cfg, adj, **kw)
    raise ValueError(f"unknown backend {name!r}")


class TorchBackend:
    def __init__(self, model_cfg, adj, device="auto", compile=False, amp=False, seed=0):
        import torch
        from .model_torch import RecurrentDecoder
        self.torch = torch
        torch.manual_seed(seed)
        if device == "auto":
            device = ("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        self.name = f"torch-{self.device.type}"
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True       # fast fp32 matmuls on Ampere+
            torch.backends.cudnn.allow_tf32 = True
        self.last_grad_norm = float("nan")
        self.model = RecurrentDecoder(model_cfg).to(self.device)
        self.adj = torch.as_tensor(adj, dtype=torch.long, device=self.device)
        if compile == "blocks":                     # compile each layer once, reuse it every
            for blk in list(self.model.layers) + list(self.model.refine):   # round (fast compile)
                blk.compile()
            self.fwd = self.model
        else:
            self.fwd = torch.compile(self.model) if compile else self.model
        self.amp = amp and self.device.type == "cuda"     # bf16 autocast on CUDA only
        self.opt = None

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def _autocast(self):
        return self.torch.autocast("cuda", dtype=self.torch.bfloat16, enabled=self.amp)

    def setup_training(self, tc: TrainConfig):
        torch = self.torch
        self.tc = tc
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=tc.lr,
                                     weight_decay=tc.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: lr_factor(s, tc))

    def train_step(self, x, y, refresh_every=None):
        torch = self.torch
        self.model.train()
        x = torch.as_tensor(x, dtype=torch.long, device=self.device)
        y = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        with self._autocast():
            logits = self.fwd(x, self.adj, refresh_every)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc.clip)
        self.opt.step()
        self.sched.step()
        self.last_grad_norm = gn.item()
        return loss.item()

    def lr(self):
        return self.opt.param_groups[0]["lr"]

    # --- full training state, for resuming (torch only) ---
    def save_full(self, path, extra: dict):
        import os
        torch = self.torch
        tmp = path + ".tmp"
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "sched": self.sched.state_dict(), "extra": extra,
                    "torch_rng": torch.get_rng_state()}, tmp)
        os.replace(tmp, path)                         # atomic: never a half-written file

    def load_full(self, path):
        torch = self.torch
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"])
        return ck["extra"]

    def predict(self, x, refresh_every=None):
        torch = self.torch
        self.model.eval()
        with torch.no_grad(), self._autocast():
            x = torch.as_tensor(x, dtype=torch.long, device=self.device)
            return torch.sigmoid(self.fwd(x, self.adj, refresh_every).float()).cpu().numpy()

    def params(self):
        return {k: v.detach().float().cpu().numpy() for k, v in self.model.state_dict().items()}

    def load_params(self, params):
        torch = self.torch
        self.model.load_state_dict({k: torch.as_tensor(v) for k, v in params.items()})

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        elif self.device.type == "mps":
            self.torch.mps.synchronize()


class MLXBackend:
    def __init__(self, model_cfg, adj, compile=True, seed=0, **_):
        import mlx.core as mx
        from .model_mlx import RecurrentDecoder
        self.mx = mx
        mx.random.seed(seed)
        self.name = "mlx"
        self.model = RecurrentDecoder(model_cfg)
        mx.eval(self.model.parameters())
        self.adj = mx.array(adj, dtype=mx.int32)
        self.compile = compile
        self._predict = mx.compile(self._logits) if compile else self._logits
        self.opt = None
        self.last_grad_norm = float("nan")

    def _logits(self, x):
        return self.model(x, self.adj)

    def n_params(self):
        from mlx.utils import tree_flatten
        return sum(v.size for _, v in tree_flatten(self.model.parameters()))

    def setup_training(self, tc: TrainConfig):
        import mlx.nn as nn
        import mlx.optimizers as optim
        mx = self.mx
        self.tc = tc
        self.opt = optim.AdamW(learning_rate=lambda s: tc.lr * self._lr_factor(s),
                               weight_decay=tc.weight_decay)

        def loss_fn(model, x, y):
            return nn.losses.binary_cross_entropy(model(x, self.adj), y,
                                                  with_logits=True, reduction="mean")

        loss_and_grad = nn.value_and_grad(self.model, loss_fn)

        def step(x, y):
            loss, grads = loss_and_grad(self.model, x, y)
            grads, _ = optim.clip_grad_norm(grads, tc.clip)
            self.opt.update(self.model, grads)
            return loss

        self._state = [self.model.state, self.opt.state]
        self._step = (mx.compile(step, inputs=self._state, outputs=self._state)
                      if self.compile else step)

    def _lr_factor(self, s):
        """lr_factor on an mx step counter (traceable, no Python branching on arrays)."""
        mx, tc = self.mx, self.tc
        s = s.astype(mx.float32)
        warm = (s + 1) / tc.warmup
        t = mx.clip((s - tc.warmup) / max(1, tc.steps - tc.warmup), 0.0, 1.0)
        cos = tc.final_lr_frac + (1 - tc.final_lr_frac) * 0.5 * (1 + mx.cos(mx.pi * t))
        return mx.where(s < tc.warmup, warm, cos)

    def train_step(self, x, y, refresh_every=None):
        mx = self.mx
        loss = self._step(mx.array(x, dtype=mx.int32), mx.array(y, dtype=mx.float32))
        mx.eval(loss, self._state)
        return loss.item()

    def lr(self):
        return float(self.opt.learning_rate)

    def save_full(self, path, extra):
        raise NotImplementedError("resumable checkpoints are torch-only; use --backend torch")

    def load_full(self, path):
        raise NotImplementedError("resumable checkpoints are torch-only; use --backend torch")

    def predict(self, x, refresh_every=None):
        mx = self.mx
        p = mx.sigmoid(self._predict(mx.array(x, dtype=mx.int32)))
        return np.array(p)

    def params(self):
        from mlx.utils import tree_flatten
        return {k: np.array(v) for k, v in tree_flatten(self.model.parameters())}

    def load_params(self, params):
        mx = self.mx
        self.model.load_weights([(k, mx.array(v)) for k, v in params.items()], strict=True)
        mx.eval(self.model.parameters())

    def sync(self):
        self.mx.synchronize() if hasattr(self.mx, "synchronize") else None
