"""Recurrent transformer decoder (MLX). Mirror of model_torch.py: keep names in sync."""
import math

import mlx.core as mx
import mlx.nn as nn

from .common import ModelConfig


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def __call__(self, x, bias):                       # x (B, C, d), bias (h, C, C)
        B, C, d = x.shape
        dh = d // self.h
        qkv = self.qkv(x).reshape(B, C, 3, self.h, dh).transpose(2, 0, 3, 1, 4)
        o = mx.fast.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=dh ** -0.5,
                                                 mask=bias[None].astype(x.dtype))
        return self.out(o.transpose(0, 2, 1, 3).reshape(B, C, d))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.ff2 = nn.Linear(cfg.d_ff, cfg.d_model)

    def __call__(self, x, bias):
        x = x + self.attn(self.ln1(x), bias)
        return x + self.ff2(nn.gelu(self.ff1(self.ln2(x))))


class RecurrentDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.n_refine:
            raise NotImplementedError("Stage 3 refresh layers are torch-only")
        d = cfg.d_model
        self.det_emb = nn.Embedding(cfg.n_tokens, d)
        self.check_emb = nn.Embedding(cfg.n_checks, d)
        self.stage_emb = nn.Embedding(2, d)
        self.edge_bias = nn.Embedding(3, cfg.n_heads)
        self.state0 = mx.zeros((cfg.n_checks, d))
        self.layers = [Block(cfg) for _ in range(cfg.n_layers)]
        self.ln_out = nn.LayerNorm(d)
        self.readout_kind = cfg.readout
        self.head1 = nn.Linear(d, d)
        if cfg.readout == "query":
            self.queries = mx.random.normal((cfg.n_logicals, d)) * d ** -0.5
            self.ro_kv = nn.Linear(d, 2 * d)
            self.head2 = nn.Linear(d, 1)
        else:
            self.head2 = nn.Linear(d, cfg.n_logicals)

    def attn_bias(self, adj):                          # adj (C, C) int -> (h, C, C)
        return self.edge_bias(adj).transpose(2, 0, 1)

    def init_state(self, batch):
        return mx.broadcast_to(self.state0, (batch,) + self.state0.shape)

    def step(self, state, tokens_t, final, bias):
        x = self.det_emb(tokens_t) + self.check_emb.weight + self.stage_emb.weight[int(final)]
        s = (state + x) * (1 / math.sqrt(2))
        for layer in self.layers:
            s = layer(s, bias)
        return s

    def readout(self, state):
        z = self.ln_out(state)
        if self.readout_kind == "query":
            k, v = mx.split(self.ro_kv(z), 2, axis=-1)
            att = mx.softmax(self.queries @ k.transpose(0, 2, 1) / math.sqrt(z.shape[-1]), axis=-1)
            r = att @ v
            return self.head2(nn.gelu(self.head1(r))).squeeze(-1)
        return self.head2(nn.gelu(self.head1(z.mean(axis=1))))

    def __call__(self, tokens, adj):
        bias = self.attn_bias(adj)
        s = self.init_state(tokens.shape[0])
        T = tokens.shape[1]
        for t in range(T):
            s = self.step(s, tokens[:, t], t == T - 1, bias)
        return self.readout(s)
