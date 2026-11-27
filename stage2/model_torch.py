"""
Recurrent transformer decoder (PyTorch)

Per round t (one "video frame"):
    x_t  = det_emb[token] + check_emb[check] + stage_emb[is final readout]
    S    = (S + x_t) / sqrt(2)                    # fold the new syndrome into the state
    S    = TransformerLayers(S, bias = edge_bias[check graph])
After the last round: logits = MLP(mean over checks of LayerNorm(S)) -> k logical flips.

The state S (one d-vector per check) is what Stage 3 will cache and refresh.

B: number of shots in a batch (e.g. 512)

T: number of rounds (including the final readout: 7 for 6 rounds, 13 for 12)

C = 72: number of checks (36X + 36Y in BB72 each round; one token per check; one memory vector per check)

d = 128: size of each check's vector (d_model) [hyperparamter, bigger gives more room to remember complicated situations, but costs more compute and memory per round] i tried d=256 but it ran out of memory on my GPU, ofcourse there are workarounds to that

h = 4: number of attention heads; 
each head works on d/h = 32 numbers. so diff heads can pick up different patterns.

K = 12: number of logical qubits (one learned query per logical qubit, and 12 outputs)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ModelConfig


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, bias):                        # x (B, C, d), bias (h, C, C)
        B, C, d = x.shape
        q, k, v = self.qkv(x).reshape(B, C, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None].to(q.dtype))
        return self.out(o.transpose(1, 2).reshape(B, C, d))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.ff2 = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x, bias):
        x = x + self.attn(self.ln1(x), bias)
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))


class RecurrentDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model #(128 - how long each question is)
        # stores the "fired" vector
        self.det_emb = nn.Embedding(cfg.n_tokens, d)    # silent/fired/absent (x herald count): 3x128 and 9x128 with atom loss

        # check vector
        self.check_emb = nn.Embedding(cfg.n_checks, d) # one vector per check 72x128 

        # normal round vector (0-5: this round's ancilla answer XOR last round; final readout: 6 data bits read direcly, XORd and then XOR with the last ancilla's answer)
        self.stage_emb = nn.Embedding(2, d)             # syndrome round / final data readout (2x128)
        self.edge_bias = nn.Embedding(3, cfg.n_heads)   # self / share a qubit / don't (3 types x4 heads = 12 numbers in total)
        
        """
        one 128-number vector per check, 72 × 128, starting from a learned state0 : the network's memory; its size stays fixed however many rounds pass, which is what makes streaming possible.


        AlphaQubit keeps a per-stabilizer state and updates it each round. Its "Syndrome Transformer" updates the per-stabilizer decoder state representation by incorporating information from other stabilizers based upon their location. Our fold (S + x)/√2 is the same kind of state-plus-input update.
        """

        self.state0 = nn.Parameter(torch.zeros(cfg.n_checks, d)) # 72x128

        """
        augmented this architecture like alphaqubit with an attention bias and 2-dimensional convolutions. 
        differences: no 2D convolutions, since bb72's checks don't sit on a simple 2D patch like the surface code. Our bias encodes "do these two checks share a qubit" instead of distance on a grid. And we use a plain GELU MLP instead of their gated dense block.
        """

        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)]) # 6 blocks (3 in cache model)

        """
        inspired by VidLaDA's cache refresh (arXiv:2601.17868): cheap updates to a cached state, plus a deeper refresh every k rounds, with k chosen at inference time.
        """

        self.refine = nn.ModuleList([Block(cfg) for _ in range(cfg.n_refine)])
        self.ln_out = nn.LayerNorm(d)

        """
        standard transformer practice:
        LayerNorm → attention → add; LayerNorm → MLP (128 → 256 → 128, GELU) → add;
        it's the learned version of one BP iteration (checks exchanging messages)
        """

        self.readout_kind = cfg.readout
        self.head1 = nn.Linear(d, d) # standard transformer practice

        """
        The general idea is the learned-query readout from DETR and Perceiver. 
        The closest decoder version is alphaqubit's successor, which uses per-logical observable and cross-attention between the logical observable representations and the final per-stabilizer representation (arXiv:2512.07737). 
        In our project it came from v1's (earlier) diagnosis that averaging loses which checks matter.
        """

        if cfg.readout == "query":
            self.queries = nn.Parameter(torch.randn(cfg.n_logicals, d) * d ** -0.5)
            self.ro_kv = nn.Linear(d, 2 * d)
            self.head2 = nn.Linear(d, 1)                # shared across logicals
        else:
            self.head2 = nn.Linear(d, cfg.n_logicals)

    # --- streaming API (Stage 3 builds on these) ---
    def attn_bias(self, adj):                          # adj (C, C) long -> (h, C, C)
        return self.edge_bias(adj).permute(2, 0, 1)

    def init_state(self, batch):
        return self.state0.expand(batch, -1, -1)

    def step(self, state, tokens_t, final, bias):      # tokens_t (B, C) long
        x = self.det_emb(tokens_t) + self.check_emb.weight + self.stage_emb.weight[int(final)]
        # add the new round, the √2 keeps the numbers from growing round after round
        # if both parts have spread about 1, then their sum has a spread of √2 
        s = (state + x) * (1 / math.sqrt(2))
        for layer in self.layers:
            s = layer(s, bias)
        return s

    def refresh(self, state, bias):

        """
        Stage 3: deeper pass over the cached state (the 'cache refresh').
        so that the model spends more thinking on the memory occasionally, instead of every round.
        its like re-reading your notes and tidying them every few rounds, instead of studyingf hard after every round
        """

        for layer in self.refine:
            state = layer(state, bias)
        return state

    def readout(self, state):

        """
        12 learned "questions", one per logical qubit. each attends over the 72 check states and picks out the ones it needs.

        question j means "did logical qubit j get flipped?" To answer it, it looks over all 72 checks.

        each logical qubit depends on different checks.
        """

        z = self.ln_out(state)  # (B, C, d) i.e (B,72,128)
        if self.readout_kind == "query":
            k, v = self.ro_kv(z).chunk(2, dim=-1)   # (B,12,128) each

            att = torch.softmax(self.queries @ k.transpose(1, 2) / math.sqrt(z.shape[-1]), -1) # (B,12,72) standard attn formula
            
            r = att @ v  # (B, n_logicals, d) i.e (B,12,128)
            return self.head2(F.gelu(self.head1(r))).squeeze(-1) # (B,12)
        return self.head2(F.gelu(self.head1(z.mean(dim=1))))

    def forward(self, tokens, adj, refresh_every=None):  # tokens (B, T, C) long
        
        """
        refresh_every = k: refresh the cache after rounds k, 2k, ... and always after the
        last round. None: only the final refresh. (Ignored if n_refine = 0.)
        """

        bias = self.attn_bias(adj) # adj is the 72x72 table built in data.py from the check matrices: 0 = same check, 1 = share a data qbit, 2 = dont
        s = self.init_state(tokens.shape[0])
        T = tokens.shape[1]
        for t in range(T):
            s = self.step(s, tokens[:, t], t == T - 1, bias)
            if len(self.refine) and (t == T - 1 or (refresh_every and (t + 1) % refresh_every == 0)):
                s = self.refresh(s, bias)
        return self.readout(s)
