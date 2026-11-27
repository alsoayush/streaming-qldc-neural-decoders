"""Turn Stim detector samples into model inputs (numpy only, shared by all backends).

A syndrome detector has coordinates (check index, round, type) with type 0 = Z check,
1 = X check (see circuit.py). We give every check one token slot, c = check + n_z_checks * type,
so each round is a "frame" of C = n_z + n_x tokens, and a shot is a (T, C) grid:

    value 0 = detector silent, 1 = detector fired, 2 = no detector here
    (e.g. X checks in round 0 of a Z memory, X checks in the final data readout)

Stage 4 adds herald detectors (type 2, coordinates (qubit, round, 2); see circuit_loss.py).
With heralds = "exact" or "w<m>", each token also carries how many of its check's qubits were
erased in that round (0, 1, 2+), as value = state + 3 * count  (9 token values instead of 3).
"w<m>" = delayed loss detection: a loss is only known to have happened somewhere in a window of
m rounds, so the count is OR-ed over the window. heralds = "none" ignores them (loss-blind).

The check graph says which checks share a data qubit; the model uses it as an
attention bias, so tokens are "wired to the code's checks".
"""
import os

import numpy as np

ABSENT = 2
HERALD = 2


class Layout:
    def __init__(self, det_coords, hx, hz, heralds="none"):
        co = np.asarray(det_coords).astype(np.int64)
        nz, nx = hz.shape[0], hx.shape[0]
        self.n_checks = nz + nx
        is_h = co[:, 2] == HERALD
        self.det_sel = np.nonzero(~is_h)[0]
        sd = co[~is_h]
        self.n_rounds = int(sd[:, 1].max()) + 1             # incl. final readout round
        self.t_idx = sd[:, 1]
        self.c_idx = sd[:, 0] + nz * sd[:, 2]
        H = np.vstack([hz, hx]).astype(np.int64)
        share = (H @ H.T) > 0
        adj = np.where(share, 1, 2)                          # 1 = share a qubit, 2 = don't
        np.fill_diagonal(adj, 0)                              # 0 = self
        self.adj = adj.astype(np.int32)
        # heralds
        self.h_sel = np.nonzero(is_h)[0]
        self.h_q, self.h_r = co[is_h, 0], co[is_h, 1]
        self.n_qubits = H.shape[1]
        self.HT = H.T.astype(np.float32)                     # (n, C)
        self.heralds = heralds
        self.window = 1 if heralds in ("none", "exact") else int(heralds[1:])
        self.n_tokens = 3 if heralds == "none" else 9

    def to_grid(self, bits):
        """bits (B, D) of 0/1  ->  tokens (B, T, C) int32."""
        bits = np.asarray(bits)
        g = np.full((bits.shape[0], self.n_rounds, self.n_checks), ABSENT, dtype=np.int32)
        g[:, self.t_idx, self.c_idx] = bits[:, self.det_sel]
        if self.n_tokens == 9 and len(self.h_sel):
            hb = np.zeros((bits.shape[0], self.n_rounds, self.n_qubits), dtype=np.float32)
            hb[:, self.h_r, self.h_q] = bits[:, self.h_sel]
            if self.window > 1:
                for w0 in range(0, self.n_rounds - 1, self.window):
                    sl = slice(w0, min(w0 + self.window, self.n_rounds - 1))
                    hb[:, sl] = hb[:, sl].max(axis=1, keepdims=True)
            cnt = np.minimum(hb @ self.HT, 2).astype(np.int32)   # erased qubits per check
            g += 3 * cnt
        return g


def data_path(code, rounds, basis, p, split, root="data", pauli_p=None):
    tag = f"p{p}" if pauli_p is None else f"p{pauli_p}_e{p}"
    return os.path.join(root, f"{code}_r{rounds}_{basis}_{tag}_{split}.npz")


class ShotSet:
    """All shots for one (code, rounds, basis, split), possibly at several noise points.

    `ps` are Pauli strengths p, or erasure rates pe if pauli_p is given (Stage 4).
    Detectors stay bit-packed in memory and are unpacked per batch.
    """

    def __init__(self, code, rounds, basis, ps, split, root="data", max_per_p=None,
                 pauli_p=None, heralds="none"):
        dets, obs, pvec = [], [], []
        self.layout = None
        for p in ps:
            z = np.load(data_path(code, rounds, basis, p, split, root, pauli_p))
            n = len(z["obs"]) if max_per_p is None else min(max_per_p, len(z["obs"]))
            dets.append(z["dets"][:n])
            obs.append(z["obs"][:n])
            pvec.append(np.full(n, p))
            if self.layout is None:
                self.layout = Layout(z["det_coords"], z["hx"], z["hz"], heralds)
                self.n_det = int(z["num_detectors"])
        self.dets = np.concatenate(dets)
        self.obs = np.concatenate(obs).astype(np.float32)
        self.p = np.concatenate(pvec)
        self.ps = list(ps)
        self.n_logicals = self.obs.shape[1]

    def __len__(self):
        return len(self.obs)

    def batch(self, idx):
        bits = np.unpackbits(self.dets[idx], axis=1, count=self.n_det)
        return self.layout.to_grid(bits), self.obs[idx]

    def indices_for(self, p):
        return np.nonzero(self.p == p)[0]


class StimStream:
    """Fresh training shots from Stim for every batch (no shot is ever reused).

    Seeds start at 40,000,000, away from gen_data.py's val/test seeds and run_stage1.py's.
    Each batch is split evenly across ps (or by `weights`).
    """

    def __init__(self, code, rounds, basis, ps, seed=0, weights=None, pauli_p=None,
                 heralds="none"):
        from codes import get_any_code
        from noise import make_circuit
        c = get_any_code(code)
        self.ps = list(ps)
        self.weights = np.ones(len(ps)) / len(ps) if weights is None else np.asarray(weights)
        self.samplers = []
        for i, p in enumerate(self.ps):
            circ = make_circuit(code, rounds, basis, p, pauli_p)
            self.samplers.append(circ.compile_detector_sampler(seed=40_000_000 + 1000 * seed + i))
        co = circ.get_detector_coordinates()
        self.layout = Layout(np.array([co[i] for i in range(circ.num_detectors)]), c.hx, c.hz,
                             heralds)
        self.n_logicals = c.lz.shape[0]

    def batch(self, n):
        counts = np.random.default_rng().multinomial(n, self.weights)
        dets, obs = [], []
        for s, k in zip(self.samplers, counts):
            if k:
                d, o = s.sample(int(k), separate_observables=True)
                dets.append(d)
                obs.append(o)
        return (self.layout.to_grid(np.concatenate(dets).astype(np.int32)),
                np.concatenate(obs).astype(np.float32))
