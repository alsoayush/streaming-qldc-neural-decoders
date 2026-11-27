"""stage 4 - memory circuit with heralded erasures (atom loss detected and reloaded).

Same circuit and noise model as circuit.py, plus:

  * at the start of every round, each data qubit is erased with probability `pe`
    (stim HERALDED_ERASE: the qubit gets a uniformly random Pauli I/X/Y/Z and a herald bit = 1).
    Physically: an atom lost (or an erasure-converted gate error) that is detected at the
    round boundary and replaced/reloaded, so the qubit is maximally mixed but we know where.
  * every herald bit is a DETECTOR with coordinates (qubit, round, 2). It is deterministic
    (0 unless erased), so in the detector error model each erasure mechanism includes its own
    herald detector. Decoding with those detectors = loss-aware; deleting them = loss-blind.

With pe = 0 this produces exactly the same circuit as circuit.build_memory_circuit
(checked in test_loss.py), so Stage 1-3 numbers carry over.

Works for any CSS code object with n, hx, hz, lx, lz, z_layers, x_layers (BB or lifted-product).

3 types of decoders:
Loss-aware: the decoder sees the heralds.
Loss-blind: the heralds are deleted, so the decoder must guess from ordinary detectors alone.
Delayed (w3): a loss is only known to have happened somewhere within a 3-round window, which is more realistic if imaging is slow.

The network has one token per check, not per qubit, so qubit heralds must be turned into check information. Each check's token also records how many of its 6 data qubits were lost this round: 0, 1, or 2+. 
Combined with silent / fired / no detector, that's 3 × 3 = 9 token values instead of 3 (n_tokens = 9). 
The architecture is otherwise unchanged; det_emb just has 9 rows.

findings: heralds make BP+OSD 1.8–6.7× more accurate, but the network only 1.1–2.0×.
"""
import numpy as np
import stim

HERALD = 2      # detector coordinate "type" for herald detectors


class _Recorder:
    def __init__(self, circuit: stim.Circuit):
        self.c = circuit
        self.count = 0

    def measure(self, gate, qubits, arg=None):
        qubits = [int(q) for q in qubits]
        if arg is None:
            self.c.append(gate, qubits)
        else:
            self.c.append(gate, qubits, arg)
        idx = np.arange(self.count, self.count + len(qubits))
        self.count += len(qubits)
        return idx

    def recs(self, abs_indices):
        return [stim.target_rec(int(i) - self.count) for i in abs_indices]


def build_loss_circuit(code, rounds: int, p: float, basis: str = "Z",
                       pe: float = 0.0) -> stim.Circuit:
    assert basis in ("Z", "X") and rounds >= 1
    n = code.n
    mz, mx = code.hz.shape[0], code.hx.shape[0]
    data = np.arange(n)
    z_anc = np.arange(n, n + mz)
    x_anc = np.arange(n + mz, n + mz + mx)
    c = stim.Circuit()
    rec = _Recorder(c)

    def noise(name, targets, prob):
        targets = [int(t) for t in targets]
        if prob > 0 and targets:
            c.append(name, targets, prob)

    for q in data:
        c.append("QUBIT_COORDS", [int(q)], [int(q), 0])
    for i, q in enumerate(z_anc):
        c.append("QUBIT_COORDS", [int(q)], [i, 1])
    for i, q in enumerate(x_anc):
        c.append("QUBIT_COORDS", [int(q)], [i, 2])

    if basis == "Z":
        c.append("R", data.tolist())
        noise("X_ERROR", data, p)
    else:
        c.append("RX", data.tolist())
        noise("Z_ERROR", data, p)

    prev_z, prev_x = None, None
    for r in range(rounds):
        heralds = None
        if pe > 0:                                       # loss + detection + reload
            heralds = rec.measure("HERALDED_ERASE", data, pe)
            for q in data:
                c.append("DETECTOR", rec.recs([heralds[q]]), [int(q), r, HERALD])

        c.append("R", z_anc.tolist())
        noise("X_ERROR", z_anc, p)
        noise("DEPOLARIZE1", data, p)
        for layer in code.z_layers:
            pairs = np.empty(2 * mz, dtype=int)
            pairs[0::2] = layer
            pairs[1::2] = z_anc
            c.append("CX", pairs.tolist())
            noise("DEPOLARIZE2", pairs, p)
            noise("DEPOLARIZE1", np.setdiff1d(data, layer), p)
        noise("X_ERROR", z_anc, p)
        cur_z = rec.measure("M", z_anc)
        noise("DEPOLARIZE1", data, p)

        c.append("RX", x_anc.tolist())
        noise("Z_ERROR", x_anc, p)
        for layer in code.x_layers:
            pairs = np.empty(2 * mx, dtype=int)
            pairs[0::2] = x_anc
            pairs[1::2] = layer
            c.append("CX", pairs.tolist())
            noise("DEPOLARIZE2", pairs, p)
            noise("DEPOLARIZE1", np.setdiff1d(data, layer), p)
        noise("Z_ERROR", x_anc, p)
        cur_x = rec.measure("MX", x_anc)
        noise("DEPOLARIZE1", data, p)

        for i in range(mz):
            if prev_z is None:
                if basis == "Z":
                    c.append("DETECTOR", rec.recs([cur_z[i]]), [i, r, 0])
            else:
                c.append("DETECTOR", rec.recs([cur_z[i], prev_z[i]]), [i, r, 0])
        for i in range(mx):
            if prev_x is None:
                if basis == "X":
                    c.append("DETECTOR", rec.recs([cur_x[i]]), [i, r, 1])
            else:
                c.append("DETECTOR", rec.recs([cur_x[i], prev_x[i]]), [i, r, 1])
        prev_z, prev_x = cur_z, cur_x

    if basis == "Z":
        noise("X_ERROR", data, p)
        dm = rec.measure("M", data)
        H, last, typ, L = code.hz, prev_z, 0, code.lz
    else:
        noise("Z_ERROR", data, p)
        dm = rec.measure("MX", data)
        H, last, typ, L = code.hx, prev_x, 1, code.lx
    for i in range(H.shape[0]):
        support = np.nonzero(H[i])[0]
        c.append("DETECTOR", rec.recs(list(dm[support]) + [last[i]]), [i, rounds, typ])
    for j, row in enumerate(L):
        c.append("OBSERVABLE_INCLUDE", rec.recs(dm[np.nonzero(row)[0]]), j)
    return c


def herald_mask(circuit: stim.Circuit) -> np.ndarray:
    """Boolean mask over detectors: True for herald detectors."""
    co = circuit.get_detector_coordinates()
    return np.array([len(co[i]) > 2 and int(co[i][2]) == HERALD
                     for i in range(circuit.num_detectors)])
