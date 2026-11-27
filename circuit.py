"""
Stim memory experiment for a BB code under uniform circuit-level noise.

Each syndrome-extraction round:
  1. Z-check stage: reset Z ancillas, 6 CNOT layers (data -> ancilla), measure.
  2. X-check stage: reset X ancillas in |+>, 6 CNOT layers (ancilla -> data), measure in X.

Noise model (standard "SD6"-style, strength p everywhere):
  - X/Z_ERROR(p) after every reset and before every measurement
  - DEPOLARIZE2(p) after every CNOT
  - DEPOLARIZE1(p) on data qubits that are idle during a CNOT layer
  - DEPOLARIZE1(p) on all data qubits while ancillas are measured/reset

this simple schedule is not IBM's optimised depth-8 circuit. The
circuit-level distance may be below 12, so treating the numbers as a baseline
for *this* circuit. All decoders in this project are compared on the same
circuit, so the comparison stays fair.

Detector coordinates are (check_index, round, type) with type 0 = Z check,
1 = X check. Final data-measurement detectors sit at round = `rounds`.
Stage 2 (the neural decoder) relies on these coordinates.
"""
import numpy as np
import stim

from bb_code import BBCode


class _Recorder:
    """Tracks absolute measurement indices so detectors are easy to write.
    
    Step 1: every measurement writes one line
    Round 1:  lines   0 – 35   Z-check answers   (line 4  = Z-check 4's answer)
            lines  36 – 71   X-check answers

    Round 2:  lines  72 – 107  Z-check answers   (line 76 = Z-check 4's answer)
            lines 108 – 143  X-check answers

    Round 3:  lines 144 – ...

    Step 2: detector says "xor these lines together"
    the detector for z-check in round 2 asks if the answer changed since last round? i.e XOR line 76 with line 4

    Step 3: convert to relative indices by filling up rec[-1] and rec[-2] correctly bcz Stim's design choice

    Step 4: Recorder class just translates for us
    

    total 432 detectors:
        0-35 first round of z checks
        36-395 round 1-5: 36 z checks then 36 x checks each round
        396-431: final readout, Z-checks (detector 396 + i is Z-check i)
    """


    def __init__(self, circuit: stim.Circuit):
        self.c = circuit
        self.count = 0 #how many measurements have happened so far

    def measure(self, gate: str, qubits) -> np.ndarray:
        """
        does the measurinng and hands back the absolute numbers;

        eg: for round 1:
        cur_z = rec.measure("M", z_anc) returns 0–35, and count becomes 36
        cur_x = rec.measure("MX", x_anc) returns 36–71, and count becomes 72

        """


        qubits = [int(q) for q in qubits]
        self.c.append(gate, qubits) # add the M/MX to the circuit
        idx = np.arange(self.count, self.count + len(qubits)) #their absolute numbers
        self.count += len(qubits) # advance the counter
        return idx

    def recs(self, abs_indices):
        """
        Converts absolute numbers back to stim's backwards form: absolute index - measurements so far
        	Absolute number,	Count when the detector is written, 	Stim form

            cur_z[4] (round 2),	72 + 4 = 76,	144,	76 − 144 = rec[-68]
            prev_z[4] (round 1),	4	144,	4 − 144 = rec[-140]
        """

        # rec[-k] as stim understands "k lines back from the newest line" eg: end of round 1, check 4 -> rec[4-72] = rec[-68]
        return [stim.target_rec(int(i) - self.count) for i in abs_indices]


def build_memory_circuit(code: BBCode, rounds: int, p: float,
                         basis: str = "Z") -> stim.Circuit:
    assert basis in ("Z", "X")
    assert rounds >= 1
    n = code.n
    mz, mx = code.hz.shape[0], code.hx.shape[0] # number of z and x stabaliser checks
    # input(f'{mz = } {mx = }')
    data = np.arange(n) # 0 ... 71 : data qbits - hold the 12 logical qbits
    z_anc = np.arange(n, n + mz) # 72 ... 107 : z-ancillas - 72+i
    x_anc = np.arange(n + mz, n + mz + mx) # 108 ... 143 : x-ancillas - 108+i

    c = stim.Circuit()
    rec = _Recorder(c)

    def noise(name, targets, prob):
        
        """
        p = 0.001; prob of not flipping = 0.999.
        avg number of bad qbits = 72 * 0.001 = .072;
        prob that each qbit starts fine = (0.999)^72 = 0.93 = 93% of shots start fine
        prob that only one starts bad = 0.72 * 0.001 * (0.999)^71
        """

        targets = [int(t) for t in targets]
        if prob > 0 and targets:
            c.append(name, targets, prob)

    # qubit coordinates (just for visualisation tools)
    for q in data:
        # data bits on index 0, z ancillas on row 1, x on row 2
        c.append("QUBIT_COORDS", [int(q)], [int(q), 0]) 
    for i, q in enumerate(z_anc):
        c.append("QUBIT_COORDS", [int(q)], [i, 1])
    for i, q in enumerate(x_anc):
        c.append("QUBIT_COORDS", [int(q)], [i, 2])

    # initialise data
    if basis == "Z":
        # we're testing 0_L> state (protection against logical X errors)
        c.append("R", data.tolist()); # reset to 0> to insert x errors that flips the z basis value
        noise("X_ERROR", data, p)
    else:
        
        # we're testing +_L> state (protection against logical Z errors)
        c.append("RX", data.tolist()); # reset to +> to insert Z errors
        noise("Z_ERROR", data, p)

    prev_z, prev_x = None, None
    for r in range(rounds):
        # one round, Z-check stage
        c.append("R", z_anc.tolist()); # R means reset to the state 0>

        noise("X_ERROR", z_anc, p) # since reset can also introduce errors, so antcilla may start the stabiliser measurement incorrectly i.e start as 1 instead of 0
        noise("DEPOLARIZE1", data, p) # data qbits stay idle while that happens

        # z errors flow from target -> control
        # since CNOTs have phase kickback
        for layer in code.z_layers:

            # each layer is one timestep of parallel CNOT operations

            pairs = np.empty(2 * mz, dtype=int)
            pairs[0::2] = layer          # control = data
            pairs[1::2] = z_anc          # target  = ancilla
            c.append("CX", pairs.tolist()) # just coupling the z layer indices to corresponding antcillas
            noise("DEPOLARIZE2", pairs, p)
            noise("DEPOLARIZE1", np.setdiff1d(data, layer), p)
        noise("X_ERROR", z_anc, p)
        cur_z = rec.measure("M", z_anc)
        noise("DEPOLARIZE1", data, p)

        # X-check stage
        # since we cannot simply repeat the Z check as X and Z are different measurement basis, to measure an X-check we prepare the ancilla in +>
        # then we reverse the CNOT orientation: antcilla: control data: target
        c.append("RX", x_anc.tolist());  # rx resets the antcilla to +>

        noise("Z_ERROR", x_anc, p) # as z errors can change the antcilla to -> for X basis measurement (since x and z are anticommute)

        # x-errors flow from control -> target
        for layer in code.x_layers:      # 6 layers for us
            pairs = np.empty(2 * mx, dtype=int)
            pairs[0::2] = x_anc          # control = ancilla
            pairs[1::2] = layer          # target  = data
            c.append("CX", pairs.tolist()) # [antcilla1, data_1, antcilla2, data_2, ...]
            
            noise("DEPOLARIZE2", pairs, p) # randomly applies selected non-identity 2 bit pauli error with total prob p (as real 2 qbit gates can introduce errors on either participating q bit or correlated errors on both) : 36 cnot pairs (36 per layer)

            noise("DEPOLARIZE1", np.setdiff1d(data, layer), p) # single qbit depolarising noise on idle data (36 per layer)
        noise("Z_ERROR", x_anc, p) # before measurement : 36 x-ancillas
        cur_x = rec.measure("MX", x_anc) # MX measures the antcillas in X basis.

        # why not just reverse the CNOT gate? -> bcz preparing +> as antcilla allows us to extract the product of the data's X eigenvector

        # fundamental diff bw 2 stages is that to measure Z basis, we prepare antcilla 0>

        # since Z 0> = 0> ; Z 1> = - |1>
        #       Z +> = -> ; z -> = +>

        noise("DEPOLARIZE1", data, p) # after measurement

        """  

        detector block! 
        
        """
        for i in range(mz): #each of 36 z checks
            if prev_z is None:
                if basis == "Z":   # first-round Z checks are deterministic UNLIKE x checks
                    c.append("DETECTOR", rec.recs([cur_z[i]]), [i, r, 0])
            else:
                c.append("DETECTOR", rec.recs([cur_z[i], prev_z[i]]), [i, r, 0]) #just xor the last round
        for i in range(mx):
            if prev_x is None:
                if basis == "X":
                    c.append("DETECTOR", rec.recs([cur_x[i]]), [i, r, 1])
            else:
                c.append("DETECTOR", rec.recs([cur_x[i], prev_x[i]]), [i, r, 1])
        prev_z, prev_x = cur_z, cur_x

    # final data measurement: to see if the data survived and 1 last "free" round of Z-checks. different from the 36 measurement of ancillas during the rounds
    if basis == "Z":
        noise("X_ERROR", data, p) # since readout can flip a bit
        dm = rec.measure("M", data) # measure the 72 new lines 
        H, last, typ, L = code.hz, prev_z, 0, code.lz
    else:
        noise("Z_ERROR", data, p)
        dm = rec.measure("MX", data)
        H, last, typ, L = code.hx, prev_x, 1, code.lx

    for i in range(H.shape[0]):
        support = np.nonzero(H[i])[0]   # six data qbits of Z-check i
        c.append("DETECTOR", rec.recs(list(dm[support]) + [last[i]]),
                 [i, rounds, typ])   # 6 data bits XOR last round's ancilla answer
    for j, row in enumerate(L):
        c.append("OBSERVABLE_INCLUDE", rec.recs(dm[np.nonzero(row)[0]]), j)
    return c


def detector_rounds(circuit: stim.Circuit) -> np.ndarray:
    """Round index of every detector, read from its coordinates."""
    coords = circuit.get_detector_coordinates()
    return np.array([int(coords[i][1]) for i in range(circuit.num_detectors)])
