"""One place that builds the Stim circuit for any (code, noise) setting.

Pauli mode (pauli_p is None):  `point` is the circuit-level Pauli strength p   (Stages 1-3, 5).
Erasure mode (pauli_p = p0):   Pauli strength p0 everywhere plus heralded erasure of every data
                               qubit at rate `point` = pe per round                (Stage 4).
"""
from circuit_loss import build_loss_circuit
from codes import get_any_code


def make_circuit(code_name, rounds, basis, point, pauli_p=None):
    code = get_any_code(code_name)
    if pauli_p is None:
        return build_loss_circuit(code, rounds, point, basis, pe=0.0)   # == circuit.py's circuit
    return build_loss_circuit(code, rounds, pauli_p, basis, pe=point)


def dem_of(circuit):
    """Detector error model; heralded erasures need approximate_disjoint_errors."""
    return circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
