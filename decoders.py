"""
Decoders for Stage 1: BP+OSD on the whole syndrome history, and BP+OSD in
sliding windows (the streaming baseline the neural decoder must beat).

Both work on the detector error model (DEM) that Stim derives from the
circuit:
    H[d, e] = 1  if error mechanism e flips detector d
    L[o, e] = 1  if error mechanism e flips logical observable o
    priors[e]    probability of mechanism e
"""
import numpy as np
import scipy.sparse as sp


def _bposd_class():
    try:                              # ldpc >= 2.0
        from ldpc import BpOsdDecoder
    except ImportError:               # some 2.x builds only expose the submodule
        from ldpc.bposd_decoder import BpOsdDecoder
    return BpOsdDecoder


#  DEM -> matrices
def dem_to_matrices(dem):
    """Convert a stim.DetectorErrorModel to (H, L, priors). Merges duplicate columns.
    
        H column is 432 rows x ~15840 columns (after merging duplicate columns)
        L is 12 rows x ~15740 columns 
        prioirs ~15840 columns

        decoder's job is to first figure out e then XOR it with observables L to predict which observables flipped

    """
    dem = dem.flattened()
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = set(), set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        if not dets:
            # An error that flips no detector is undetectable. If it also flips
            # an observable, it sets a floor no decoder can beat; skip it.
            continue
        key = (frozenset(dets), frozenset(obs))
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)   # XOR of independent events

    keys = list(merged)
    priors = np.array([merged[k] for k in keys])
    hr, hc, lr, lc = [], [], [], []
    for col, (dets, obs) in enumerate(keys):
        hr += list(dets); hc += [col] * len(dets)
        lr += list(obs);  lc += [col] * len(obs)
    H = sp.csc_matrix((np.ones(len(hr), np.uint8), (hr, hc)),
                      shape=(dem.num_detectors, len(keys)))
    L = sp.csc_matrix((np.ones(len(lr), np.uint8), (lr, lc)),
                      shape=(dem.num_observables, len(keys)))
    return H, L, priors


def make_bposd(H, priors, max_iter=100, osd_order=7, schedule="serial"):
    """
    Factory for an ldpc BP+OSD decoder (min-sum BP, OSD-CS post-processing).
    schedule="serial" updates messages one at a time. On circuit-level noise it
    converges far more often than "parallel" (2.0% vs 11.8% failures for bb72,
    p=0.002, same 400 samples; see results/compare_decoders.log).
    """

    """
        The total number of configurations considered is equal to k' + (λ choose 2), where k' = n − RANK(H) is the length of the e[T] vector - archivx 2005.07016
        try all g of weight at most 1, and those g with exactly two 1s in the t most likely non-pivot columns - archivx 2406.14527
    """
    return _bposd_class()(
        sp.csr_matrix(H), # 432 (detectors) × 15,840 (reduced possible number of ways errors could happen) matrix
        error_channel=list(np.clip(priors, 1e-12, 0.5 - 1e-12)), # priors - strictly bw 0 and 0.5 to keep score logic log((1-p)/p) finite
        max_iter=max_iter, # bp gets upto 100 rounds of message passing
        bp_method="minimum_sum", # the fastest approximate version
        schedule=schedule, # serial = one at a time updation ; parallel (flooding) = updates everything at once in a continous loop and tends to oscillate on circuit-level noise (findings 2.0% vs 11.8% failure rates)
        osd_method="osd_cs",
        osd_order=osd_order, # if bp failes then run OSD with order 7 (extra combinations to try) to rescue it

    )


# ---------------------------------------------------------------- full-history decoder
class FullDecoder:
    """Decode all rounds at once. Most accurate, but needs the whole history first."""

    def __init__(self, H, L, priors, decoder_factory=make_bposd, **kw):
        self.L = sp.csr_matrix(L)
        self.dec = decoder_factory(H, priors, **kw)

    def decode(self, syndrome: np.ndarray) -> np.ndarray:
        """
        
        mxn parity check, O(n m^2); m<=432 and n=15840
        
        """
        e = np.asarray(self.dec.decode(syndrome.astype(np.uint8)), dtype=np.uint8)
        return (self.L @ e) % 2 # Gaussian elimination mod 2: XORs the L columns of the chosen faults (which of the chosen columns (12 observables) flipped) => returns 12 predicted flips . to check whether each logical bit (observable) changed or no


# ---------------------------------------------------------------- sliding window
class _Window:
    __slots__ = ("start", "end", "det_idx", "col_idx", "commit_mask", "dec")


class SlidingWindowDecoder:
    """
    problem: FullDecoder waits for every round then decodes, a real machine (like me B) never stops,
    so we need to decode while the rounds are still arriving, commiting to answers about old rounds as we go.

    The idea. Look at a window of W rounds, decide about only the first C rounds of it (commit), then slide forward by C and repeat. With W = 3 and C = 1, on our 7 detector rounds (labels 0–6, where 6 is the final readout):

    round:     0   1   2   3   4   5   6
    window 1: [C   .   .]                  commit faults starting in round 0
    window 2:     [C   .   .]              commit round 1
    window 3:         [C   .   .]          commit round 2
    window 4:             [C   .   .]      commit round 3
    window 5:                 [C   C   C]  last window: commit everything left

    Overlapping-window decoding, the standard streaming baseline. (archivx 2311.03307 and 2403.18901)

    Window k covers rounds [s, s+W). We decode it with only the error
    mechanisms whose *earliest* detector lies in the window, then keep
    ("commit") the ones whose earliest detector lies in the first C rounds.
    Their effect on later detectors is XOR-ed into the syndrome, and the
    window slides forward by C rounds. The last window commits everything.

    Decoders for every window position are built once, in __init__, because
    the window structure is the same for every shot.
    """

    def __init__(self, H, L, priors, det_round, window, commit,
                 decoder_factory=make_bposd, **kw):
        assert 1 <= commit <= window
        self.H = sp.csc_matrix(H)
        self.L = sp.csc_matrix(L)
        det_round = np.asarray(det_round)
        n_rounds = int(det_round.max()) + 1

        # earliest round touched by each error mechanism
        Hc = self.H.tocsc()
        col_first = np.full(Hc.shape[1], n_rounds, dtype=int)
        for j in range(Hc.shape[1]):
            rows = Hc.indices[Hc.indptr[j]:Hc.indptr[j + 1]]
            col_first[j] = det_round[rows].min()

        self.windows = []
        s = 0
        while True:
            e = min(s + window, n_rounds)
            last = e >= n_rounds
            w = _Window()
            w.start, w.end = s, e
            w.det_idx = np.nonzero((det_round >= s) & (det_round < e))[0]
            w.col_idx = np.nonzero((col_first >= s) & (col_first < e))[0]
            commit_end = n_rounds if last else s + commit
            w.commit_mask = col_first[w.col_idx] < commit_end
            sub = self.H[w.det_idx][:, w.col_idx]
            w.dec = decoder_factory(sub, priors[w.col_idx], **kw)
            self.windows.append(w)
            if last:
                break
            s += commit

    def decode(self, syndrome: np.ndarray) -> np.ndarray:
        """
        Input: one shot's 432 detector bits (0/1). 
        Output: 12 bits, the predicted flips of the observables.
        """
        syn = syndrome.astype(np.uint8).copy()
        obs = np.zeros(self.L.shape[0], dtype=np.uint8) #making a working copy of L.shape[0] = 12
        for w in self.windows:
            e = np.asarray(w.dec.decode(syn[w.det_idx]), dtype=np.uint8) # run BP+OSD on the columns of the selected window to confirm "did this fault actually happen?"
            committed = w.col_idx[w.commit_mask & (e == 1)] # fault starts in the last window & e==1 ; 
            # w.col_idx = convert from "position inside this window" back to the global column number in the full H
            # so comitted holds misread's colmn number
            if committed.size: #then reset 
                # The full H column is used so that the fault's detectors in future windows get crossed off too
                syn ^= (np.asarray(self.H[:, committed].sum(axis=1)).ravel() % 2).astype(np.uint8) # xor the fault's column into the record
                
                obs ^= (np.asarray(self.L[:, committed].sum(axis=1)).ravel() % 2).astype(np.uint8)
        return obs
