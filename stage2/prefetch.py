"""Generate fresh Stim training batches in background processes.

On a fast GPU one Stim process can't keep up (sampling + grid building is ~17 ms per 512
shots), so N worker processes fill a queue and the trainer just pops batches.
Each worker has its own seed, so no two workers (or two resumes) produce the same shots.
"""
import multiprocessing as mp
import queue

import numpy as np


def _make(code, rounds, basis, ps, seed, weights, nkw=None):
    """rounds: int or list of ints. A list gives one stream per length; each batch picks one."""
    from .data import StimStream
    rs = rounds if isinstance(rounds, (list, tuple)) else [rounds]
    streams = [StimStream(code, r, basis, ps, seed=seed * 64 + i, weights=weights,
                          **(nkw or {}))
               for i, r in enumerate(rs)]
    rng = np.random.default_rng(seed)
    return lambda n: streams[rng.integers(len(streams))].batch(n)


def _worker(q, stop, code, rounds, basis, ps, weights, seed, batch, nkw):
    sample = _make(code, rounds, basis, ps, seed, weights, nkw)
    while not stop.is_set():
        x, y = sample(batch)
        item = (x.astype(np.int8), y)              # int8 tokens: 4x less to pickle
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                break
            except queue.Full:
                pass


class Prefetcher:
    def __init__(self, n_workers, code, rounds, basis, ps, batch, seed, weights=None, depth=None,
                 nkw=None):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=depth or 4 * n_workers)
        self.stop = ctx.Event()
        self.procs = [ctx.Process(target=_worker, daemon=True,
                                  args=(self.q, self.stop, code, rounds, basis, list(ps),
                                        weights, seed + w, batch, nkw))
                      for w in range(n_workers)]
        for p in self.procs:
            p.start()

    def next(self, timeout=120):
        return self.q.get(timeout=timeout)

    def close(self):
        self.stop.set()
        for p in self.procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()


class InlineStream:
    """Same interface without worker processes (n_workers = 0)."""

    def __init__(self, code, rounds, basis, ps, batch, seed, weights=None, nkw=None):
        self.sample, self.batch = _make(code, rounds, basis, ps, seed, weights, nkw), batch

    def next(self, timeout=None):
        return self.sample(self.batch)

    def close(self):
        pass
