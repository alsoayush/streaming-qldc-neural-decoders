# Streaming neural decoder with a cached state for qLDPC codes

Preprint: [`paper/preprint.pdf`](paper/preprint.pdf). The study is about the bb72 code; a short
lifted-product experiment is included at the end of the results.

## Motivation

Quantum LDPC codes such as bivariate-bicycle (BB) and lifted-product (LP) codes store many logical
qubits in far fewer physical qubits than the surface code. Reconfigurable neutral-atom arrays can
implement their long-range checks, which makes them a leading candidate for high-rate quantum memory.
The catch is decoding: syndromes arrive every round and have to be decoded in real time. The standard
decoder, BP+OSD, is accurate but takes seconds per shot in our single-threaded Python setup, and
atom arrays add a new error type, atom loss, that the decoder should know about.

Neural decoders have reached high accuracy on surface and colour codes (AlphaQubit, and the streaming
AlphaQubit 2), and recently on BB codes with a convolutional decoder (Gu et al.). This project
asks how a streaming neural decoder does on qLDPC codes, and how to trade accuracy for compute in
real time.

## What this is

A recurrent transformer that reads the syndrome one round at a time:

- **Tokens are the code's checks.** Each round, every stabiliser check becomes one token. Attention
  between checks gets a learned bias depending on whether the two checks share a data qubit.
- **Cached state, refreshed every k rounds.** A per-check state is updated every round by a cheap
  3-block "fast" stack. Every k rounds, and before the final readout, a 6-block "refresh" stack
  re-processes it. The model is trained with random k, so k can be chosen at inference time: a knob
  between accuracy and compute per round. The idea is adapted from VidLaDA's MARS-Cache (He et al.),
  which caches video-frame states and refreshes them asynchronously.
- **Atom loss as input.** For heralded erasures, each check token also gets the number of lost
  qubits in its support that round.
- **Query readout.** One learned query per logical qubit attends over the final state and predicts
  whether that logical was flipped.

![architecture](figures/architecture.png)

Training data are fresh Stim samples of a circuit-level-noise memory experiment, generated on the
fly. Baselines are BP+OSD-CS (order 7, `ldpc`) and Relay-BP (`relay-bp`), decoding the same
circuits with the full syndrome history.

## Results

**bb72 [[72,12,6]], 12 rounds, test set.** The cache model is trained for 80k steps (41M shots,
about 3.4 h on one RTX A6000) with 3 seeds, pooled (20k shots per seed), and once for 160k steps
(82M shots, 6.8 h, seed 0, 20k shots). 95% Wilson intervals.

| p | NN 80k, refresh every round | NN 80k, every 2 rounds | NN 160k, every round | NN 160k, every 2 rounds | BP+OSD | Relay-BP |
|---|---|---|---|---|---|---|
| 0.0015 | 2.37% [2.25, 2.49] | 2.55% [2.43, 2.68] | **1.96% [1.77, 2.16]** | 2.05% | 1.79% [1.58, 2.03] | 2.12% [1.93, 2.32] |
| 0.002 | 7.67% | 8.39% | 5.94% | 6.32% | 5.17% [4.05, 6.57] | 5.85% [5.53, 6.18] |
| 0.003 | 37.9% | 41.3% | 32.0% | 35.1% | 22.2% [19.0, 25.7] | 23.4% [22.2, 24.6] |

![cache refresh](figures/cache_refresh.png)

- **Matches BP+OSD at low noise with enough training, not yet at higher noise.** After 80k steps the
  network is 1.3× worse than BP+OSD and 1.1× worse than Relay-BP at p = 0.0015. Training 160k steps
  brings it to 1.96%, inside BP+OSD's interval and below Relay-BP's point estimate, and lowers the
  error at every p and refresh interval; its validation error was still falling at the end. At
  p = 0.002 and 0.003 it is still 1.15× and 1.44× worse than BP+OSD. The 160k result is one seed.
- **Refresh interval is a real compute knob.** Refreshing every 2 rounds instead of every round uses
  31% fewer layers per round for 5–10% more error. Refreshing only before the readout uses 62%
  fewer layers for about 1.5× the error. The ordering is the same for every seed.
- **Against a plain recurrent model** with the same layers per round. In an equal-compute control at
  step 24k (validation, p = 0.0015; 3 to 5 seeds each), the cache model has 25%, 30% and 19% lower
  mean error at 3.5, 6.2 and 9 layers per round, and its seeds stay within 1.4× of each other, while
  plain seeds spread up to 3.3×. Trained for 80k steps, one of two plain 6-layer seeds matches the
  cache model and the other is 2× worse. The cache model is more consistent across seeds and gives
  a compute knob; it does not have a higher ceiling.
- **Latency.** Decoding one shot at a time on an RTX A6000 with CUDA graphs takes 173–463 µs per
  round, i.e. 2.6 ms (refresh before readout only) to 6.1 ms (refresh every round) per 12-round shot.
  For comparison, BP+OSD takes about 3–4 s per 12-round shot on one CPU core in our setup (different
  hardware, so this is not a like-for-like speed claim).

**Heralded erasures (atom loss), bb72, 6 rounds, Pauli p = 0.001.**

![erasure](figures/erasure.png)

Telling the network where atoms were lost helps at erasure rates of 1% and above (up to 2× lower
error at 3% for the better seed). Loss-aware BP+OSD remains far better than any of the networks.

**Lifted-product code lp200 [[200,20,≤10]], 6 rounds.** The code is built with Panteleev and
Kalachev's lifted-product construction (`codes.py`); the distance is an upper bound from a randomised
search.

![lifted product](figures/lifted_product.png)

The same architecture trains on the larger code but did not perform well: after 40k steps it is
more than 10× worse than BP+OSD (3.3% vs 0.25% at p = 0.001; figure above). Training 3× longer
(120k steps) only reached 2.5%, with validation error flat over the last 20k steps, while a model
twice as wide (`--d-model 192`, 2.0M parameters) at the original 40k steps reached 1.76%, still 7×
worse than BP+OSD. So on this code the architecture, not only the training budget, is the limit.
A second seed of the original model reached 4.9%.

## Usage

```bash
pip install -r requirements.txt
```

**1. Validation and test sets** (training samples are generated on the fly):
```bash
python gen_data_v2.py --code bb72 --rounds 12 --ps 0.0015 0.002 0.003
```

**2. Train the cache model** (the 80k-step bb72 run above; `--steps 160000 --name s3_cache_160k` for the longer run):
```bash
python -m stage2.train --device cuda --amp --compile blocks --fresh --data-workers 4 \
    --rounds 12 --train-rounds 3 6 9 12 --readout query --d-model 128 --heads 4 --batch 512 \
    --steps 80000 --warmup 1000 --eval-every 4000 --ckpt-every 1000 \
    --layers 3 --refine-layers 6 --refresh-choices 1 2 4 0 --name s3_cache_80k
```
A plain recurrent model is the same command without `--refine-layers` / `--refresh-choices` and with
`--layers L`. Rerunning a command resumes from `checkpoints/<name>_last.pt`.

**3. Evaluate** on the test set, for every refresh interval:
```bash
python -m stage2.stage3_eval --ckpt checkpoints/s3_cache_80k.npz --split test --device cuda
python -m stage2.infer --ckpt checkpoints/s3_cache_80k.npz --split test --device cuda
python -m stage2.latency_cuda --ckpt checkpoints/s3_cache_80k.npz
```

**4. Baselines** on fresh samples of the same circuit:
```bash
python run_stage1.py --code bb72 --rounds 12 --ps 0.0015 0.002 0.003 --decoders full --workers 8
python relay_ler.py --rounds 12 --ps 0.0015 0.002 0.003 --shots 20000
python compare_fast_decoders.py --ps 0.0015 0.002 0.003 --shots 2000
```

**Erasure and lifted-product experiments:**
```bash
python gen_data_v2.py --code bb72 --rounds 6 --pauli-p 0.001 --ps 0.005 0.01 0.02 0.03
python -m stage2.train --device cuda --amp --compile blocks --fresh --data-workers 4 --code bb72 --rounds 6 \
    --pauli-p 0.001 --train-ps 0.005 0.01 0.02 0.03 --val-ps 0.005 0.01 0.02 0.03 --readout query \
    --d-model 128 --heads 4 --layers 6 --batch 1024 --steps 25000 --warmup 1000 --eval-every 2500 \
    --ckpt-every 1000 --heralds exact --name s4_aware          # --heralds none: loss-blind
python bposd_eval.py --code bb72 --rounds 6 --pauli-p 0.001 --ps 0.005 0.01 0.02 0.03 --decoders aware blind

python gen_data_v2.py --code lp200 --rounds 6 --ps 0.001 0.0015 0.002
python -m stage2.train --device cuda --amp --compile blocks --fresh --data-workers 4 --code lp200 --rounds 6 \
    --train-rounds 2 4 6 --train-ps 0.0005 0.001 0.0015 0.002 --val-ps 0.001 0.0015 0.002 --readout query \
    --d-model 128 --heads 4 --layers 6 --batch 512 --steps 40000 --warmup 1000 --eval-every 4000 \
    --ckpt-every 1000 --name s5_lp200
python bposd_eval.py --code lp200 --rounds 6 --ps 0.001 0.0015 0.002 --decoders full
```

Networks trained with `--amp` are scored in bf16 by `train.py`'s final TEST lines and in fp32 by
`infer.py` / `stage3_eval.py`. The two usually agree to within a few failures;
`stage2/rescore_precision.py` compares them.

## Files

| file | what |
|---|---|
| `bb_code.py`, `codes.py` | BB codes and the lp200 lifted-product code: parity checks, logicals, CNOT layers |
| `circuit.py`, `circuit_loss.py`, `noise.py` | Stim memory circuits: circuit-level Pauli noise, heralded erasure |
| `gen_data.py`, `gen_data_v2.py` | validation/test sets (disjoint seeds from training and baselines) |
| `decoders.py`, `run_stage1.py`, `bposd_eval.py` | BP+OSD baselines (full history and sliding window) |
| `compare_fast_decoders.py`, `relay_ler.py` | BP+OSD vs BP+LSD vs Relay-BP on identical samples |
| `stage2/model_torch.py` | the recurrent transformer (`step`, `refresh`, `readout`) |
| `stage2/train.py` | training with on-the-fly Stim sampling, checkpoints, resume |
| `stage2/infer.py`, `stage2/stage3_eval.py` | test-set evaluation; accuracy vs refresh interval |
| `stage2/latency_cuda.py` | batch-1 streaming latency on CUDA (eager, torch.compile, CUDA graphs) |
| `stage2/data.py`, `stage2/prefetch.py`, `stage2/common.py`, `stage2/backends.py` | data loading, background samplers, configs, torch/MLX backends |

## References

**Codes and hardware**
- Bravyi et al., High-threshold and low-overhead fault-tolerant quantum memory, *Nature* 627, 778 (2024), arXiv:2308.07915 (BB codes).
- Panteleev, Kalachev, Quantum LDPC codes with almost linear minimum distance, *IEEE Trans. Inf. Theory* 68, 213 (2022), arXiv:2012.04068 (lifted-product codes; `codes.py`).
- Xu et al., Constant-overhead fault-tolerant quantum computation with reconfigurable atom arrays, *Nat. Phys.* 20, 1084 (2024), arXiv:2308.08648.

**Classical decoders (baselines)**
- Panteleev, Kalachev, Degenerate quantum LDPC codes with good finite length performance, *Quantum* 5, 585 (2021), arXiv:1904.02703 (BP+OSD).
- Roffe, White, Burton, Campbell, Decoding across the quantum LDPC code landscape, *Phys. Rev. Research* 2, 043423 (2020), arXiv:2005.07016 (BP+OSD-CS).
- Huang, Puri, Improved noisy syndrome decoding of quantum LDPC codes with sliding window, arXiv:2311.03307.
- Gong, Cammerer, Renes, Toward low-latency iterative decoding of QLDPC codes under circuit-level noise, arXiv:2403.18901 (sliding windows on BB codes).
- Müller et al., Improved belief propagation is sufficient for real-time decoding of quantum memory, arXiv:2506.01779 (Relay-BP).
- Hillmann et al., Localized statistics decoding, *Nat. Commun.* (2025), arXiv:2406.18655 (BP+LSD).

**Neural decoders**
- Bausch et al., Learning high-accuracy error decoding for quantum processors, *Nature* 635, 834 (2024) (AlphaQubit).
- Senior et al., A scalable and real-time neural decoder for topological quantum codes, arXiv:2512.07737 (AlphaQubit 2: streaming decoder, per-logical cross-attention readout).
- Gu, Bonilla Ataides, Lukin, Yelin, Scalable neural decoders for practical fault-tolerant quantum computation, arXiv:2604.08358 (convolutional decoder for BB codes).

**Erasure and atom loss**
- Wu, Kolkowitz, Puri, Thompson, Erasure conversion for fault-tolerant quantum computing in alkaline earth Rydberg atom arrays, *Nat. Commun.* 13, 4657 (2022).
- Perrin, Jandura, Pupillo, Quantum error correction resilient against atom loss, arXiv:2412.07841 (loss-detection units, adaptive decoding; surface code).
- Baranes, Cain, Bonilla Ataides, Bluvstein, Sinclair, Vuletić, Zhou, Lukin, Leveraging atom loss errors in fault tolerant quantum algorithms, arXiv:2502.20558 (delayed-erasure decoder).
- Wang et al., AI-enabled qubit loss detection and replenishment strategy for atom array quantum computing, arXiv:2604.14269 (spatiotemporal GNN decoder with qubit loss).

**Architecture**
- He et al., VidLaDA: bidirectional diffusion large language models for efficient video understanding, arXiv:2601.17868 (MARS-Cache: cached states with asynchronous refresh, the idea behind our refresh every k rounds).
- Carion et al., End-to-end object detection with transformers (DETR), ECCV 2020, arXiv:2005.12872, and Jaegle et al., Perceiver, ICML 2021, arXiv:2103.03206 (learned-query readout).

**Software**
- Gidney, Stim: a fast stabilizer circuit simulator, *Quantum* 5, 497 (2021).
- Roffe, LDPC: Python tools for low density parity check codes (2022), github.com/quantumgizmos/ldpc (BP+OSD, BP+LSD).
- `relay-bp` (PyPI), the implementation of Müller et al.'s Relay-BP.
