"""Stage 2: recurrent transformer decoder for BB codes.

Layout (framework-agnostic pieces are numpy only):
  data.py           detectors -> (round, check) token grid; check graph; shot loading/batching
  common.py         configs, LR schedule, checkpoint I/O (npz, shared by both backends), metrics
  model_torch.py    the model in PyTorch (CUDA / MPS / CPU)
  model_mlx.py      the same model in MLX (Apple silicon); identical parameter names
  backends.py       TorchBackend / MLXBackend: train_step, predict, save, load (same interface)
  train.py          training CLI (any backend)
  infer.py          evaluate a checkpoint: LER and ms/shot, appends to results CSV
  bench.py          time a train step and inference on each backend
  check_parity.py   load the same weights into both models and compare outputs

Run everything from qldpc_stage1/, e.g.  python -m stage2.train --backend mlx
"""
