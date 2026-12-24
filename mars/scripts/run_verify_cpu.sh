#!/bin/bash
# Runner: core GNN operator verification on CPU backend (cross-check)
set -u
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
cd "$HOME/pyg-mars-work"
exec "$HOME/venv-pyg/bin/python" verify_gnn_ops.py \
  --device cpu --json verify_results_cpu.json \
  --root "$HOME/pyg-mars-work/datasets"