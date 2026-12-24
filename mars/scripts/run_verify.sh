#!/bin/bash
# Runner: core GNN operator verification on mars GPU (real machine)
# Mandatory env: HPCC_PATH (mars torch USE_HPCC gate), LD_LIBRARY_PATH, LD_PRELOAD
set -u
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export LD_PRELOAD=/opt/hpcc/lib64/libruntime_cu.so:/opt/hpcc/lib64/libhpcc_mathlib_host.so
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1
cd "$HOME/pyg-mars-work"
exec "$HOME/venv-pyg/bin/python" verify_gnn_ops.py \
  --device cuda --json verify_results_gpu.json \
  --root "$HOME/pyg-mars-work/datasets"