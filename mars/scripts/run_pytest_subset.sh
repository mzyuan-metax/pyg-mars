#!/bin/bash
# Runner: upstream PyG test suite subset (real machine)
# Subset rationale: core GNN layers + message passing + data/batch + loader +
# scatter/utils + pooling — all offline-safe (no dataset downloads; the
# `-m "not rag and not dataset"` filter matches upstream CI convention).
# Runs against the source tree in ~/pyg-mars-work/src (byte-identical to the
# installed wheel except version metadata; verified upstream sdist==tag+ver).
set -u
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export LD_PRELOAD=/opt/hpcc/lib64/libruntime_cu.so:/opt/hpcc/lib64/libhpcc_mathlib_host.so
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1
cd "$HOME/pyg-mars-work"/src
exec "$HOME/venv-pyg/bin/python" -m pytest \
  test/nn/conv/test_gcn_conv.py \
  test/nn/conv/test_gat_conv.py \
  test/nn/conv/test_sage_conv.py \
  test/nn/conv/test_graph_conv.py \
  test/nn/conv/test_message_passing.py \
  test/nn/conv/test_edge_conv.py \
  test/nn/conv/test_gin_conv.py \
  test/nn/aggr/test_basic.py \
  test/data/test_batch.py \
  test/data/test_data.py \
  test/loader/test_dataloader.py \
  test/utils/test_scatter.py \
  test/utils/test_coalesce.py \
  test/utils/test_degree.py \
  test/utils/test_softmax.py \
  test/nn/pool/test_avg_pool.py \
  -m "not rag and not dataset" -p no:cacheprovider -q --no-header --tb=short