#!/bin/bash
# setup_venv_pyg.sh — PyG (torch_geometric 2.8.1) → Mars HTHPCC 真机离线环境搭建
# 用法: bash mars/scripts/setup_venv_pyg.sh [wheelhouse_dir]
#   前置: 源码树解包于 $HOME/pyg-mars-work/src（或传参指定 wheelhouse）；
#         mars torch wheel 位于 $HOME/mars-build/（pytorch-mars 产物）。
# 产物: 隔离 venv $HOME/venv-pyg + $HOME/pyg-mars-work/dist/ 纯 Python wheel。
# 纪律: CPU 密集步骤 taskset 限核；严禁改动其他项目 venv。
set -euo pipefail

export HPCC_PATH=/opt/hpcc          # 必需：mars torch USE_HPCC 门控（AGENTS.md §5.1）
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
WORK="$HOME/pyg-mars-work"
VENV="$HOME/venv-pyg"
PY=/opt/conda/bin/python3.12
WHL="${1:-$WORK/wheelhouse}"
TORCH_WHL=$(ls "$HOME"/mars-build/torch-2.13.1+torch2.13.1.hpcc*.whl 2>/dev/null | head -1)
[ -n "$TORCH_WHL" ] || { echo "FATAL: mars torch wheel not found under \$HOME/mars-build" >&2; exit 1; }

echo "=== [1/6] unpack sources ==="
cd "$WORK"
mkdir -p src dist
tar xzf pyg-src-2.8.1.tar.gz -C src 2>/dev/null || echo "(src tarball absent — use existing src/)"
echo "wheelhouse files: $(ls "$WHL" | wc -l)"

echo "=== [2/6] create venv ==="
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python" --version

PIP="$VENV/bin/pip"
echo "=== [3/6] install mars torch + deps (offline) ==="
taskset -c 0-7 nice -n 10 "$PIP" install --no-index --find-links="$WHL" \
  "$TORCH_WHL" \
  numpy==1.26.4 scipy==1.13.1 networkx aiohttp fsspec jinja2 \
  "psutil>=5.8.0" pyparsing requests tqdm xxhash \
  pytest flit_core "setuptools>=77.0.3" "filelock" \
  "typing-extensions>=4.10.0" "sympy>=1.13.3" "scikit-learn==1.5.2"

echo "=== [4/6] build torch_geometric wheel (pure python, flit, offline) ==="
cd "$WORK/src"
taskset -c 0-7 nice -n 10 "$PIP" wheel --no-deps --no-build-isolation -w "$WORK/dist" .
ls -la "$WORK/dist"

echo "=== [5/6] install torch_geometric wheel ==="
taskset -c 0-7 nice -n 10 "$PIP" install --no-index --no-deps \
  "$WORK"/dist/torch_geometric-2.8.1-py3-none-any.whl

echo "=== [6/6] smoke test ==="
export LD_PRELOAD=/opt/hpcc/lib64/libruntime_cu.so:/opt/hpcc/lib64/libhpcc_mathlib_host.so
"$VENV/bin/python" - <<'EOF'
import torch
import torch_geometric
print("torch:", torch.__version__)
print("torch_geometric:", torch_geometric.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    x = torch.randn(4, 4, device="cuda")
    print("cuda matmul ok:", (x @ x).shape, x.device)
from torch_geometric.data import Data
d = Data(x=torch.randn(5, 3), edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]))
print("Data ok:", d)
EOF
echo "=== SETUP DONE ==="