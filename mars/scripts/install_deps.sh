#!/bin/bash
# install_deps.sh — PyG (pyg-mars) 依赖离线感知安装
# 用法: bash mars/scripts/install_deps.sh [wheelhouse_dir]
#   wheelhouse_dir 在位（含 *.whl）→ 全离线安装（--no-index --find-links）
#   不在位 → 回退在线 pip（仅开发机；真机 air-gapped 必须走 wheelhouse）
# 前提: 当前已 activate 目标 venv（隔离 venv，严禁复用其他项目 venv）
set -euo pipefail

WHL="${1:-$(dirname "$0")/../wheelhouse}"
REQ="$(dirname "$0")/../requirements.txt"

# mars torch wheel 单独定位（本地段文件名特殊）
TORCH_WHL=""
for d in "$WHL" "$(dirname "$0")/../.." ; do
  if [ -d "$d" ]; then
    f=$(ls "$d"/torch-2.13.1+torch2.13.1.hpcc*.whl 2>/dev/null | head -1 || true)
    [ -n "$f" ] && TORCH_WHL="$f" && break
  fi
done

if [ -n "$TORCH_WHL" ]; then
  echo "== offline mode: mars torch wheel = $TORCH_WHL =="
  pip install --no-index --find-links="$WHL" "$TORCH_WHL"
  # 其余依赖（requirements.txt 中除 torch 行）
  grep -v '^torch==' "$REQ" | grep -v '^#' | grep -v '^$' > /tmp/pyg-req-notorch.txt
  pip install --no-index --find-links="$WHL" -r /tmp/pyg-req-notorch.txt
  rm -f /tmp/pyg-req-notorch.txt
else
  echo "== torch wheel not found in wheelhouse; install torch first (mars torch), then deps =="
  grep -v '^torch==' "$REQ" | grep -v '^#' | grep -v '^$' > /tmp/pyg-req-notorch.txt
  if [ -d "$WHL" ] && ls "$WHL"/*.whl >/dev/null 2>&1; then
    pip install --no-index --find-links="$WHL" -r /tmp/pyg-req-notorch.txt
  else
    echo "== fallback: online pip (dev machines only) =="
    pip install -r /tmp/pyg-req-notorch.txt
  fi
  rm -f /tmp/pyg-req-notorch.txt
fi

python - <<'EOF'
import torch, torch_geometric  # noqa: F401  (torch_geometric 需 wheel 已装；仅验证 torch 导入链)
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
EOF
echo "== install_deps done =="