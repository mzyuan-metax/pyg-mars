# PROMPT.md — PyG (torch_geometric) → Mars HTHPCC 部署验证提示词

> 本文件是结构化提示词文档（非"技能"）。README「提示词」节为精简入口，本文件为
> 完整版与约束。适用对象：在 Mars HTHPCC 真机环境部署/验证/迭代 pyg-mars 的 AI agent。

## 0. 环境前提（硬约束）

- 真机：Mars GPU 节点，HTHPCC SDK 已装于 `/opt/hpcc`，air-gapped（无 pip 外网源）。
- Python：`/opt/conda/bin/python3.12`（3.12.x）。
- mars torch：`2.13.1+torch2.13.1.hpcc3.10.2.6`（pytorch-mars 产物 wheel）。
- 隔离 venv：`~/venv-pyg`（**严禁复用/改动其他项目 venv**）。
- **`HPCC_PATH=/opt/hpcc` 必须导出**——mars torch 的 `USE_HPCC` 门控；缺失时
  `torch._dynamo` 导入链断裂，`import torch_geometric` 直接失败
  （`ImportError: cannot import name 'hpcc' from 'torch._inductor.config'`）。
- `LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib`。
- 可选兜底 `LD_PRELOAD=/opt/hpcc/lib64/libruntime_cu.so:/opt/hpcc/lib64/libhpcc_mathlib_host.so`
  （mars torch libtorch_cuda 链接闭包缺 libruntime_cu 的已知规避；PyG 纯 Python
  实测不触发，保留兜底）。

## 1. 部署（离线）

```bash
# wheelhouse 预带入（cp312 纯 Python+binary wheel 37 件 + mars torch wheel）
/opt/conda/bin/python3.12 -m venv ~/venv-pyg
source ~/venv-pyg/bin/activate
pip install --no-index --find-links=<wheelhouse> \
  torch-2.13.1+torch2.13.1.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl \
  numpy==1.26.4 scipy==1.13.1 networkx aiohttp fsspec jinja2 "psutil>=5.8.0" \
  pyparsing requests tqdm xxhash pytest flit_core "setuptools>=77.0.3" \
  "typing-extensions>=4.10.0" "sympy>=1.13.3" scikit-learn==1.5.2
# 构建+安装 PyG 纯 Python wheel
cd <源码树>
pip wheel --no-deps --no-build-isolation -w dist .
pip install --no-index --no-deps dist/torch_geometric-2.8.1-py3-none-any.whl
```

一键脚本：`mars/scripts/setup_venv_pyg.sh`（含解包/venv/安装/构建/冒烟全流程）。

## 2. 验证门禁（按序，失败即止）

1. **冒烟**：`import torch, torch_geometric`；`torch.cuda.is_available()` 为 True；
   `Data` 构建正常。stderr 仅允许两类良性 warning（flash_attn 探测、cuBLAS context
   瞬态），**零 HCR**（case-sensitive 审计）。
2. **核心算子**：`python mars/tests/verify_gnn_ops.py --device cuda --root <datasets>`
   ——12/12 PASS 门禁（Data/Batch/DataLoader、scatter×5、aggr×5、GCN/GAT/SAGE/
   GraphConv 前向+反向 vs 独立参考、to_dense_batch、Planetoid Cora/CiteSeer 离线、
   合成数据集）。CPU 轨：`--device cpu` 同门禁。
3. **上游测试子集**：`bash mars/scripts/run_pytest_subset.sh`——基线
   179 passed / 1 failed（torch.compile 需 hcTriton，已知定界）/ 15 skipped
   （上游 withPackage 可选依赖门控）。
4. **API 面**：`python mars/tests/api_coverage.py --outdir <dir>`——与基线
   736/31/594/111（支持率 84.9%）对拍，偏差需逐项解释。

## 3. 资源纪律（共享机强制）

- CPU 密集：`taskset -c 0-7 nice -n 10`。
- GPU：测试前 `ht-smi` 查空闲；外部负载存在 → 60s 轮询排队，**严禁抢卡**；
  一律经 `~/gpu-run.sh -g 1 -t <秒>`；测试毕按 PID 精确释放，复核
  `no process found`；**禁 pkill -f**。
- 长任务：`nohup setsid ... &` detached + 独立轮询；驱动侧单次命令 <280s。

## 4. 已知边界（勿重复踩）

- torch.compile/Inductor 路径需 hcTriton（未装即 `TritonMissing`）；eager 全功能。
- 数据集 `.download()` 需外网；离线走预置 raw（kimiyoung/planetoid 文件 →
  `Planetoid.process()`）或合成（FakeDataset/StochasticBlockModelDataset）。
- torch_scatter/torch_sparse 为可选加速项（PyG 2.4+ 不依赖）；上游测试相应
  用例 skip 属正常。
- graphgym/explain/llm 子包需可选依赖（yacs+pytorch-lightning / captum /
  transformers），未装时导入面存在但运行受限。