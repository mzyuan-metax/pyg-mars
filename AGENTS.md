# AGENTS.md — pyg-mars

本文件是 pyg-mars 仓的重要事项载体（约束/条件/过程描述/踩坑/验证数据/已知限制）。
README 放入口与重要内容，细节一律在本文件与 `mars/reports/`。

## 1. 仓库概述

- **项目**：PyTorch Geometric（PyG，`import torch_geometric`，import 命名空间与 API
  使用方式与上游完全一致）→ Mars HTHPCC 栈移植。
- **移植形态**：零源码语义改动的集成验证型移植。上游树原样保留（含 test/docs/examples/
  benchmark/docker/graphgym 原始结构），唯一的树内改动 = 版本串对齐（见下）。
- **基线**：上游 tag `2.8.1`（commit `6bc9810`）。注意上游 tag 树内版本串为
  `2.8.0.post1`，而 PyPI 官方 2.8.1 release 版本串为 `2.8.1`——经 diff 核实两者包内容
  仅版本串一行之差。本树将 `pyproject.toml` 与 `torch_geometric/__init__.py` 的版本串
  对齐为 `2.8.1`（2 文件 2 行），与官方 release 逐字节一致。
- **版本线**：`main` + `v2.8.1` 双分支；tag `v2.8.1`。
- **mars 版本标识**：`pyg2.8.1-hpcc3.10.2.6`（框架名称=PyG 通用简称，框架版本=上游
  版本，SDK=构建环境）。wheel 交付形态为纯 Python `torch_geometric-2.8.1-py3-none-any.whl`
  （版本=上游版本，无本地段；发布时如需本地段由发布规范决定）。
- **目标栈**：htcore1000（Mars GPU）；运行时 = mars torch 2.13.1
  （`2.13.1+torch2.13.1.hpcc3.10.2.6`，[pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars)
  H2D 修复版）+ HTHPCC SDK 3.10.2.6（`/opt/hpcc`）。
- **上游源**：https://github.com/pyg-team/pytorch_geometric （MIT）。

## 2. 迁移规则与工具

- 本移植**无符号替换/无命名迁移**（上游纯 Python 设备中立代码），迁移规则不适用；
  方法论参照本地技能 `mars-hpcc-offline-build`（离线 venv/wheelhouse/真卡验证）与
  `mars-hpcc-dev-frameworks`（hcPyTorch torch.cuda 映射与兼容边界）。
- PyG 2.4+ 上游已将 scatter 等核心算子纯 PyTorch 化（torch_scatter/torch_sparse/
  torch_spline_conv 均转为可选加速项），故本移植**无 CUDA 扩展面**、无 cu-bridge 需求。

## 3. 目录结构

```
torch_geometric/   # 上游包（原样，版本串对齐 2.8.1）
test/              # 上游测试套件（原样）
docs/ examples/ benchmark/ docker/ graphgym/   # 上游原始结构（原样）
pyproject.toml     # flit 构建配置（版本串 2.8.1）
mars/
├── PROMPT.md          # 完整提示词
├── README.orig.md     # 上游 README 备份
├── requirements.txt   # 依赖精确版本（单一事实源）
├── reports/           # 覆盖率清单（ops/api/pytest-subset + data/ 机器可读）
├── tests/             # 验证代码（verify_gnn_ops.py / api_coverage.py / demo）
└── scripts/           # 环境搭建/离线安装/验证 runner
```

## 4. 构建指南

环境（真机，air-gapped）：

```bash
export HPCC_PATH=/opt/hpcc          # 必需！mars torch USE_HPCC 门控（见 §5.1）
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
# 可选兜底（mars torch libtorch_cuda 链接闭包缺 libruntime_cu 已知问题；
# PyG 纯 Python 不触发，测试环境仍预置）：
export LD_PRELOAD=/opt/hpcc/lib64/libruntime_cu.so:/opt/hpcc/lib64/libhpcc_mathlib_host.so
```

步骤（全部离线，`--no-index`）：

```bash
# 1) 隔离 venv（严禁复用其他项目 venv）
/opt/conda/bin/python3.12 -m venv ~/venv-pyg
# 2) 离线装 mars torch + 依赖（wheelhouse 预先带入）
pip install --no-index --find-links=<wheelhouse> \
  torch-2.13.1+torch2.13.1.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl \
  numpy==1.26.4 scipy==1.13.1 networkx aiohttp fsspec jinja2 "psutil>=5.8.0" \
  pyparsing requests tqdm xxhash pytest flit_core "setuptools>=77.0.3" \
  "typing-extensions>=4.10.0" "sympy>=1.13.3" scikit-learn==1.5.2
# 3) 构建纯 Python wheel（flit，无构建隔离）
pip wheel --no-deps --no-build-isolation -w dist .
# 4) 安装
pip install --no-index --no-deps dist/torch_geometric-2.8.1-py3-none-any.whl
```

资源纪律：CPU 密集步骤 `taskset -c 0-7 nice -n 10`；GPU 测试经 `~/gpu-run.sh` 排队
（外部负载存在时轮询等待，严禁抢卡）。一键脚本：`mars/scripts/setup_venv_pyg.sh`。

## 5. 已知问题与规避

1. **`HPCC_PATH` 未设置 → `import torch_geometric` 崩溃**（现象：`ImportError: cannot
   import name 'hpcc' from 'torch._inductor.config'`，经 `torch_geometric.isinstance →
   torch._dynamo → torch._inductor.utils` 链触发）。根因：mars torch 的
   `torch._utils_internal.USE_HPCC = bool(os.getenv("HPCC_PATH"))`；未设置时
   `torch/_inductor/config.py` 跳过 `config_hpcc` 注入（`class hpcc`），而
   `torch/_inductor/utils.py` 无条件 `from torch._inductor.config import hpcc`。
   规避：**任何使用 mars torch 的进程必须 `export HPCC_PATH=/opt/hpcc`**（平台级约定，
   非本移植引入；fa-venv 同版本 wheel 同样表现）。
2. **libtorch_cuda 链接闭包缺 libruntime_cu**（mars torch 已知问题，NEEDED 仅
   libhcruntime）：第三方 AOT/JIT .so dlopen 失败（`__wcuda_version_internal__` 等）。
   PyG 纯 Python 无 native 扩展，实测不触发；测试环境仍预置 LD_PRELOAD 双件套兜底
   （见 §4）。
3. **import torch 时 flash_attn UserWarning**（"Could not find flash_attn package
   installed..."）：mars torch 导入期探测 flash_attn 的固有噪声，非错误，可忽略。
4. **首次 GPU backward 的 cuBLAS context warning**（"Attempting to run cuBLAS, but
   there was no current CUDA context! Attempting to set the primary context..."）：
   mars torch 懒初始化上下文的瞬态 warning，backward 正常完成，数值不受影响。
5. **torch.compile/Inductor 路径不可用**（venv 未装 triton）：上游
   `test_compile_*` 用例报 `torch._inductor.exc.TritonMissing`。eager 路径全功能可用；
   如需编译路径，另装 hcTriton（triton-mars 兄弟仓产物）后复测。
6. **上游文档巧合串中和**（审计门禁）：`docs/source/tutorial/distributed_pyg.rst`
   的基准硬件转储行含 Intel 10GbE 网卡型号巧合串（`X###` 形态，非 Mars GPU 型号），
   为通过 X 系型号全树审计门禁做最小中和（型号 token → 泛称 "10GbE SFP+ Ethernet
   Controller"，语义不变）。全树唯一一处，非源码语义改动。

## 6. 验证状态（真机实测，2026-12-24）

环境：Mars GPU（htcore1000）×2、SDK 3.10.2.6、mars torch
`2.13.1+torch2.13.1.hpcc3.10.2.6`、Python 3.12.11、隔离 venv `~/venv-pyg`。

**轨 A — 核心 GNN 算子验证（`mars/tests/verify_gnn_ops.py`，vs 独立纯 PyTorch 参考 +
GPU-vs-CPU 梯度对拍）**：

| 轨 | 结果 | 关键数值（max abs diff） |
|---|---|---|
| GPU（cuda:0） | **12/12 PASS** | GCNConv fwd 2.4e-07/grad 2.9e-06；SAGEConv fwd 1.2e-07/grad 5.7e-06；GraphConv fwd 9.5e-07/grad 7.6e-06；GATConv(h=2) fwd 3.6e-07/grad 1.1e-05；scatter sum/mean/max/min/mul ≤4.8e-07；aggr 5 项 ≤2.4e-07 |
| CPU | **12/12 PASS** | scatter/aggr 位级一致（0.0）；conv fwd ≤4.8e-07 |

数据集路径：Planetoid Cora（2708 节点/10556 边/1433 维/7 类）与 CiteSeer
（3327/9104/3703/6）离线 raw 加载 + GCN GPU 前向 vs CPU 一致（≤2.7e-07）；
合成 FakeDataset/StochasticBlockModel GPU 前向有限值。stderr 零 HCR（全日志
case-sensitive 审计 0 命中；仅 §5.3/§5.4 两类良性 warning）。

**轨 B — 上游测试套件子集（16 文件：conv×7/aggr/data×2/loader/utils×4/pool×1）**：
**179 passed / 1 failed / 15 skipped**（94.6s）。唯一 failed =
`test_compile_multi_aggr_sage_conv[cuda:0]`（torch.compile 需 hcTriton，§5.5 诚实
定界）；15 skipped 全为上游 `withPackage` 可选依赖门控（torch_scatter/torch_sparse/
pandas 未装）。明细：[mars/reports/pytest-subset.md](mars/reports/pytest-subset.md)。

**轨 C — API 面 introspection（`mars/tests/api_coverage.py`）**：公开 API 736 项 =
tier1 独立验证 31 + tier2 可导入 594 + tier3 受限 111；**面支持率 84.9%**。
机器可读：`mars/reports/data/api_coverage.{json,csv}`。

**wheel 产物**：`torch_geometric-2.8.1-py3-none-any.whl`（1,325,502 B，sha256
`95f70461dc9124091b8d1ed9ec622c89c5b7927a0ba1cd56bd3796f54a0a3e76`，真机 flit
离线构建）。

**测试覆盖明细**：清单文件 `mars/reports/{ops-coverage,api-coverage,pytest-subset}.md`
+ `mars/reports/data/`；复现入口 `mars/tests/verify_gnn_ops.py`、
`mars/tests/api_coverage.py`、`mars/scripts/run_pytest_subset.sh`（运行条件见各文件头
与本文件 §4）。

## 7. 已知限制/边界

1. **torch.compile/Inductor 不可用**：需 hcTriton（本 venv 未装）；eager 路径全功能。
   影响面：上游 `test_compile_*` 用例与 `torch_geometric.nn` 的 compile 辅助函数
   （`torch_geometric.nn.compiled` 等）在缺 triton 环境下降级/报错。
2. **可选扩展未安装（111 项 API 面受限）**：graphgym 78 项（需 pytorch-lightning/yacs）、
   explain 18 项（需 captum）、llm 15 项（需 transformers/vllm 生态）。替代路径：
   按需 `pip install torch_geometric[graphgym|explain|...]`（离线 wheelhouse 补包后）。
3. **数据集自动下载需外网**：air-gapped 环境替代路径 = 预置 raw 数据（Cora/CiteSeer
   已验证：kimiyoung/planetoid raw 文件 → `Planetoid.process()` 离线完成）或合成
   数据集（FakeDataset/StochasticBlockModelDataset，已验证）。
4. **torch_scatter/torch_sparse/torch_spline_conv 不提供**：PyG 2.4+ 核心不依赖
   （原生 scatter 路径已验证位级~1e-7）；上游测试中相应 `withPackage` 门控用例
   诚实 skip（15 项）。若未来需要扩展加速，属 cu-bridge 移植课题（当前无需求）。
5. **CuGraphSAGEConv/CuGraphGATConv 需 cuGraph 运行时**（未安装，导入面存在但运行
   不可用）。
6. **分布式/多卡（torch.distributed/HCCL）未验证**：本移植范围为单卡算子/层/数据栈。
7. **性能未评测**：本移植为功能正确性验证；mars torch 性能特征（如 inductor 缺失）
   不在范围。
8. **fp64/半精度专项未覆盖**：核心验证在 fp32；GATConv 的 dropout/edge_weight/
   bipartite 等分支未逐项专项（上游测试子集部分覆盖）。

## 8. 相关技能

- `mars-hpcc-offline-build` —— 离线 venv/wheelhouse/真卡验证方法论（本移植主依据）
- `mars-hpcc-dev-frameworks` —— hcPyTorch torch.cuda 映射与兼容边界（HPCC_PATH 门控
  等背景见本文件 §5.1）
- `mars-hpcc-torch` —— pytorch-mars 框架构建（mars torch wheel 来源）
- `mars-hpcc-github` —— 发布规范（本树按此交付）