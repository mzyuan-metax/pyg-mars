# pyg-mars

[English](README.md)

## 1. 概述

1. **上游项目**：PyTorch Geometric（PyG）是主流图神经网络（GNN）库，提供图数据抽象
   （`Data`/`Batch`）、消息传递神经网络层（GCN、GAT、GraphSAGE 等 65+ 种卷积层）、
   聚合/池化算子、数据集接口与训练工具链。
2. **本仓库**：PyG 2.8.1 向 Mars HTHPCC 平台的移植——零源码语义改动的集成验证型
   移植。PyG 核心为纯 Python + PyTorch 实现，且 2.4 起上游已将 scatter 聚合等核心
   算子纯 PyTorch 化（不再依赖 torch_scatter/torch_sparse CUDA 扩展），因此本移植
   无需任何 CUDA 扩展编译，核心路径直接运行于 mars torch 的 `torch.cuda` 映射之上。
3. **API 兼容**：上游 `import torch_geometric` 命名空间与 API 使用方式完全一致。

> 上游源：[pyg-team/pytorch_geometric](https://github.com/pyg-team/pytorch_geometric)（MIT）。

### 版本

| 分支 | 上游版本 | 特性要点 |
|---|---|---|
| `main`（默认） | 2.8.1 | 当前版本线：完整 GNN 层/聚合/池化/数据集栈，纯 PyTorch scatter 路径 |
| `2.8.1` | 2.8.1 | 与上游 2.8.1 release 对齐的发布分支（tag `v2.8.1`） |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本，
> README 全文不出现 SDK 版本号。

## 2. 特性

**支持**：

1. 图数据抽象与批处理：`Data`/`HeteroData`/`Batch`/`DataLoader`（真卡验证构建、
   偏移、批处理正确性）
2. 消息传递核心：`MessagePassing` 基类 + scatter 聚合（sum/mean/max/min/mul，
   纯 PyTorch 原生路径，vs 原生 torch 参考位级~1e-7 一致）
3. 核心 GNN 层（真卡前向+反向 vs 独立参考实现）：`GCNConv`、`GATConv`、
   `SAGEConv`、`GraphConv`、`EdgeConv`、`GINConv`
4. 聚合算子：`SumAggregation`/`MeanAggregation`/`MaxAggregation`/
   `MinAggregation`/`MultiAggregation` 等
5. 池化层：`avg_pool` 族（上游测试子集验证）
6. 数据集：离线预置 raw 数据的 `Planetoid`（Cora/CiteSeer 真卡验证）、合成数据集
   `FakeDataset`/`StochasticBlockModelDataset`
7. 全部 67 个 conv 导出、27 个聚合、31 个池化、45 个模型 API 面存在且可导入
   （纯 Python，上游原样）
8. 纯 Python wheel 打包（`py3-none-any`，版本=上游版本）

**不支持 / 已知限制**：

1. `torch.compile`/Inductor 编译路径：需 hcTriton（验证环境 venv 未装 triton；
   eager 路径全功能可用）
2. 可选扩展依赖未安装：graphgym（pytorch-lightning/yacs）、explain（captum）、
   llm（transformers 生态）、benchmark（matplotlib/wandb）、rag——共 111 个 API 面
   标记为受限（原因与替代路径见 [COVERAGE.md](COVERAGE.md)）
3. 数据集自动下载（`download()`）需外网：离线环境用预置 raw 数据或合成数据集
   （已验证两条路径）
4. `CuGraphSAGEConv`/`CuGraphGATConv` 需 cuGraph 运行时（未安装）
5. 分布式（`torch.distributed`/HCCL 多卡）未在本移植验证范围
6. torch_scatter/torch_sparse/torch_spline_conv CUDA 扩展：PyG 2.4+ 核心不再依赖，
   本移植不提供（上游测试中相应 `withPackage` 门控用例诚实 skip）

## 3. 功能

1. 图神经网络训练/推理全栈：数据加载 → 批处理 → 消息传递层 → 聚合/池化 →
   损失/指标
2. 离线真卡工作流：隔离 venv + 离线 wheelhouse 安装 + Mars GPU 数值验证
3. 合成图与预置数据集两条离线数据路径（无需外网）

**测试覆盖**（项目有什么测什么）：

| 覆盖类别 | 结论 | 清单 |
|---|---|---|
| 算子 | 核心 12/12 组验证通过（GPU + CPU 双轨）；conv 层存在 67/67，独立验证 6/65 具体层 + MessagePassing 基类 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 625/736，支持率 84.9%（tier1 独立验证 31 + tier2 可导入 594；tier3 受限 111 逐项原因见清单） | [api-coverage.md](mars/reports/api-coverage.md) |

> 上游测试套件子集：179 passed / 1 failed（torch.compile 需 hcTriton，诚实定界）/
> 15 skipped（上游 `withPackage` 可选依赖门控），明细见
> [pytest-subset.md](mars/reports/pytest-subset.md)。不支持项与原因逐项见
> [COVERAGE.md](COVERAGE.md) 与 mars/reports/ 清单。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境部署并验证 PyG（torch_geometric），按序执行、每步报告结果、失败即止：
1. 创建隔离 venv（Python 3.12），离线安装 mars torch 与 PyG 依赖 wheelhouse（--no-index）；
2. 构建并安装 torch_geometric 纯 Python wheel（flit，--no-build-isolation）；
3. 设置 HPCC_PATH 后冒烟：import torch/torch_geometric、torch.cuda.is_available()；
4. 运行 mars/tests/verify_gnn_ops.py（GPU 轨）：Data/Batch、scatter、GCN/GAT/SAGE/GraphConv
   前向+反向 vs 独立参考、Cora/CiteSeer 离线数据集，要求全 PASS 且 stderr 零 HCR；
5. 运行上游测试子集 mars/scripts/run_pytest_subset.sh，记录 passed/failed/skipped。
```

## 5. 编译

PyG 核心为纯 Python，无编译步骤；wheel 构建（先决：Python 3.12 venv + `flit_core`）：

```bash
pip wheel --no-deps --no-build-isolation -w dist .
# 产物：dist/torch_geometric-2.8.1-py3-none-any.whl
```

依赖与环境要求统一见下方 Requirements 节；离线安装脚本见
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 6. 验证

```bash
# 核心 GNN 算子验证（GPU 轨；CPU 轨换 --device cpu）
python mars/tests/verify_gnn_ops.py --device cuda --root <datasets_root>
# 上游测试套件子集（16 个测试文件，conv/aggr/data/loader/utils/pool）
bash mars/scripts/run_pytest_subset.sh
```

测试条件：Mars GPU、HTHPCC SDK 与 mars torch 就绪、`HPCC_PATH` 环境变量已设置
（mars torch 的必需门槛，见 [AGENTS.md](AGENTS.md) §5）；数据集验证需预置 Planetoid
raw 数据或使用合成数据集。逐项结果与数值见 [AGENTS.md](AGENTS.md) §6 与 mars/reports/。

## 7. 运行（Demo）

离线 Cora 图 + GCN 前向/单步训练 Demo（数据集 raw 文件预置后无需外网）：

```bash
python mars/tests/demo_cora_gcn.py --root <datasets_root> --device cuda
```

Demo 内容：`Planetoid('Cora')` 加载（2708 节点/1433 维特征）→ `GCNConv` 真卡前向
→ 反向传播单步参数更新 → 与 CPU 参考对拍。完整算子验证见
[verify_gnn_ops.py](mars/tests/verify_gnn_ops.py)；GPU/CPU 性能基线见
[mars/PERF.md](mars/PERF.md)。

## 8. Requirements

1. **硬件**：Mars GPU
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6；Python ≥ 3.10（验证基线 3.12）
3. **关键依赖**（完整精确版本见依赖文件）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars) | torch 2.13.1 | mars torch（hcPyTorch，`torch.cuda` 映射） |
| numpy | 1.26.4 | 数值基础 |
| scipy | 1.13.1 | 数据集 raw 解析等 |
| networkx | >= 2.5.1 | torch 依赖 + 图算法 |
| aiohttp / fsspec / jinja2 / requests / tqdm / psutil / pyparsing / xxhash | 见 requirements | PyG 核心依赖 |
| pytest | 9.2.0 | 测试子集 |
| scikit-learn | 1.5.2 | 合成数据集（SBM）依赖 |

依赖文件：[mars/requirements.txt](mars/requirements.txt)；离线感知安装脚本
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（真机无 pip 源时走
`--no-index --find-links <wheelhouse>`）。

## 9. Release 情况

1. tag：`v2.8.1`（与上游同名）；发布分支 `main` + `2.8.1`
2. 预编译 wheel：`torch_geometric-2.8.1-py3-none-any.whl`（纯 Python，
   版本=上游版本），作为 Release 附件发布
3. Releases 页：<https://github.com/mzyuan-metax/pyg-mars/releases>
4. 许可：MIT（见 [LICENSE](LICENSE)）；学术引用见上游
   [CITATION.cff](CITATION.cff) 与 CHANGELOG

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.