# COVERAGE.md — PyG (torch_geometric 2.8.1) → Mars HTHPCC 覆盖率

移植形态：零源码语义改动（上游纯 Python 树原样），覆盖率反映 **mars 环境下的功能
支持面**，而非代码改动面。数据生成方式：真机 introspection（`mars/tests/api_coverage.py`）
+ 核心算子真卡对拍（`mars/tests/verify_gnn_ops.py`）+ 上游测试子集
（`mars/scripts/run_pytest_subset.sh`）。机器可读数据：
[mars/reports/data/api_coverage.{json,csv}](mars/reports/data/)。

## ① 算子覆盖率（GNN 层/算子 vs 上游全集）

上游算子面（2.8.1 静态导出计数）：

| 算子族 | 上游全集 | 存在且可导入 | 真卡/参考验证 | 验证率 |
|---|---|---|---|---|
| conv 层（`torch_geometric.nn.conv`） | 67 导出（含 MessagePassing/SimpleConv 基类 → 65 具体层） | 67/67（100%） | 6/65 具体层 + MessagePassing 基类 | 9.2% |
| 聚合（`torch_geometric.nn.aggr`） | 27 | 27/27（100%） | 5/27（Sum/Mean/Max/Min/Multi） | 18.5% |
| 池化（`torch_geometric.nn.pool`） | 31 | 31/31（100%） | 3/31（avg_pool 族，上游测试） | 9.7% |
| 模型（`torch_geometric.nn.models`） | 45 导出 | 45/45（100%） | 组合经 conv 层覆盖 | — |
| scatter 聚合原语（`torch_geometric.utils.scatter`） | sum/mean/max/min/mul | 5/5 | 5/5（vs 原生 torch 参考） | 100% |

**验证口径**（两层）：
- **独立参考对拍**（`verify_gnn_ops.py`，GPU+CPU 双轨 12/12）：GCNConv、GATConv(h=2)、
  SAGEConv、GraphConv、MessagePassing（自定义 message）、scatter×5、aggr×5、
  to_dense_batch——前向 vs 独立纯 PyTorch 参考（≤9.5e-07）+ 反向 GPU-vs-CPU 梯度
  对拍（≤1.2e-05）。
- **上游测试子集**（pytest，179 passed）：GCNConv、GATConv、SAGEConv、GraphConv、
  EdgeConv、GINConv、MessagePassing、aggr basic、Data/Batch、DataLoader、
  scatter/coalesce/degree/softmax、AvgPool。

**未逐项验证的 conv 层**（58/65）：纯 PyTorch 实现、与已验证层共享同一
MessagePassing/scatter 基座（该基座已双轨验证），但各层专有数学（如 ChebConv 的
Chebyshev 递推、PNA 的多聚合器组合）未独立对拍——列为 tier2（可导入、未独立验证），
明细见 [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)。

## ② API 覆盖率（支持率 %）

真机 introspection（安装态 `torch_geometric` 2.8.1，公开命名空间遍历，
`__module__` 归属 torch_geometric 的类/函数）：

| 指标 | 数值 | 占比 |
|---|---|---|
| 公开 API 总数 | **736** | 100% |
| tier1：本移植独立功能验证（真卡/参考/上游测试） | 31 | 4.2% |
| tier2：可导入、纯 PyTorch 路径、未独立验证 | 594 | 80.7% |
| tier3：受限（可选依赖缺失等，逐项原因见 ③） | 111 | 15.1% |
| **面支持率 =（tier1+tier2）/总数** | **625/736** | **84.9%** |

按子域分布（tier1/tier2/tier3）见
[mars/reports/api-coverage.md](mars/reports/api-coverage.md) 与机器可读
`mars/reports/data/api_coverage.{json,csv}`（逐 API 一行：名称/类型/定义模块/层级/原因）。

## ③ 不支持/受限清单（逐项原因 + 替代路径）

| 项 | 数量 | 原因（具体） | 替代路径 |
|---|---|---|---|
| `torch_geometric.graphgym.*` | 78 API | 可选依赖未装：pytorch-lightning/yacs（graphgym extra）；导入期 UserWarning 明示 | 离线 wheelhouse 补 pytorch-lightning+yacs 后 `pip install torch_geometric[graphgym]` |
| `torch_geometric.explain.*` | 18 API | 可选依赖未装：captum（explain extra，上游 pin captum<0.7.0） | 同上，补 captum |
| `torch_geometric.llm.*` | 15 API | 可选依赖未装：transformers/vllm 生态（llm extra） | 补 transformers 等（体量大，按需） |
| `torch.compile`/Inductor 编译路径 | （非 API 计数项） | venv 未装 triton：`torch._inductor.exc.TritonMissing`（上游 test_compile_multi_aggr_sage_conv 实证）；eager 路径全功能 | 装 hcTriton（triton-mars 兄弟仓产物）后复测编译路径 |
| 数据集自动下载（各 Dataset `.download()`） | （运行期能力） | air-gapped 无外网（环境约束，非代码缺口） | 预置 raw 数据离线 process（Cora/CiteSeer 已验证）或合成数据集 FakeDataset/StochasticBlockModel（已验证） |
| `CuGraphSAGEConv`/`CuGraphGATConv` | 2 层 | 需 cuGraph 运行时（未安装）；导入面存在、运行不可用 | 如需 cuGraph 系层，走 cuGraph-mars 移植线 |
| torch_scatter/torch_sparse/torch_spline_conv 加速 | （可选扩展） | PyG 2.4+ 核心不依赖（原生 scatter 已验证 ≤4.8e-07）；本移植有意不提供（无 CUDA 扩展面） | 无需替代（原生路径即上游推荐路径）；如未来需要= cu-bridge 移植课题 |
| 分布式/多卡（torch.distributed/HCCL） | （能力面） | 未在本移植验证范围（单卡算子/层/数据栈） | 后续按 HCCL 口径专项验证 |

**定性结论**：PyG 核心（数据抽象/消息传递/核心 conv 层/聚合/scatter/离线数据集路径）
在 mars torch 上功能完整、数值正确（双轨对拍）；受限面全部为**可选依赖/环境约束**，
无 mars torch 算子缺口、无编译器缺口导致的代码级不支持。