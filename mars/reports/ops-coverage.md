# ops-coverage.md — GNN 算子/层覆盖率清单

基线：torch_geometric 2.8.1（上游 tag 2.8.1 / commit 6bc9810）。
验证环境：Mars GPU（htcore1000）+ mars torch 2.13.1 + Python 3.12（隔离 venv）。
验证方法：
- **独立参考对拍**：`mars/tests/verify_gnn_ops.py`（GPU/CPU 双轨）——前向 vs
  独立纯 PyTorch 参考实现（index_add_/scatter 基元，不用 PyG 内部算子），
  反向 vs 同种子 GPU-vs-CPU 参数梯度对拍。
- **上游测试子集**：`mars/scripts/run_pytest_subset.sh`（pytest，16 文件）。

覆盖率 = 验证通过数 /（验证通过 + 验证未通过）；"存在未验证"单列（纯 Python
上游原样代码，可导入但本移植未独立对拍）。

## 1. 核心消息传递栈（独立参考对拍，GPU 12/12 + CPU 12/12 全 PASS）

| 算子/层 | 验证方式 | GPU max diff | CPU max diff | 状态 |
|---|---|---|---|---|
| `Data`/`Batch` 构建+偏移 | 结构断言（num_nodes/edge 偏移/batch 向量） | — | — | ✅ |
| `DataLoader` 批处理 | 结构断言 | — | — | ✅ |
| `utils.scatter` sum | vs `index_add_` | 4.8e-07 | 0.0 | ✅ |
| `utils.scatter` mean | vs sum/count | 6.0e-08 | 0.0 | ✅ |
| `utils.scatter` max | vs `scatter_reduce_ amax` | 0.0 | 0.0 | ✅ |
| `utils.scatter` min | vs `scatter_reduce_ amin` | 0.0 | 0.0 | ✅ |
| `utils.scatter` mul | vs 分段乘积循环参考 | 2.4e-07 | 0.0 | ✅ |
| `SumAggregation` | vs 切片参考 | 2.4e-07 | 0.0 | ✅ |
| `MeanAggregation` | vs 切片参考 | 6.0e-08 | 0.0 | ✅ |
| `MaxAggregation` | vs 切片参考 | 0.0 | 0.0 | ✅ |
| `MinAggregation` | vs 切片参考 | 0.0 | 0.0 | ✅ |
| `MultiAggregation` | vs cat(sum,mean) | 0.0 | 0.0 | ✅ |
| `GCNConv` | vs sym-norm(A+I) 独立参考 + bwd 对拍 | fwd 2.4e-07 / grad 2.9e-06 | fwd 2.4e-07 | ✅ |
| `SAGEConv` | vs root+mean-neighbor 独立参考 + bwd 对拍 | fwd 1.2e-07 / grad 5.7e-06 | fwd 2.4e-07 | ✅ |
| `GraphConv` | vs 2.8 重构语义（聚合后 lin_rel/lin_root）独立参考 + bwd 对拍 | fwd 9.5e-07 / grad 7.6e-06 | fwd 4.8e-07 | ✅ |
| `GATConv`(heads=2) | vs 逐头注意力+分段 softmax 独立参考 + bwd 对拍 | fwd 3.6e-07 / grad 1.1e-05 | fwd 0.0 | ✅ |
| `MessagePassing`（自定义 message） | vs index_add 参考 + bwd 有限性 | 9.5e-07 | 0.0 | ✅ |
| `utils.to_dense_batch` | 形状/掩码断言 | — | — | ✅ |
| `Planetoid` Cora（2708/10556/1433/7） | 离线 raw 加载 + GCN GPU-vs-CPU | 2.7e-07 | — | ✅ |
| `Planetoid` CiteSeer（3327/9104/3703/6） | 离线 raw 加载 + GCN GPU-vs-CPU | 8.9e-08 | — | ✅ |
| `FakeDataset`（合成） | GPU GCN 前向有限性 | — | — | ✅ |
| `StochasticBlockModelDataset`（合成） | GPU SAGE 前向有限性 | — | — | ✅ |

## 2. 上游测试子集验证的 conv 层（pytest，与上表并集）

| 层 | 上游测试文件 | 结果 |
|---|---|---|
| `GCNConv` | test/nn/conv/test_gcn_conv.py | ✅ passed |
| `GATConv` | test/nn/conv/test_gat_conv.py | ✅ passed |
| `SAGEConv` | test/nn/conv/test_sage_conv.py | ✅ passed（除 test_compile_*，见 §4） |
| `GraphConv` | test/nn/conv/test_graph_conv.py | ✅ passed |
| `EdgeConv` | test/nn/conv/test_edge_conv.py | ✅ passed（test_dynamic_edge_conv skip=可选包门控） |
| `GINConv` | test/nn/conv/test_gin_conv.py | ✅ passed |
| `MessagePassing` | test/nn/conv/test_message_passing.py | ✅ passed |

## 3. 存在未验证清单（tier2：可导入、纯 PyTorch、未独立对拍）

清单由 `torch_geometric/nn/{conv,aggr,pool}/__init__.py` 导出面程序化生成
（2.8.1 静态计数），非手抄。

**conv（67 导出 = MessagePassing/SimpleConv 2 基类 + 65 具体层；已验证 6 具体层
+ MessagePassing 基类，未验证 60 项如下）**：
SimpleConv(基类)、ChebConv、CuGraphSAGEConv*、GravNetConv、GatedGraphConv、
ResGatedGraphConv、CuGraphGATConv*、FusedGATConv、GATv2Conv、TransformerConv、
AGNNConv、TAGConv、GINEConv、ARMAConv、SGConv、SSGConv、APPNP、MFConv、
RGCNConv、FastRGCNConv、CuGraphRGCNConv*、RGATConv、SignedConv、DNAConv、
PointNetConv*、GMMConv、SplineConv*、NNConv、CGConv、DynamicEdgeConv、XConv、
PPFConv、FeaStConv、PointTransformerConv*、HypergraphConv、LEConv、PNAConv、
ClusterGCNConv、GENConv、GCN2Conv、PANConv、WLConv、WLConvContinuous、
FiLMConv、SuperGATConv、FAConv、EGConv、PDNConv、GeneralConv、HGTConv、
HEATConv、HeteroConv、HANConv、LGConv、PointGNNConv*、GPSConv、
AntiSymmetricConv、DirGNNConv、MixHopConv、MeshCNNConv
（`*` = 另有运行期可选依赖，见 §4）

**聚合（27 导出，已验证 Sum/Mean/Max/Min/Multi 5 项，未验证 22 项）**：
Aggregation(基类)、MulAggregation、VarAggregation、StdAggregation、
SoftmaxAggregation、PowerMeanAggregation、MedianAggregation、
QuantileAggregation、LSTMAggregation、GRUAggregation、Set2Set、
DegreeScalerAggregation、SortAggregation、GraphMultisetTransformer、
AttentionalAggregation、EquilibriumAggregation、MLPAggregation、
DeepSetsAggregation、SetTransformerAggregation、LCMAggregation、
VariancePreservingAggregation、PatchTransformerAggregation

**池化（31 导出，上游测试验证 avg_pool 族 3 项，未验证 28 项）**：
global_add_pool、global_mean_pool、global_max_pool、KNNIndex、L2KNNIndex、
MIPSKNNIndex、ApproxL2KNNIndex、ApproxMIPSKNNIndex、TopKPooling、SAGPooling、
EdgePooling、ClusterPooling、ASAPooling、PANPooling、MemPooling、max_pool、
max_pool_x、max_pool_neighbor_x、graclus、voxel_grid、fps、knn、knn_graph、
approx_knn、approx_knn_graph、radius、radius_graph、nearest

## 4. 不支持/受限清单（逐项原因 + 替代路径）

| 项 | 原因 | 替代路径 |
|---|---|---|
| `test_compile_*`（torch.compile 路径） | venv 未装 triton：`torch._inductor.exc.TritonMissing`（上游用例实证）；eager 路径全功能 | 装 hcTriton（triton-mars 兄弟仓产物）后复测 |
| `CuGraphSAGEConv`/`CuGraphGATConv` | 需 cuGraph 运行时（未安装）；导入面存在、运行不可用 | cuGraph-mars 移植线（如需要） |
| `PointConv`/`SplineConv` 等依赖 torch_sparse 的层（运行期） | torch_sparse 可选扩展未装（PyG 2.4+ 核心不依赖；相应路径有原生回退或运行期报错） | 原生回退路径优先；确需扩展=cu-bridge 课题（当前无需求） |
| torch_scatter/torch_sparse/torch_spline_conv 加速 | PyG 2.4+ 核心不依赖（原生 scatter 已验证 ≤4.8e-07）；有意不提供（无 CUDA 扩展面） | 无需替代；上游测试 withPackage 门控用例诚实 skip（15 项） |
| 分布式 conv（`torch_geometric.nn` 分布式组件/`torch.distributed` 路径） | 未在本移植验证范围（单卡） | HCCL 口径后续专项 |

**小结**：核心消息传递栈（scatter 原语/聚合基座/4 大代表层/MessagePassing）
双轨 12/12 全 PASS；conv 层存在率 67/67（100%）、验证率 7/65（10.8%）+
聚合 5/27 + 池化 1/31；受限项全部为可选依赖/环境约束，无 mars torch 算子缺口。