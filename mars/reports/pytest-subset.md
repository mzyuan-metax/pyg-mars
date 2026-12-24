# pytest-subset.md — 上游测试套件子集结果（真机）

环境：Mars GPU（cuda:0，经 `~/gpu-run.sh -g 1` 排队）+ mars torch 2.13.1 +
torch_geometric 2.8.1（源码树运行，与安装 wheel 内容一致）+ pytest 9.2.0 +
Python 3.12.11。运行日期：2026-12-24。耗时 94.6s。

命令：`bash mars/scripts/run_pytest_subset.sh`（16 个测试文件，
`-m "not rag and not dataset"` 与上游 CI 同口径排除下载类用例）。

## 总计

**179 passed / 1 failed / 15 skipped / 22 warnings**

## 分文件

| 测试文件 | 覆盖面 | 结果 |
|---|---|---|
| test/nn/conv/test_gcn_conv.py | GCNConv（含 sparse 输入特征） | 全 passed |
| test/nn/conv/test_gat_conv.py | GATConv | 全 passed |
| test/nn/conv/test_sage_conv.py | SAGEConv | passed（1 failed：test_compile_multi_aggr_sage_conv[cuda:0]，见下） |
| test/nn/conv/test_graph_conv.py | GraphConv | 全 passed |
| test/nn/conv/test_message_passing.py | MessagePassing 基类全家桶 | 全 passed |
| test/nn/conv/test_edge_conv.py | EdgeConv | passed（test_dynamic_edge_conv skip：可选包门控） |
| test/nn/conv/test_gin_conv.py | GINConv | 全 passed |
| test/nn/aggr/test_basic.py | 基础聚合 | 全 passed |
| test/data/test_batch.py | Batch 构建 | passed（test_batch_with_sparse_tensor skip：torch_sparse 门控） |
| test/data/test_data.py | Data 对象 | passed（graph_store/tensor_frame 2 skip：torch/pandas 门控） |
| test/loader/test_dataloader.py | DataLoader | passed（tensor_frame 1 skip：pandas 门控） |
| test/utils/test_scatter.py | scatter（原生路径） | 核心用例 passed；torch_scatter 对拍 10 例 skip（withPackage 门控） |
| test/utils/test_coalesce.py | coalesce | 全 passed |
| test/utils/test_degree.py | degree | 全 passed |
| test/utils/test_softmax.py | softmax | 全 passed |
| test/nn/pool/test_avg_pool.py | avg_pool/avg_pool_x/avg_pool_neighbor_x | 3/3 passed |

## 唯一 failed 定性

`test/nn/conv/test_sage_conv.py::test_compile_multi_aggr_sage_conv[cuda:0]`
→ `torch._inductor.exc.TritonMissing: Cannot find a working triton installation`。

- 根因：该用例走 `torch.compile`/Inductor 编译路径，需要可用 Triton；本移植
  venv 未安装 hcTriton（triton-mars 兄弟仓产物）。**非 PyG/mars torch 数值缺陷**：
  同层 eager 路径用例（test_sage_conv 其余全部用例）全 passed，且
  verify_gnn_ops.py 独立参考对拍 SAGEConv GPU 前向+反向 1.2e-07/5.7e-06。
- 处置：诚实定界为已知限制（AGENTS.md §5.5/§7.1）；eager 路径为支持路径。
  如需编译路径：venv 补装 hcTriton 后复测该用例。

## 15 skipped 定性

全部为上游 `@withPackage(...)` 装饰器门控（可选包未安装时的诚实 skip，
非本移植缺陷）：torch_scatter（scatter 对拍 10 例）、torch_sparse（sparse
tensor 批处理/dynamic edge conv 等 3 例）、pandas（tensor_frame 2 例）。
原生 scatter 路径的正确性由 verify_gnn_ops.py 独立覆盖（vs 原生 torch 参考
≤4.8e-07，CPU 轨位级一致）。

## warnings（22 条）定性

均为上游测试自身的弃用/配置 warning（非 mars 特有），无 HCR、无运行时错误。