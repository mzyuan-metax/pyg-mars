# api-coverage.md — torch_geometric 公开 API 覆盖率清单

数据生成：`mars/tests/api_coverage.py`（真机 introspection，安装态包遍历；
公开命名空间 = 非下划线开头、`__module__` 归属 torch_geometric 的类/函数）。
运行环境：Mars GPU 节点、mars torch 2.13.1、torch_geometric 2.8.1、Python 3.12。

机器可读全量清单（逐 API 一行：qualified_name/kind/defined_in/tier/reason）：
- [data/api_coverage.json](data/api_coverage.json)
- [data/api_coverage.csv](data/api_coverage.csv)
- [data/api_coverage.md](data/api_coverage.md)（同 json 的人读版，含分域表）

## 层级定义

| tier | 含义 | 计数 |
|---|---|---|
| tier1_verified | 本移植独立功能验证（真卡对拍/上游测试子集覆盖，白名单见脚本 `DEFAULT_VERIFIED`） | 31 |
| tier2_import_ok | 公开 API 存在且可导入；纯 PyTorch 代码路径，未独立功能验证 | 594 |
| tier3_limited | 受限：模块导入失败（可选依赖缺失）或整子包被可选依赖门控 | 111 |

**面支持率 =（tier1+tier2）/ 总数 = 625/736 = 84.9%**

## tier3 受限逐项（111 项，原因 + 替代路径）

| 子包 | 项数 | 原因 | 替代路径 |
|---|---|---|---|
| `torch_geometric.graphgym.*` | 78 | 可选依赖未装：pytorch-lightning/yacs（graphgym extra）；导入期 UserWarning 明示 | 离线 wheelhouse 补 pytorch-lightning+yacs → `pip install torch_geometric[graphgym]` |
| `torch_geometric.explain.*` | 18 | 可选依赖未装：captum（explain extra；上游 pin captum<0.7.0） | 补 captum 后 `pip install torch_geometric[explain]` |
| `torch_geometric.llm.*` | 15 | 可选依赖未装：transformers/vllm 生态（llm extra） | 补 transformers 等（体量大，按需） |

## 说明与边界

1. **支持率语义**：本移植为零源码改动的集成移植，"不支持"不存在于代码层——
   tier3 全部为**可选依赖未安装**（环境级），补包即恢复；无 mars torch 算子缺口、
   无编译器缺口导致的 API 级不支持。
2. **tier2 的诚实含义**：594 项为"存在且可导入的纯 Python API"，其中核心子集
   （data/batch/loader/scatter/核心 conv/aggr）已 tier1 真卡验证；其余（如
   benchmark 绘图、部分数据集类、transform 长尾）未逐项功能验证——调用方式
   与上游完全一致，风险面为上游代码 × mars torch 算子覆盖，核心算子面已双轨验证。
3. **数据集类的运行期边界**：各 Dataset 类可导入（tier2），但 `.download()`
   需外网；离线替代 = 预置 raw 数据（Cora/CiteSeer 已验证）或合成数据集。
4. **计数口径**：736 = torch_geometric 自有公开类/函数（不含 re-export 的 torch
   对象与子模块名）；上游版本间计数会随 API 演进变化，复跑脚本即可再生。