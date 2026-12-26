# PERF — pyg-mars 性能台账（2026-12-26 优化轮 #23）

> 方法：`mars/benchmarks/mars_perf.py`（GNN conv 前向时延中位 n=10；合成图
> N=20000 / E=200000 / F=128；GPU0 pin vs CPU 同进程对照）。真机：Mars GPU +
> fa-venv + torch_geometric 2.8.1（PYTHONPATH 源口径，远端 pyg-src tar 解压）。
> 运行依赖入档：xxhash（fa-venv 中转补装）。复现：
> `PYTHONPATH=<pyg-root> CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，N=20k / E=200k / F=128）

| conv | CPU ms | GPU ms | GPU/CPU 加速 |
|---|---|---|---|
| GCNConv | 221.89 | **1.66** | **133.4×** |
| SAGEConv | 395.23 | **1.15** | **344.1×** |

## 解读与优化结论

1. **GNN 聚合面 GPU 加速 2–3 个数量级**——scatter/aggregate 在 Mars 栈兑现（CPU 面
   scatter 为串行瓶颈；GPU 面 kernel 化聚合健康）。
2. 纯 Python 移植面（零 CUDA 扩展）下加速比来自 torch 原语 scatter 路径——移植策略
   （上游树原样）在性能面同样成立。
3. 数据集扫描面（Cora 真数据集 / 更大 E）与消息传递族全谱待后续轮补。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc PYTHONPATH=<pyg-src-root>
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
