# pyg-mars

[中文版](README_CN.md)

## 1. Overview

1. **Upstream**: PyTorch Geometric (PyG) is a mainstream graph neural network
   (GNN) library providing graph data abstractions (`Data`/`Batch`),
   message-passing neural network layers (65+ convolution variants including
   GCN, GAT, GraphSAGE), aggregation/pooling operators, dataset interfaces,
   and a training toolchain.
2. **This repository**: a port of PyG 2.8.1 to the Mars HTHPCC platform — a
   zero-source-change integration-verification port. The PyG core is pure
   Python on PyTorch, and since 2.4 the upstream implements scatter
   aggregation natively in PyTorch (no torch_scatter/torch_sparse CUDA
   extensions needed), so this port involves no CUDA extension compilation
   and runs directly on the `torch.cuda` mapping of mars torch.
3. **API compatibility**: the upstream `import torch_geometric` namespace and
   API usage are preserved exactly.

> Upstream source: [pyg-team/pytorch_geometric](https://github.com/pyg-team/pytorch_geometric) (MIT).

### Versions

| Branch | Upstream version | Notes |
|---|---|---|
| `main` (default) | 2.8.1 | Current version line: full GNN layer / aggregation / pooling / dataset stack, pure PyTorch scatter path |
| `2.8.1` | 2.8.1 | Release branch aligned with upstream 2.8.1 (tag `v2.8.1`) |

> The version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and the tags; this section records upstream versions
> only, and no SDK version numbers appear anywhere in this README.

## 2. Features

**Supported**:

1. Graph data abstractions and batching: `Data` / `HeteroData` / `Batch` /
   `DataLoader` (construction, offsets, and batching correctness verified on
   real hardware)
2. Message-passing core: `MessagePassing` base class + scatter aggregation
   (sum/mean/max/min/mul, native pure-PyTorch path, ~1e-7 parity vs the
   native torch reference)
3. Core GNN layers (real-hardware forward + backward vs independent reference
   implementations): `GCNConv`, `GATConv`, `SAGEConv`, `GraphConv`,
   `EdgeConv`, `GINConv`
4. Aggregation operators: `SumAggregation` / `MeanAggregation` /
   `MaxAggregation` / `MinAggregation` / `MultiAggregation`, etc.
5. Pooling layers: the `avg_pool` family (verified via the upstream test
   subset)
6. Datasets: offline `Planetoid` with pre-staged raw data (Cora/CiteSeer
   verified on real hardware); synthetic `FakeDataset` /
   `StochasticBlockModelDataset`
7. All 67 conv exports, 27 aggregations, 31 pooling, and 45 model API
   surfaces exist and are importable (pure Python, upstream as-is)
8. Pure-Python wheel packaging (`py3-none-any`, version = upstream version)

**Unsupported / known limitations**:

1. `torch.compile` / Inductor path: requires hcTriton (no triton in the
   verified venv; the eager path is fully functional)
2. Optional extras not installed: graphgym (pytorch-lightning/yacs), explain
   (captum), llm (transformers ecosystem), benchmark (matplotlib/wandb), rag
   — 111 API surfaces marked limited (reasons and workarounds in
   [COVERAGE.md](COVERAGE.md))
3. Dataset auto-download (`download()`) requires internet access: use
   pre-staged raw data or synthetic datasets in air-gapped environments (both
   paths verified)
4. `CuGraphSAGEConv` / `CuGraphGATConv` require the cuGraph runtime (not
   installed)
5. Distributed (`torch.distributed` / HCCL multi-GPU) is outside the
   verification scope of this port
6. torch_scatter / torch_sparse / torch_spline_conv CUDA extensions: not
   required by the PyG 2.4+ core and not provided here (upstream
   `withPackage`-gated tests skip honestly)

## 3. Functionality

1. Full-stack GNN training/inference: data loading → batching →
   message-passing layers → aggregation/pooling → loss/metrics
2. Offline real-hardware workflow: isolated venv + offline wheelhouse install
   + Mars GPU numerical verification
3. Two offline data paths: synthetic graphs and pre-staged datasets (no
   internet required)

**Test coverage** (test what the project has):

| Category | Result | Report |
|---|---|---|
| Operators | Core 12/12 groups PASS (GPU + CPU tracks); conv layers 67/67 importable, 6/65 concrete layers + MessagePassing base independently verified | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 625/736, support rate 84.9% (tier1 independently verified 31 + tier2 importable 594; 111 limited items itemized with reasons) | [api-coverage.md](mars/reports/api-coverage.md) |

> Upstream test suite subset: 179 passed / 1 failed (torch.compile requires
> hcTriton — honestly bounded) / 15 skipped (upstream `withPackage` optional
> dependency gating); details in [pytest-subset.md](mars/reports/pytest-subset.md).
> Unsupported items and reasons: [COVERAGE.md](COVERAGE.md) and the
> mars/reports/ listings.

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Deploy and verify PyG (torch_geometric) on a Mars HTHPCC real machine; execute
in order, report each step, stop on failure:
1. Create an isolated venv (Python 3.12); install mars torch and the PyG
   dependency wheelhouse offline (--no-index);
2. Build and install the torch_geometric pure-Python wheel (flit,
   --no-build-isolation);
3. Smoke test with HPCC_PATH exported: import torch / torch_geometric,
   torch.cuda.is_available();
4. Run mars/tests/verify_gnn_ops.py (GPU track): Data/Batch, scatter,
   GCN/GAT/SAGE/GraphConv forward + backward vs independent reference,
   Cora/CiteSeer offline datasets; require all PASS and zero HCR on stderr;
5. Run the upstream test subset mars/scripts/run_pytest_subset.sh and record
   passed/failed/skipped.
```

## 5. Build

The PyG core is pure Python — there is no compilation step. Wheel build
(prerequisites: Python 3.12 venv + `flit_core`):

```bash
pip wheel --no-deps --no-build-isolation -w dist .
# artifact: dist/torch_geometric-2.8.1-py3-none-any.whl
```

Dependencies and environment: see Requirements below; offline install script:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 6. Verification

```bash
# Core GNN operator verification (GPU track; use --device cpu for the CPU track)
python mars/tests/verify_gnn_ops.py --device cuda --root <datasets_root>
# Upstream test suite subset (16 test files: conv/aggr/data/loader/utils/pool)
bash mars/scripts/run_pytest_subset.sh
```

Conditions: Mars GPU, HTHPCC SDK and mars torch ready, `HPCC_PATH` exported
(a hard requirement of mars torch — see [AGENTS.md](AGENTS.md) §5); dataset
verification needs pre-staged Planetoid raw data or synthetic datasets.
Per-item results and numbers: [AGENTS.md](AGENTS.md) §6 and mars/reports/.

## 7. Run (Demo)

Offline Cora graph + GCN forward / one-step training demo (no internet needed
once the dataset raw files are pre-staged):

```bash
python mars/tests/demo_cora_gcn.py --root <datasets_root> --device cuda
```

The demo loads `Planetoid('Cora')` (2708 nodes / 1433-dim features) → runs
`GCNConv` forward on real hardware → one backward parameter update → compares
against the CPU reference. Full operator verification:
[verify_gnn_ops.py](mars/tests/verify_gnn_ops.py); GPU/CPU performance
baseline: [mars/PERF.md](mars/PERF.md).

## 8. Requirements

1. **Hardware**: Mars GPU
2. **Software floor**: HTHPCC SDK ≥ 3.10.2.6; Python ≥ 3.10 (verified baseline 3.12)
3. **Key dependencies** (exact pins in the dependency file):

| Dependency | Version | Notes |
|---|---|---|
| [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars) | torch 2.13.1 | mars torch (hcPyTorch, `torch.cuda` mapping) |
| numpy | 1.26.4 | numerical foundation |
| scipy | 1.13.1 | dataset raw parsing, etc. |
| networkx | >= 2.5.1 | torch dependency + graph algorithms |
| aiohttp / fsspec / jinja2 / requests / tqdm / psutil / pyparsing / xxhash | see requirements | PyG core dependencies |
| pytest | 9.2.0 | test subset |
| scikit-learn | 1.5.2 | synthetic dataset (SBM) dependency |

Dependency file: [mars/requirements.txt](mars/requirements.txt); offline-aware
installer: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)
(`--no-index --find-links <wheelhouse>` when no pip source is available).

## 9. Releases

1. Tag `v2.8.1` (same name as upstream); release branches `main` + `2.8.1`
2. Prebuilt wheel `torch_geometric-2.8.1-py3-none-any.whl` (pure Python,
   version = upstream version) attached to the release
3. Releases page: <https://github.com/mzyuan-metax/pyg-mars/releases>
4. License: MIT (see [LICENSE](LICENSE)); academic citation: upstream
   [CITATION.cff](CITATION.cff) and CHANGELOG

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.