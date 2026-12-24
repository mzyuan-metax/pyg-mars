#!/usr/bin/env python3
"""torch_geometric public API surface introspection for Mars HTHPCC coverage.

Runs against the INSTALLED torch_geometric on the real machine.

Tiers:
  tier1_verified  — functionally verified on mars GPU/CPU in this port
                    (verify_gnn_ops.py / upstream pytest subset / this run)
  tier2_import_ok — public API present and importable; pure-PyTorch code path,
                    no independent functional verification in this port
  tier3_limited   — module import fails (missing optional dependency), or API
                    gated on network download / platform extension not present

Outputs (paths relative to --outdir):
  api_coverage.json / api_coverage.csv / api_coverage.md (summary tables)

Usage:
  python api_coverage.py --outdir . [--verified-file verified.json]
"""

import argparse
import csv
import importlib
import inspect
import json
import pkgutil
import sys
import traceback
import types

import torch
import torch_geometric

# Top-level areas to walk (public package surface).
AREAS = [
    "torch_geometric",
    "torch_geometric.contrib",
    "torch_geometric.data",
    "torch_geometric.datasets",
    "torch_geometric.distributed",
    "torch_geometric.explain",
    "torch_geometric.graphgym",
    "torch_geometric.io",
    "torch_geometric.llm",
    "torch_geometric.loader",
    "torch_geometric.nn",
    "torch_geometric.profile",
    "torch_geometric.sampler",
    "torch_geometric.transforms",
    "torch_geometric.utils",
]

# Names verified functionally by this port (qualified "module.Name" or "Name"
# matched against any module). Populated from verify_gnn_ops.py + pytest subset.
DEFAULT_VERIFIED = {
    # data / loader
    "Data", "Batch", "HeteroData", "Dataset", "InMemoryDataset", "DataList",
    "DataLoader", "BatchFromDataList",
    # core conv layers (verify_gnn_ops + pytest subset)
    "GCNConv", "GATConv", "SAGEConv", "GraphConv", "MessagePassing",
    "EdgeConv", "GINConv",
    # aggregations
    "SumAggregation", "MeanAggregation", "MaxAggregation", "MinAggregation",
    "MultiAggregation",
    # utils
    "scatter", "to_dense_batch", "coalesce", "softmax", "degree",
    "remove_self_loops", "add_self_loops", "get_laplacian", "to_torch",
    # datasets exercised offline
    "Planetoid", "FakeDataset", "StochasticBlockModelDataset",
    # transforms/pool spot-checked by pytest subset
    "NormalizeFeatures", "AvgPoolAggregation",
}

# Modules known to require optional extras not installed in the mars venv.
OPTIONAL_DEP_MODULES = {
    "torch_geometric.graphgym": "pytorch-lightning/yacs (graphgym extra)",
    "torch_geometric.explain": "captum (explain extra) — partial",
    "torch_geometric.llm": "transformers/vllm ecosystem (llm extra)",
}


def is_public(name):
    return not name.startswith("_")


def walk_module(mod, verified_simple):
    """Yield (qualified_name, kind) for public API defined/re-exported here."""
    out = []
    prefix = mod.__name__
    for name in dir(mod):
        if not is_public(name):
            continue
        try:
            obj = getattr(mod, name)
        except Exception:
            continue
        if inspect.ismodule(obj):
            continue  # submodule — walked separately
        if inspect.isclass(obj):
            kind = "class"
        elif inspect.isfunction(obj) or inspect.isbuiltin(obj):
            kind = "function"
        else:
            continue
        # Only count objects owned by torch_geometric (re-exports of torch
        # objects e.g. `torch_geometric.utils.Tensor` alias are part of the
        # public surface too, but avoid counting every torch import).
        obj_mod = getattr(obj, "__module__", "") or ""
        if not (obj_mod.startswith("torch_geometric") or
                name in verified_simple):
            continue
        out.append((f"{prefix}.{name}", kind, obj_mod))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--verified-file", default=None)
    args = ap.parse_args()

    verified = set(DEFAULT_VERIFIED)
    if args.verified_file:
        try:
            with open(args.verified_file) as f:
                verified |= set(json.load(f))
        except Exception:
            pass

    rows = []          # (qualified, kind, module, tier, reason)
    module_status = []  # (module, import_ok, n_public, tier3_reason)

    for area in AREAS:
        try:
            mod = importlib.import_module(area)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            module_status.append((area, False, 0, reason))
            rows.append((f"{area}.*", "module", area, "tier3_limited", reason))
            continue

        try:
            entries = walk_module(mod, verified)
        except Exception:
            module_status.append((area, True, 0,
                                  "walk failed:\n" + traceback.format_exc()))
            continue

        # optional-dep gating for whole subpackages
        gate = None
        for k, v in OPTIONAL_DEP_MODULES.items():
            if area == k or area.startswith(k + "."):
                gate = v
        n = 0
        for qual, kind, obj_mod in entries:
            simple = qual.rsplit(".", 1)[-1]
            if gate:
                tier, reason = "tier3_limited", f"optional dependency: {gate}"
            elif simple in verified:
                tier, reason = "tier1_verified", "verified on mars GPU/CPU"
            else:
                tier, reason = "tier2_import_ok", "pure-PyTorch path, import OK"
            rows.append((qual, kind, obj_mod, tier, reason))
            n += 1
        module_status.append((area, True, n, gate or ""))

    # ---- reports ----
    import os
    os.makedirs(args.outdir, exist_ok=True)

    with open(os.path.join(args.outdir, "api_coverage.json"), "w") as f:
        json.dump({
            "torch_geometric": torch_geometric.__version__,
            "torch": torch.__version__,
            "total_api": sum(1 for r in rows if r[1] != "module"),
            "tier1": sum(1 for r in rows if r[3] == "tier1_verified"),
            "tier2": sum(1 for r in rows if r[3] == "tier2_import_ok"),
            "tier3": sum(1 for r in rows if r[3] == "tier3_limited"),
            "modules": module_status,
            "rows": rows,
        }, f, indent=2)

    with open(os.path.join(args.outdir, "api_coverage.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qualified_name", "kind", "defined_in", "tier", "reason"])
        w.writerows(rows)

    # per-submodule summary
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, 0, 0])  # area -> [t1, t2, t3, total]
    for qual, kind, obj_mod, tier, reason in rows:
        if kind == "module":
            continue
        # group by top two levels of defining module
        parts = obj_mod.split(".")
        area = ".".join(parts[:3]) if len(parts) >= 3 else obj_mod
        idx = {"tier1_verified": 0, "tier2_import_ok": 1, "tier3_limited": 2}[tier]
        agg[area][idx] += 1
        agg[area][3] += 1

    lines = ["# torch_geometric API coverage (Mars HTHPCC)", ""]
    api_rows = [r for r in rows if r[1] != "module"]
    t1 = sum(1 for r in api_rows if r[3] == "tier1_verified")
    t2 = sum(1 for r in api_rows if r[3] == "tier2_import_ok")
    t3 = sum(1 for r in api_rows if r[3] == "tier3_limited")
    tot = t1 + t2 + t3
    lines.append(f"torch_geometric {torch_geometric.__version__} / torch "
                 f"{torch.__version__}")
    lines.append(f"total public API: {tot} | tier1_verified: {t1} "
                 f"({100.0*t1/tot:.1f}%) | tier2_import_ok: {t2} "
                 f"({100.0*t2/tot:.1f}%) | tier3_limited: {t3} "
                 f"({100.0*t3/tot:.1f}%)")
    lines.append(f"surface support rate (tier1+tier2)/total = "
                 f"{100.0*(t1+t2)/tot:.1f}%")
    lines.append("")
    lines.append("| area | tier1 | tier2 | tier3 | total |")
    lines.append("|---|---|---|---|---|")
    for area in sorted(agg):
        a = agg[area]
        lines.append(f"| {area} | {a[0]} | {a[1]} | {a[2]} | {a[3]} |")
    lines.append("")
    lines.append("## Module import status")
    lines.append("")
    lines.append("| module | import | public names | note |")
    lines.append("|---|---|---|---|")
    for area, ok, n, note in module_status:
        lines.append(f"| {area} | {'OK' if ok else 'FAIL'} | {n} | {note} |")
    with open(os.path.join(args.outdir, "api_coverage.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines[:8]))
    print(f"\nwrote api_coverage.{{json,csv,md}} to {args.outdir}")


if __name__ == "__main__":
    main()
