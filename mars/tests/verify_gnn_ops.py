#!/usr/bin/env python3
"""PyG (torch_geometric 2.8.1) on Mars HTHPCC — core GNN operator verification.

Runs on the real machine (mars GPU via hcPyTorch torch.cuda mapping).

Methodology (two-track):
  A) Semantic correctness: layer forward vs an INDEPENDENT pure-PyTorch
     reference implementation (index_add_/scatter-based, no PyG internals).
     Reference math aligned with upstream 2.8.1 source semantics:
       GCNConv   : out = (D^-1/2 (A+I) D^-1/2 X) W + b   (sym-norm, self-loops)
       SAGEConv  : out = mean_{j in N(i)}(x_j) W_l + b_l + x_i W_r
       GraphConv : out = (sum_{j in N(i)} x_j) W_rel + b + x_i W_root  (2.8 refactor)
       GATConv   : per-head edge attention, alpha = LeakyReLU(a_s.x_j + a_d.x_i),
                   softmax grouped by target node, message = alpha * (x_j W), add-aggr
  B) Autograd correctness: same layer (same seed/weights) on GPU vs CPU —
     parameter gradients compared after backward.

Env requirements (set by wrapper):
  HPCC_PATH=/opt/hpcc  (mandatory: mars torch USE_HPCC gate — without it the
  torch._dynamo import chain breaks and `import torch_geometric` fails)
  LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib

Usage:
  python verify_gnn_ops.py [--device cuda|cpu] [--json OUT.json] [--root DATASET_ROOT]
"""

import argparse
import json
import os
import sys
import tempfile
import traceback

import torch
import torch.nn.functional as F

import torch_geometric
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GraphConv,
    SAGEConv,
    MessagePassing,
    aggr,
)
from torch_geometric.utils import scatter, to_dense_batch

RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append({"name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def max_diff(a, b):
    # device-agnostic (works across cuda/cpu)
    return (a.detach().float().cpu() - b.detach().float().cpu()).abs().max().item()


def bias_of(layer):
    b = getattr(layer, "bias", None)
    return b if isinstance(b, torch.nn.Parameter) else None


# --------------------------------------------------------------------------
# Independent reference implementations (pure PyTorch, no PyG internals)
# --------------------------------------------------------------------------

def ref_gcn(x, edge_index, weight, bias, add_self_loops=True):
    """GCN forward: out = (D^-1/2 (A+I) D^-1/2 X) W + b, via index_add_.

    Self-loop semantics match upstream gcn_norm/add_remaining_self_loops:
    existing self-loops are removed first, then one self-loop is added for
    EVERY node (remove_self_loops + add_self_loops pipeline).
    """
    N = x.size(0)
    ei = edge_index
    if add_self_loops:
        m = ei[0] != ei[1]
        ei = ei[:, m]
        loop = torch.arange(N, device=x.device)
        ei = torch.cat([ei, torch.stack([loop, loop])], dim=1)
    src, dst = ei[0], ei[1]
    ones = torch.ones(ei.size(1), device=x.device, dtype=x.dtype)
    deg = torch.zeros(N, device=x.device, dtype=x.dtype).index_add_(0, dst, ones)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    norm = dinv[src] * dinv[dst]
    agg = torch.zeros_like(x).index_add_(0, dst, x[src] * norm.unsqueeze(-1))
    out = F.linear(agg, weight)
    if bias is not None:
        out = out + bias
    return out


def ref_sage(x, edge_index, lin_l_w, lin_l_b, lin_r_w):
    """SAGEConv forward (2.8 semantics): out = mean_N(x) W_l + b_l + x W_r."""
    N = x.size(0)
    src, dst = edge_index[0], edge_index[1]
    cnt = torch.zeros(N, 1, device=x.device, dtype=x.dtype).index_add_(
        0, dst, torch.ones(src.numel(), 1, device=x.device, dtype=x.dtype))
    neigh_sum = torch.zeros_like(x).index_add_(0, dst, x[src])
    neigh_mean = torch.where(cnt > 0, neigh_sum / cnt.clamp(min=1), torch.zeros_like(x))
    out = F.linear(neigh_mean, lin_l_w) + F.linear(x, lin_r_w)
    if lin_l_b is not None:
        out = out + lin_l_b
    return out


def ref_graph_conv(x, edge_index, lin_rel_w, lin_rel_b, lin_root_w):
    """GraphConv forward (2.8 refactor): out = (sum_N x) W_rel + b + x W_root."""
    src, dst = edge_index[0], edge_index[1]
    neigh_sum = torch.zeros_like(x).index_add_(0, dst, x[src])
    out = F.linear(neigh_sum, lin_rel_w) + F.linear(x, lin_root_w)
    if lin_rel_b is not None:
        out = out + lin_rel_b
    return out


def _seg_softmax(logits, index, N):
    """Softmax over rows grouped by `index` (dst nodes). logits: [E, H]."""
    H = logits.size(1)
    neg_inf = torch.finfo(logits.dtype).min
    m = torch.full((N, H), neg_inf, device=logits.device, dtype=logits.dtype)
    m = m.index_reduce_(0, index, logits, "amax", include_self=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    e = (logits - m[index]).exp()
    s = torch.zeros(N, H, device=logits.device, dtype=logits.dtype).index_add_(0, index, e)
    return e / s[index]


def ref_gat(x, edge_index, lin_w, att_src, att_dst, bias, heads,
            negative_slope=0.2, add_self_loops=True):
    """GATConv forward (per-head edge attention).

    lin_w: [in, heads*out]; att_src/att_dst: [1, heads, out]; bias: [heads*out]|None.
    Input edge_index must already be self-loop-free (matches GATConv's
    remove_self_loops -> add_self_loops pipeline).
    """
    N = x.size(0)
    out_c = lin_w.size(1) // heads
    ei = edge_index
    if add_self_loops:
        loop = torch.arange(N, device=x.device)
        ei = torch.cat([ei, torch.stack([loop, loop])], dim=1)
    src, dst = ei[0], ei[1]
    xh = F.linear(x, lin_w).view(N, heads, out_c)       # [N, H, O]
    lhs = (xh[src] * att_src).sum(-1)                   # [E, H]
    rhs = (xh[dst] * att_dst).sum(-1)
    logits = F.leaky_relu(lhs + rhs, negative_slope)     # [E, H]
    alpha = _seg_softmax(logits, dst, N)                 # [E, H]
    msg = xh[src] * alpha.unsqueeze(-1)                  # [E, H, O]
    out = torch.zeros(N, heads, out_c, device=x.device, dtype=x.dtype)
    out = out.index_add_(0, dst, msg)
    out = out.reshape(N, heads * out_c)
    if bias is not None:
        out = out + bias
    return out


def remove_self_loops(ei):
    m = ei[0] != ei[1]
    return ei[:, m]


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def make_graph(N=64, C=16, E=256, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, C, generator=g)
    ei = torch.randint(0, N, (2, E), generator=g)
    return Data(x=x, edge_index=ei, y=torch.randint(0, 4, (N,), generator=g)).to(device)


def test_data_batch(device):
    ds = [make_graph(16, 8, 40, device=device, seed=i) for i in range(4)]
    batch = Batch.from_data_list(ds)
    ok_n = batch.num_nodes == 64
    ok_e = batch.edge_index.size(1) == 160
    bv = batch.batch
    ok_bv = bv.numel() == 64 and bv[:16].max() == 0 and bv[16:].min() == 1 and bv[-1] == 3
    # edge_index offsets: src nodes of graph i must lie in [cum_i, cum_i+16)
    ok_off = True
    cum = 0
    for i in range(4):
        m = bv[batch.edge_index[0]] == i
        local_src = batch.edge_index[0][m] - cum
        ok_off &= bool(((local_src >= 0) & (local_src < 16)).all())
        cum += 16
    record("data/batch: Batch construction + node/edge offsets",
           ok_n and ok_e and ok_bv and ok_off,
           f"num_nodes={batch.num_nodes} edges={batch.edge_index.size(1)}")

    loader = DataLoader(ds, batch_size=2, shuffle=False)
    b2 = next(iter(loader))
    record("data/loader: DataLoader batching",
           b2.num_nodes == 32 and b2.edge_index.size(1) == 80,
           f"batch num_nodes={b2.num_nodes} edges={b2.edge_index.size(1)}")


def test_scatter(device):
    g = torch.Generator().manual_seed(42)
    src = torch.randn(32, 5, generator=g).to(device)
    idx = torch.randint(0, 8, (32,), generator=g).to(device)
    fails = []
    # sum vs index_add_
    a = scatter(src, idx, dim=0, reduce="sum")
    b = torch.zeros(8, 5, device=device).index_add_(0, idx, src)
    fails.append(("sum", max_diff(a, b)))
    # mean vs sum/count
    a = scatter(src, idx, dim=0, reduce="mean")
    cnt = torch.zeros(8, device=device).index_add_(0, idx, torch.ones(32, device=device))
    b = torch.zeros(8, 5, device=device).index_add_(0, idx, src) / cnt.clamp(min=1).unsqueeze(-1)
    fails.append(("mean", max_diff(a, b)))
    # max vs scatter_reduce amax
    a = scatter(src, idx, dim=0, reduce="max")
    b = torch.full((8, 5), torch.finfo(src.dtype).min, device=device)
    b = b.scatter_reduce_(0, idx.unsqueeze(-1).expand(-1, 5), src, "amax", include_self=True)
    fails.append(("max", max_diff(a, b)))
    # min vs scatter_reduce amin
    a = scatter(src, idx, dim=0, reduce="min")
    b = torch.full((8, 5), torch.finfo(src.dtype).max, device=device)
    b = b.scatter_reduce_(0, idx.unsqueeze(-1).expand(-1, 5), src, "amin", include_self=True)
    fails.append(("min", max_diff(a, b)))
    # mul vs per-segment product (loop reference, small size)
    a = scatter(src, idx, dim=0, reduce="mul")
    b = torch.ones(8, 5, device=device)
    for k in range(8):
        m = idx == k
        if m.any():
            b[k] = src[m].prod(0)
    fails.append(("mul", max_diff(a, b)))
    ok = all(d < 1e-5 for _, d in fails)
    record("utils/scatter: sum/mean/max/min/mul vs native torch", ok,
           " ".join(f"{n}={d:.2e}" for n, d in fails))


def test_aggr(device):
    x = torch.randn(20, 4, generator=torch.Generator().manual_seed(1)).to(device)
    ptr = torch.tensor([0, 5, 12, 16, 20], device=device)  # 4 non-empty groups
    outs = {
        "sum": aggr.SumAggregation()(x, ptr=ptr),
        "mean": aggr.MeanAggregation()(x, ptr=ptr),
        "max": aggr.MaxAggregation()(x, ptr=ptr),
        "min": aggr.MinAggregation()(x, ptr=ptr),
    }
    ok, det = True, []
    for name, fn in [("sum", lambda t: t.sum(0)), ("mean", lambda t: t.mean(0)),
                     ("max", lambda t: t.max(0).values), ("min", lambda t: t.min(0).values)]:
        r = torch.zeros(4, 4, device=device)
        for k in range(4):
            lo, hi = int(ptr[k]), int(ptr[k + 1])
            r[k] = fn(x[lo:hi])
        d = max_diff(outs[name], r)
        det.append(f"{name}={d:.2e}")
        ok &= d < 1e-5
    ma = aggr.MultiAggregation(["sum", "mean"])(x, ptr=ptr)
    d = max_diff(ma, torch.cat([outs["sum"], outs["mean"]], dim=-1))
    det.append(f"multi={d:.2e}")
    ok &= d < 1e-5
    record("nn/aggr: Sum/Mean/Max/Min/Multi vs slice reference", ok, " ".join(det))


def _grad_cross_check(layer_factory, data, device):
    """Same-seed layer on GPU vs CPU: compare parameter grads after backward."""
    torch.manual_seed(101)
    l_gpu = layer_factory().to(device)
    torch.manual_seed(101)
    l_cpu = layer_factory().to("cpu")
    x, ei = data.x.to(device), data.edge_index.to(device)
    xc, eic = data.x.to("cpu"), data.edge_index.to("cpu")
    l_gpu(x, ei).sum().backward()
    l_cpu(xc, eic).sum().backward()
    gmax = 0.0
    for pg, pc in zip(l_gpu.parameters(), l_cpu.parameters()):
        assert pg.grad is not None and pc.grad is not None
        gmax = max(gmax, (pg.grad.detach().float().cpu()
                          - pc.grad.detach().float().cpu()).abs().max().item())
    return gmax


def test_gcn(device):
    data = make_graph(64, 16, 256, device=device)
    torch.manual_seed(7)
    layer = GCNConv(16, 32).to(device)
    out = layer(data.x, data.edge_index)
    ref = ref_gcn(data.x, data.edge_index, layer.lin.weight, bias_of(layer))
    d_fwd = max_diff(out, ref)
    gmax = _grad_cross_check(lambda: GCNConv(16, 32), data, device)
    ok = d_fwd < 1e-4 and gmax < 1e-4
    record("nn/GCNConv: fwd vs indep. reference + bwd GPU-vs-CPU", ok,
           f"fwd_diff={d_fwd:.2e} grad_diff={gmax:.2e}")


def test_sage(device):
    data = make_graph(64, 16, 256, device=device)
    torch.manual_seed(11)
    layer = SAGEConv(16, 32).to(device)
    out = layer(data.x, data.edge_index)
    # NOTE: SAGE bias lives inside lin_l (Linear), not a top-level parameter
    ref = ref_sage(data.x, data.edge_index, layer.lin_l.weight,
                   getattr(layer.lin_l, "bias", None), layer.lin_r.weight)
    d_fwd = max_diff(out, ref)
    gmax = _grad_cross_check(lambda: SAGEConv(16, 32), data, device)
    ok = d_fwd < 1e-4 and gmax < 1e-4
    record("nn/SAGEConv: fwd vs indep. reference + bwd GPU-vs-CPU", ok,
           f"fwd_diff={d_fwd:.2e} grad_diff={gmax:.2e}")


def test_graph_conv(device):
    data = make_graph(64, 16, 256, device=device)
    torch.manual_seed(13)
    layer = GraphConv(16, 32).to(device)
    out = layer(data.x, data.edge_index)
    # NOTE: GraphConv (2.8) bias lives inside lin_rel (Linear)
    ref = ref_graph_conv(data.x, data.edge_index, layer.lin_rel.weight,
                         getattr(layer.lin_rel, "bias", None),
                         layer.lin_root.weight)
    d_fwd = max_diff(out, ref)
    gmax = _grad_cross_check(lambda: GraphConv(16, 32), data, device)
    ok = d_fwd < 1e-4 and gmax < 1e-4
    record("nn/GraphConv: fwd vs indep. reference + bwd GPU-vs-CPU", ok,
           f"fwd_diff={d_fwd:.2e} grad_diff={gmax:.2e}")


def test_gat(device):
    data = make_graph(48, 16, 200, device=device)
    data.edge_index = remove_self_loops(data.edge_index)
    heads, oc = 2, 8
    torch.manual_seed(17)
    layer = GATConv(16, oc, heads=heads, concat=True).to(device)
    out = layer(data.x, data.edge_index)
    ref = ref_gat(data.x, data.edge_index, layer.lin.weight,
                  layer.att_src, layer.att_dst, bias_of(layer), heads)
    d_fwd = max_diff(out, ref)
    # grad cross-check with self-loop-free input (same data object)
    gmax = _grad_cross_check(lambda: GATConv(16, oc, heads=heads, concat=True),
                             data, device)
    ok = d_fwd < 1e-4 and gmax < 1e-4
    record("nn/GATConv(h=2): fwd vs indep. reference + bwd GPU-vs-CPU", ok,
           f"fwd_diff={d_fwd:.2e} grad_diff={gmax:.2e}")


class CustomMP(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def message(self, x_j):
        return x_j * 2.0

    def forward(self, x, edge_index):
        # MessagePassing base forward is a no-op; layers define their own.
        return self.propagate(edge_index, x=x)


def test_message_passing(device):
    data = make_graph(32, 8, 100, device=device)
    mp = CustomMP().to(device)
    out = mp(data.x, data.edge_index)
    # reference: y_i = sum_{j in N(i)} 2*x_j
    ref = torch.zeros_like(data.x).index_add_(
        0, data.edge_index[1], data.x[data.edge_index[0]] * 2.0)
    d = max_diff(out, ref)
    x = data.x.clone().requires_grad_(True)
    CustomMP().to(device)(x, data.edge_index).sum().backward()
    ok_grad = x.grad is not None and bool(torch.isfinite(x.grad).all())
    ok = d < 1e-5 and ok_grad
    record("nn/MessagePassing: custom message vs index_add reference + bwd", ok,
           f"fwd_diff={d:.2e} grad_finite={ok_grad}")


def test_to_dense_batch(device):
    data = make_graph(24, 6, 60, device=device)
    data.batch = torch.zeros(24, dtype=torch.long, device=device)
    data.batch[12:] = 1
    out, mask = to_dense_batch(data.x, data.batch)
    ok = out.shape == (2, 12, 6) and mask.shape == (2, 12) and bool(mask.all())
    record("utils/to_dense_batch: dense padding", ok, f"shape={tuple(out.shape)}")


def test_datasets(device, root):
    ok_all, det = True, []
    from torch_geometric.datasets import Planetoid
    for name, exp_n, exp_e, exp_f, exp_c in [
        ("Cora", 2708, 10556, 1433, 7),
        ("CiteSeer", 3327, 9104, 3703, 6),
    ]:
        try:
            ds = Planetoid(os.path.join(root, "Planetoid"), name)
            d = ds[0]
            ok = (d.num_nodes == exp_n and d.edge_index.size(1) == exp_e
                  and d.x.size(1) == exp_f and ds.num_classes == exp_c)
            det.append(f"{name}:N={d.num_nodes},E={d.edge_index.size(1)},"
                       f"F={d.x.size(1)},C={ds.num_classes}")
            ok_all &= ok
            if not device.startswith("cpu"):
                torch.manual_seed(3)
                conv = GCNConv(exp_f, 16).to(device)
                o = conv(d.x.to(device), d.edge_index.to(device))
                conv2 = GCNConv(exp_f, 16).to("cpu")
                conv2.load_state_dict(conv.state_dict())
                o_cpu = conv2(d.x, d.edge_index)
                dd = max_diff(o, o_cpu)
                det.append(f"{name}-gcn gpu-vs-cpu={dd:.2e}")
                ok_all &= dd < 1e-4 and bool(torch.isfinite(o).all())
        except Exception as e:
            det.append(f"{name}: ERROR {type(e).__name__}: {e}\n"
                       + traceback.format_exc())
            ok_all = False
    record("datasets: Planetoid Cora/CiteSeer (offline raw) + GCN GPU fwd", ok_all,
           " | ".join(det))


def test_synthetic(device):
    ok_all, det = True, []
    from torch_geometric.datasets import FakeDataset, StochasticBlockModelDataset
    try:
        fds = FakeDataset(num_graphs=4, avg_num_nodes=32, avg_degree=6.0,
                          num_channels=8, num_classes=2)
        d = fds[0]
        torch.manual_seed(5)
        gcn = GCNConv(8, 4).to(device)
        o = gcn(d.x.to(device), d.edge_index.to(device))
        ok_all &= o.shape[0] == d.num_nodes and bool(torch.isfinite(o).all())
        det.append(f"Fake:N={d.num_nodes},E={d.edge_index.size(1)},out={tuple(o.shape)}")
    except Exception as e:
        det.append(f"Fake: ERROR {type(e).__name__}: {e}")
        ok_all = False
    try:
        with tempfile.TemporaryDirectory() as td:
            sbm = StochasticBlockModelDataset(
                root=td, block_sizes=[10, 10, 10],
                edge_probs=[[0.10, 0.05, 0.02],
                            [0.05, 0.10, 0.03],
                            [0.02, 0.03, 0.10]],
                num_graphs=2, num_channels=8)
            d2 = sbm[0]
            sage = SAGEConv(d2.x.size(1), 4).to(device)
            o2 = sage(d2.x.to(device), d2.edge_index.to(device))
            ok_all &= bool(torch.isfinite(o2).all())
            det.append(f"SBM:N={d2.num_nodes},E={d2.edge_index.size(1)},out={tuple(o2.shape)}")
    except Exception as e:
        det.append(f"SBM: ERROR {type(e).__name__}: {e}")
        ok_all = False
    record("datasets: FakeDataset + StochasticBlockModel (synthetic, GPU fwd)", ok_all,
           " | ".join(det))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="verify_gnn_ops_results.json")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    print(f"torch={torch.__version__} pyg={torch_geometric.__version__} "
          f"device={args.device} cuda_available={torch.cuda.is_available()}", flush=True)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("FATAL: cuda requested but unavailable", flush=True)
        sys.exit(2)

    tests = [
        ("data_batch", lambda: test_data_batch(device)),
        ("scatter", lambda: test_scatter(device)),
        ("aggr", lambda: test_aggr(device)),
        ("gcn", lambda: test_gcn(device)),
        ("sage", lambda: test_sage(device)),
        ("graph_conv", lambda: test_graph_conv(device)),
        ("gat", lambda: test_gat(device)),
        ("message_passing", lambda: test_message_passing(device)),
        ("to_dense_batch", lambda: test_to_dense_batch(device)),
        ("datasets", lambda: test_datasets(device, args.root)),
        ("synthetic", lambda: test_synthetic(device)),
    ]
    for name, fn in tests:
        try:
            fn()
        except Exception:
            record(name, False, "EXCEPTION:\n" + traceback.format_exc())

    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    print(f"\n=== SUMMARY: {n_pass}/{len(RESULTS)} PASS ===", flush=True)
    with open(args.json, "w") as f:
        json.dump({"torch": torch.__version__, "pyg": torch_geometric.__version__,
                   "device": device, "results": RESULTS}, f, indent=2)
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
