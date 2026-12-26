#!/usr/bin/env python3
"""pyg-mars perf baseline (GNN conv forward latency, GPU vs CPU)."""
import statistics
import time

import torch
import torch_geometric
from torch_geometric.nn import GCNConv, SAGEConv

print("torch_geometric", torch_geometric.__version__, "cuda", torch.cuda.is_available())
N, F, E = 20000, 128, 200000
g = torch.Generator().manual_seed(42)
x = torch.randn(N, F, generator=g)
edge_index = torch.randint(0, N, (2, E), generator=g)

def med(fn, iters=10):
    for _ in range(3):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

for name, ctor in (("GCNConv", GCNConv), ("SAGEConv", SAGEConv)):
    conv = ctor(F, F)
    t_cpu = med(lambda: conv(x, edge_index))
    if torch.cuda.is_available():
        conv_g = ctor(F, F).cuda()
        x_g, ei_g = x.cuda(), edge_index.cuda()
        t_gpu = med(lambda: conv_g(x_g, ei_g))
        print(f"{name}: cpu={t_cpu:.2f} ms gpu={t_gpu:.2f} ms speedup={t_cpu/t_gpu:.2f}x")
    else:
        print(f"{name}: cpu={t_cpu:.2f} ms")
print("PYG_PERF_OK")
