#!/usr/bin/env python3
"""Demo: offline Cora graph + GCN forward/backward on Mars GPU (pyg-mars).

数据集路径：Planetoid Cora raw 文件预置于 <root>/Planetoid/Cora/raw/
（kimiyoung/planetoid 的 ind.cora.* 8 文件；process() 离线完成，无需外网）。

运行（真机，需先 export HPCC_PATH=/opt/hpcc）：
  python mars/tests/demo_cora_gcn.py --root <datasets_root> --device cuda
"""

import argparse
import os

import torch

from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="datasets root (含 Planetoid/)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f"device: {device}")

    dataset = Planetoid(os.path.join(args.root, "Planetoid"), "Cora")
    data = dataset[0].to(device)
    print(f"Cora: nodes={data.num_nodes} edges={data.edge_index.size(1)} "
          f"features={data.x.size(1)} classes={dataset.num_classes}")

    torch.manual_seed(42)
    conv1 = GCNConv(dataset.num_features, 16).to(device)
    conv2 = GCNConv(16, dataset.num_classes).to(device)
    opt = torch.optim.Adam(list(conv1.parameters()) + list(conv2.parameters()),
                           lr=0.01, weight_decay=5e-4)

    train_mask, val_mask = data.train_mask.to(device), data.val_mask.to(device)

    def forward():
        x, ei = data.x, data.edge_index
        x = F.relu(conv1(x, ei))
        x = F.dropout(x, p=0.5, training=conv1.training)
        return conv2(x, ei)

    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        out = forward()
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        opt.step()
        with torch.no_grad():
            acc = (out[val_mask].argmax(-1) == data.y[val_mask]).float().mean().item()
        print(f"epoch {epoch:02d} | loss {loss.item():.4f} | val acc {acc:.4f}")

    # GPU-vs-CPU 一致性（同权重前向）
    with torch.no_grad():
        o_gpu = F.relu(conv1(data.x, data.edge_index))
        conv1_cpu = GCNConv(dataset.num_features, 16)
        conv1_cpu.load_state_dict({k: v.cpu() for k, v in conv1.state_dict().items()})
        o_cpu = F.relu(conv1_cpu(data.x.cpu(), data.edge_index.cpu())).to(device)
    diff = (o_gpu - o_cpu).abs().max().item()
    print(f"GCN layer GPU-vs-CPU max abs diff: {diff:.3e}")
    print("DEMO OK")


if __name__ == "__main__":
    main()