"""Optional CPU residual-head training on supplied unit embeddings."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from channel import unit


class Adapt(nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.map = nn.Sequential(
            nn.Linear(d, w, bias=False), nn.ReLU(), nn.Linear(w, d, bias=False)
        )

    def forward(self, x):
        return F.normalize(x + self.map(x), dim=-1)


def train(x, nclass, nper, seed, steps=60, width=64):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    head = Adapt(x.shape[1], width)
    layer = nn.Linear(x.shape[1], nclass, bias=False)
    opt = torch.optim.AdamW(
        list(head.parameters()) + list(layer.parameters()), lr=0.003, weight_decay=1e-3
    )
    labels = torch.arange(nclass).repeat_interleave(nper)
    for step in range(steps):
        z = head(x)
        logits = F.linear(z, F.normalize(layer.weight))
        loss = F.cross_entropy(24 * (logits - 0.1 * F.one_hot(labels, nclass)), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval(), [loss.item(), float((logits.argmax(1) == labels).float().mean())]


def set_gain(heads, z, gain):
    with torch.no_grad():
        t = torch.from_numpy(z)
        return unit(
            np.stack([F.normalize(t + gain * h.map(t), dim=-1).numpy() for h in heads]).astype(
                np.float64
            )
        )


def make_pool(data, heads, gain):
    cohort = set_gain(heads, data["Cohort"], gain)
    return unit(cohort.reshape(len(heads), 96, 16, -1).mean(2))
