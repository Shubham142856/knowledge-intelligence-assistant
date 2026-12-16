"""Small causal Titans MAC reference for KIA. PyTorch >= 2.5.1."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class Projection(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        self.conv = nn.Conv1d(d, d, 3, groups=d)

    def forward(self, x):
        z = self.linear(x).transpose(1, 2)
        return F.silu(self.conv(F.pad(z, (2, 0))).transpose(1, 2))


def read(q, weights):
    a, b = weights
    return F.silu(q @ a) @ b


def surprise(k, v, weights):
    """Per-stream exact gradient of ||M(k)-v||^2. Keep graph for outer loss."""
    a, b = weights
    z = k @ a
    s = z.sigmoid()
    h = z * s
    error = 2 * (h @ b - v)
    dz = (error @ b.transpose(-1, -2)) * s * (1 + z * (1 - s))
    return k.transpose(-1, -2) @ dz, h.transpose(-1, -2) @ error


class MAC(nn.Module):
    def __init__(self, d=64, memory=24, segment=16, heads=4, persistent=4):
        super().__init__()
        self.segment = segment
        self.embed = nn.Embedding(256, d)
        self.position = nn.Parameter(torch.randn(segment, d) * 0.02)
        self.prefix = nn.Parameter(torch.randn(persistent, d) * 0.02)
        self.initial = nn.ParameterList([
            nn.Parameter(torch.randn(memory, memory) / math.sqrt(memory))
            for _ in range(2)
        ])
        self.q, self.k, self.v = [nn.Linear(d, memory) for _ in range(3)]
        self.context = nn.Linear(memory, d, bias=False)
        self.attn_q, self.attn_k, self.attn_v = [Projection(d) for _ in range(3)]
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.controls = nn.Linear(d, 3)
        self.out_gate = nn.Linear(memory, d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256))

    def start(self, batch):
        w = tuple(p.expand(batch, -1, -1) for p in self.initial)
        return w, tuple(torch.zeros_like(p) for p in w)

    def step(self, ids, state, adapt=True):
        """Process one segment. Pass returned state only within the same streams."""
        batch, n = ids.shape
        w, momentum = state
        x = self.embed(ids) + self.position[:n]
        history = self.context(read(F.normalize(self.q(x), dim=-1), w))
        prefix = self.prefix.expand(batch, -1, -1)
        z = torch.cat((prefix, history, x), dim=1)
        # Prefix memory reads depend on current tokens. Mask future reads too.
        times = torch.arange(n, device=x.device)
        times = torch.cat((times.new_full((prefix.size(1),), -1), times, times))
        mask = times[None, :] > times[:, None]
        mask |= torch.ones_like(mask).triu(1)
        # Separate convolutions prevent the end of history leaking into x[0].
        def project(layer):
            return torch.cat([layer(t) for t in (prefix, history, x)], dim=1)
        att, _ = self.attn(F.normalize(project(self.attn_q), dim=-1),
                           F.normalize(project(self.attn_k), dim=-1),
                           project(self.attn_v), attn_mask=mask, need_weights=False)
        y = self.norm(x + att[:, -n:])
        keys = F.normalize(self.k(y), dim=-1)
        values = F.silu(self.v(y))
        queries = F.normalize(self.q(y), dim=-1)
        controls = self.controls(y).sigmoid()
        outputs = []
        for i in range(n):
            sl = slice(i, i + 1)
            if adapt:
                forget, retain, rate = controls[:, sl].chunk(3, dim=-1)
                grad = surprise(keys[:, sl], values[:, sl], w)
                momentum = tuple(0.95 * retain * m - 0.05 * rate * g
                                 for m, g in zip(momentum, grad))
                w = tuple((1 - 0.1 * forget) * p + m for p, m in zip(w, momentum))
            outputs.append(read(queries[:, sl], w))
        gate = self.out_gate(torch.cat(outputs, dim=1)).sigmoid()
        return self.head(x + y * gate), (w, momentum)

    def forward(self, ids, adapt=True):
        state = self.start(ids.size(0))
        logits = []
        for part in ids.split(self.segment, dim=1):
            out, state = self.step(part, state, adapt)
            logits.append(out)
        return torch.cat(logits, dim=1)
