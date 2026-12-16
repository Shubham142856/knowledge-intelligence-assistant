"""Two timescales for segment-boundary fast weights and their momentum."""
import torch
from torch import nn

from model import MAC
from variants import select


class DualMAC(MAC):
    """Shared candidate, two independent traces. Each step consumes a full segment."""
    def __init__(self, equal=False, **kwargs):
        super().__init__(**kwargs)
        self.equal = equal
        width = self.embed.embedding_dim
        self.consolidate = nn.Linear(width, 2)
        self.mix = nn.Linear(width, 1)

    def start(self, batch):
        base = super().start(batch)
        # No in-place writes. Both traces share the learnable initial memory.
        return base, base

    def rates(self, segment):
        u = self.consolidate(segment).sigmoid()
        if self.equal:
            # Same number of projections, shared rate range (matched control).
            return .35 + .30 * u
        return torch.cat((.70 + .30 * u[:, :1], .30 * u[:, 1:]), 1)

    def step(self, ids, state, adapt=True, mode='mixed'):
        fast, slow = state
        # Only the first available byte can choose the incoming state.
        fraction = self.mix(self.embed(ids[:, :1])).sigmoid()
        if mode == 'slow':
            fraction = torch.zeros_like(fraction)
        elif mode == 'fast':
            fraction = torch.ones_like(fraction)
        elif mode != 'mixed':
            raise ValueError(mode)
        incoming = select(slow, fast, fraction)
        logits, candidate = super().step(ids, incoming, adapt)
        if not adapt:
            return logits, state
        # Later bytes affect the NEXT segment only.
        rates = self.rates(self.embed(ids).mean(1))
        f, s = rates[:, :1, None], rates[:, 1:, None]
        return logits, (select(fast, candidate, f), select(slow, candidate, s))

    def forward(self, ids, adapt=True, mode='mixed'):
        state = self.start(ids.size(0))
        out = []
        for part in ids.split(self.segment, 1):
            y, state = self.step(part, state, adapt, mode)
            out.append(y)
        return torch.cat(out, 1)
