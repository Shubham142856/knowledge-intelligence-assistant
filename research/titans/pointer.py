"""Privileged structured-input positive control on the paired revision benchmark."""
import json
import random
import torch
from torch import nn
import torch.nn.functional as F

from pilot import batch
from retention import evaluate


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.rank.weight)

    def forward(self, ids, hide_approval=False):
        # Uses fixed schema positions and query-key equality, never the target.
        rows = ids[:, :-16].reshape(len(ids), -1, 16)
        match = rows[:, :, 0].eq(ids[:, -4, None])
        revision = rows[:, :, 3] - ord('0')
        approved = rows[:, :, 8].eq(ord('Y'))
        if hide_approval:
            approved = torch.zeros_like(approved)
        features = torch.stack((match, revision, approved), -1).float()
        probs = self.rank(features).squeeze(-1).softmax(-1)
        copied = probs.new_zeros(len(ids), 256).scatter_add(1, rows[:, :, 12], probs)
        return copied.clamp_min(1e-12).log().unsqueeze(1)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(42)
    for hide in (False, True):
        net = Pointer()
        opt = torch.optim.Adam(net.parameters(), lr=.1)
        for step in range(1, 101):
            rng = random.Random(f'train-42-{step}')
            x, y = batch(rng, 8, rng.choice([0, 1, 2]), 'cpu')
            loss = F.cross_entropy(net(x, hide)[:, -1], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if hide:
            with torch.no_grad():
                net.rank.weight[0, 2] = 0.
        results = [evaluate(net, 'cpu', 64, 8, gap) for gap in (0, 4, 8)]
        for test in results:
            test['results']['pointer'] = test['results'].pop('mac')
        print(json.dumps(dict(hidden_approval=hide, weights=net.rank.weight.tolist(), tests=results)))
