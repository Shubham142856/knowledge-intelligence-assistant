"""KIA record recall. Structured fields in, learned ten-class readout out."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from retention import pairs


class RecordMemory(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.entity = nn.Embedding(32, width)
        self.key = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.priority = nn.Linear(2, 1, bias=False)
        self.value = nn.Embedding(10, width)
        self.decoder = nn.Linear(width, 10)

    def forward(self, rows, query, hide=None):
        entity, version, approved, value = rows.unbind(-1)
        k = self.key(self.entity(entity))
        q = self.query(self.entity(query))
        match = (k * q[:, None]).sum(-1) / k.size(-1)**.5
        if hide == 'query':
            match = torch.zeros_like(match)
        if hide == 'approval':
            approved = torch.zeros_like(approved)
        meta = torch.stack((version.float(), approved.float()), dim=-1)
        scores = match + self.priority(meta).squeeze(-1)
        context = (scores.softmax(-1).unsqueeze(-1) * self.value(value)).sum(1)
        return self.decoder(context), scores


def target(rows, query):
    return max((r[1], i) for i, r in enumerate(rows) if r[0] == query and r[2])[1]


def sample(rng, fields, versions, held=False):
    keys = rng.sample(range(32), fields)
    query = rng.choice(keys)
    rows = []
    for key in keys:
        # Two withheld digits per key, never used anywhere with this key in training.
        choices = [d for d in range(10) if ((d-key) % 10 < 2) == held]
        flags = [rng.randrange(2) for _ in range(versions)]
        flags[rng.randrange(versions)] = 1
        for j, approved in enumerate(flags):
            rows.append((key, j+1, approved, rng.choice(choices)))
    rng.shuffle(rows)
    return rows, query


def twins(count, fields, versions, held, seed):
    rng = random.Random(seed)
    for _ in range(count):
        rows, q = sample(rng, fields, versions, held)
        i = target(rows, q)
        other = rows.copy()
        r = rows[i]
        choices = [d for d in range(10) if ((d-q) % 10 < 2) == held and d != r[3]]
        other[i] = (*r[:3], rng.choice(choices))
        yield (rows, q), (other, q)


def old_pairs(count, gap):
    for left, right, a, b in pairs(count, gap):
        block = []
        for text, label in ((left, a), (right, b)):
            rows = []
            for i in range(0, len(text)-16, 16):
                key, ver, ok, val = text[i:i+16].split()
                rows.append((ord(key)-65, int(ver[1:]), int(ok == 'ok=Y'), int(val[2:])))
            q = ord(text[-4])-65
            assert rows[target(rows, q)][3] == int(label)
            block.append((rows, q))
        yield block


def tensors(examples, device):
    gold = [target(rows, q) for rows, q in examples]
    rows, q = zip(*examples)
    values = [r[i][3] for r, i in zip(rows, gold)]
    return tuple(torch.tensor(t, device=device) for t in (rows, q, values, gold))


@torch.no_grad()
def evaluate(net, data, device, hide=None):
    rows, q, y, idx = tensors([item for pair in data for item in pair], device)
    logits, scores = net(rows, q, hide)
    pred = logits.argmax(-1)
    hit = pred.eq(y).view(-1, 2)
    return dict(pairs=len(hit), correct=int(hit.sum()), both=int(hit.all(1).sum()),
                changed=int(pred[::2].ne(pred[1::2]).sum()),
                retrieved=int(scores.argmax(-1).eq(idx).sum()),
                histogram=pred.bincount(minlength=10).tolist())


def train(seed, device, out, auxiliary=True):
    torch.manual_seed(seed)
    net = RecordMemory().to(device)
    # Larger step for the two scalar metadata weights.
    opt = torch.optim.Adam([{'params': [p for n,p in net.named_parameters()
                                        if not n.startswith('priority.')], 'lr': .005},
                            {'params': net.priority.parameters(), 'lr': .05}])
    report = dict(seed=seed, auxiliary=auxiliary, device=device,
                  parameters=sum(p.numel() for p in net.parameters()), stages={})
    for stage, fields, versions, steps in [('single',1,1,100), ('binding',4,1,150),
                                           ('revision',4,3,300)]:
        rng = random.Random(f'phase4-{stage}-{seed}')
        net.train()
        for _ in range(steps):
            batch = [sample(rng, fields, versions) for _ in range(32)]
            rows, q, y, idx = tensors(batch, device)
            logits, scores = net(rows, q)
            loss = F.cross_entropy(logits, y)
            if auxiliary:
                loss = loss + .5 * F.cross_entropy(scores, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        net.eval()
        report['stages'][stage] = evaluate(net, twins(256, fields, versions, True, stage), device)
    report['tests'] = {f'legacy{g}': evaluate(net, old_pairs(64, g), device)
                       for g in (0, 4, 8)}
    for hide in (None, 'query', 'approval'):
        report['tests'][hide or 'full'] = evaluate(net, twins(256, 8, 3, True, 'stress'), device, hide)
    name = f"record-{seed}-{int(auxiliary)}"
    torch.save(net.state_dict(), out / (name + '.pt'))
    (out / (name + '.json')).write_text(json.dumps(report, indent=2))
    print('RESULT', json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--out', type=Path, default=Path('phase4'))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for aux in (False, True):
        train(args.seed, 'cuda' if args.gpu else 'cpu', args.out, aux)
