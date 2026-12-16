"""Paired trials on synthetic versioned records with a frozen held-out test."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import MAC
from variants import Selective, Sliding


def episode(rng, gap):
    # Two fields. Valid version 2 may replace either original. Untrusted v3
    # always disagrees with the current approved value. Arrival order varies.
    rows, truth = [], {}
    for field in 'AB':
        a, b, c = rng.sample('0123456789', 3)
        revised = rng.choice([False, True])
        rows.extend([(field, 1, 'Y', a), (field, 2, 'Y' if revised else 'N', b),
                     (field, 3, 'N', c)])
        truth[field] = b if revised else a
    rng.shuffle(rows)
    field = rng.choice('AB')
    records = [f'{k} v{v} ok={ok} x={value}'.ljust(16) for k, v, ok, value in rows]
    records += [f'Z v1 ok=N x={rng.randrange(10)}'.ljust(16) for _ in range(gap)]
    return ''.join(records) + f'current {field} x='.rjust(16), truth[field]


def exact(text):
    key = text[-4]
    rows = [text[i:i+16].split() for i in range(0, len(text)-16, 16)]
    valid = [(int(v[1:]), val[-1]) for k, v, ok, val in rows
             if k == key and ok == 'ok=Y']
    return max(valid)[1]


def batch(rng, size, gap, device):
    rows = [episode(rng, gap) for _ in range(size)]
    x = torch.tensor([list(text.encode()) for text, _ in rows], device=device)
    y = torch.tensor([ord(label) for _, label in rows], device=device)
    return x, y


def build(name):
    if name == 'selective':
        return Selective()
    if name == 'mac':
        return MAC()
    return Sliding(name)


@torch.no_grad()
def score(model, args, gap, seed, device):
    rng = random.Random(seed)
    randomizer = torch.Generator().manual_seed(seed)
    hits, costs, commits = {}, {}, []
    model.eval()
    for _ in range(args.eval_batches):
        x, y = batch(rng, args.batch, gap, device)
        if isinstance(model, Selective):
            pred, _, gates = model.run(x)
            commits.append(gates.mean().item())
            # Shuffle each example's mask, preserving its exact commit count.
            order = torch.rand(gates.shape, generator=randomizer).argsort(1).to(device)
            matched = gates.gather(1, order)
            preds = {'selective': pred, 'shuffled': model.run(x, matched)[0],
                     'all': model.run(x, torch.ones_like(gates))[0]}
        else:
            preds = {'normal': model(x)[:, -1], 'frozen': model(x, False)[:, -1]}
        for mode, pred in preds.items():
            hits[mode] = hits.get(mode, 0) + int((pred.argmax(-1) == y).sum())
            costs[mode] = costs.get(mode, 0.) + F.cross_entropy(pred, y).item()
    n = args.batch * args.eval_batches
    return dict(gap=gap, n=n, accuracy={k: v/n for k, v in hits.items()},
                loss={k: v/args.eval_batches for k, v in costs.items()},
                commit_fraction=sum(commits)/len(commits) if commits else None,
                collapsed=bool(commits and (max(commits) == 0 or min(commits) == 1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['mac', 'mag', 'mal', 'selective'], required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--eval-batches', type=int, default=32)
    p.add_argument('--teacher-every', type=int, default=8)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--out', type=Path, default=Path('phase2'))
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    if min(args.batch, args.steps, args.eval_batches, args.teacher_every) < 1:
        p.error('Counts must be positive')
    if args.gpu and not torch.cuda.is_available():
        p.error('GPU requested but unavailable')
    device = 'cuda' if args.gpu else 'cpu'
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = build(args.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    path = args.out / f'{args.model}-{args.seed}'
    path.mkdir(parents=True, exist_ok=True)
    config = dict(model=args.model, seed=args.seed, batch=args.batch,
                  teacher_every=args.teacher_every, protocol='revision-v1')
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=True)
        if ck['config'] != config or ck['step'] >= args.steps:
            p.error('Mismatched configuration or target step already reached')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        start = ck['step']
    begin = time.perf_counter()
    for step in range(start+1, args.steps+1):
        model.train()
        rng = random.Random(f'train-{args.seed}-{step}')
        x, y = batch(rng, args.batch, rng.choice([0, 1, 2]), device)
        opt.zero_grad(set_to_none=True)
        if isinstance(model, Selective):
            generator = torch.Generator().manual_seed(args.seed + step)
            explore = torch.rand(len(x), x.size(1)//model.segment, generator=generator)
            pred, scores, plan = model.run(x, explore=explore.to(device))
            loss = F.cross_entropy(pred, y) + .02 * (scores.sigmoid().mean() - .6).square()
            if step % args.teacher_every == 0:
                i = rng.randrange(scores.size(1))
                utility = model.utility(x, y, i, plan)
                target = (utility * 100).sigmoid()
                loss = loss + .1 * F.binary_cross_entropy_with_logits(scores[:, i], target)
        else:
            loss = F.cross_entropy(model(x)[:, -1], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step == args.steps:
            print(step, loss.item(), flush=True)
            tmp = path / 'latest.tmp'
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                            config=config, step=step), tmp)
            tmp.replace(path / 'latest.pt')
    if args.gpu:
        torch.cuda.synchronize()
    report = dict(config=config, steps=args.steps, resumed_at=start,
                  parameters=sum(t.numel() for t in model.parameters()),
                  train_seconds=time.perf_counter()-begin,
                  peak_train_bytes=torch.cuda.max_memory_allocated() if args.gpu else None,
                  device=torch.cuda.get_device_name() if args.gpu else 'cpu',
                  torch=str(torch.__version__),
                  tests=[score(model, args, gap, 720984569+gap, device) for gap in (0, 4)])
    result = json.dumps(report, indent=2, allow_nan=False)
    (path / 'report.json').write_text(result)
    print(result)


if __name__ == '__main__':
    main()
