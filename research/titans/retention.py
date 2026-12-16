"""Train with the Phase 2 distribution. Test if changing one approved byte changes recall."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import MAC
from multiscale import DualMAC
from pilot import batch, episode, exact

MODES = ('mac', 'matched', 'dual')


def counterfactual(text, label, replacement):
    """Intervene only on the highest approved revision of the requested key."""
    if replacement == label or exact(text) != label:
        raise ValueError('Expected a changed answer and a valid original')
    starts = [i for i in range(0, len(text)-16, 16)
              if text[i] == text[-4] and 'ok=Y' in text[i:i+16]]
    i = max(starts, key=lambda j: int(text[j+3]))
    pos = text.index('x=', i, i+16) + 2
    changed = text[:pos] + replacement + text[pos+1:]
    if exact(changed) != replacement:
        raise ValueError('Intervention failed')
    return changed


def pairs(count, gap):
    rng = random.Random(f'paired-v1-{gap}')
    for _ in range(count):
        text, label = episode(rng, gap)
        # Exclude other values for this key, preserving distinctness.
        used = {text[i:i+16].split('x=')[1][0] for i in range(0, len(text)-16, 16)
                if text[i] == text[-4]}
        new = rng.choice([d for d in '0123456789' if d not in used])
        yield text, counterfactual(text, label, new), label, new


@torch.no_grad()
def evaluate(net, device, count, size, gap):
    net.eval()
    rows = list(pairs(count, gap))
    modes = ['mixed', 'fast', 'slow'] if isinstance(net, DualMAC) else ['mac']
    summary = {}
    for mode in modes:
        total = correct = both = changed = 0
        for j in range(0, count, size):
            block = rows[j:j + size]
            ids = torch.tensor([list(t.encode()) for row in block for t in row[:2]],
                               device=device)
            gold = torch.tensor([ord(t) for row in block for t in row[2:]], device=device)
            logits = (net(ids) if mode == 'mac' else net(ids, mode=mode))[:, -1]
            total += F.cross_entropy(logits, gold, reduction='sum').item()
            pred = logits.argmax(1)
            hits = pred.eq(gold).view(-1, 2)
            correct += int(hits.sum())
            both += int(hits.all(1).sum())
            changed += int(pred[::2].ne(pred[1::2]).sum())
        summary[mode] = dict(accuracy=correct/(2*count), both_correct=both/count,
                             prediction_changed=changed/count, nll=total/(2*count))
    return dict(gap=gap, pairs=count, results=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--pairs', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--out', type=Path, default=Path('phase3'))
    a = parser.parse_args()
    if min(a.steps, a.batch, a.pairs) < 1:
        parser.error('positive counts required')
    if a.gpu and not torch.cuda.is_available():
        parser.error('GPU unavailable')
    device = 'cuda' if a.gpu else 'cpu'
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    net = (MAC() if a.mode == 'mac' else DualMAC(equal=a.mode == 'matched')).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    path = a.out / f'{a.mode}-{a.seed}'
    path.mkdir(parents=True, exist_ok=True)
    config = dict(mode=a.mode, seed=a.seed, batch=a.batch, protocol='paired-v1')
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location='cpu', weights_only=True)
        if ck['config'] != config or ck['step'] >= a.steps:
            parser.error('Incompatible checkpoint or training already complete')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        start = ck['step']
    begin = time.perf_counter()
    for step in range(start+1, a.steps+1):
        rng = random.Random(f'train-{a.seed}-{step}')
        x, y = batch(rng, a.batch, rng.choice([0, 1, 2]), device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x)[:, -1], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == a.steps:
            print(a.mode, step, loss.item(), flush=True)
            tmp = path / 'latest.tmp'
            torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(),
                            config=config, step=step), tmp)
            tmp.replace(path / 'latest.pt')
    if a.gpu:
        torch.cuda.synchronize()
    report = dict(config=config, steps=a.steps, resumed_at=start,
                  parameters=sum(p.numel() for p in net.parameters()),
                  train_seconds=time.perf_counter()-begin,
                  peak_train_bytes=torch.cuda.max_memory_allocated() if a.gpu else None,
                  device=torch.cuda.get_device_name() if a.gpu else 'cpu',
                  tests=[evaluate(net, device, a.pairs, a.batch, g) for g in (0, 4, 8)])
    output = json.dumps(report, allow_nan=False, indent=2)
    (path/'report.json').write_text(output)
    print(output)


if __name__ == '__main__':
    main()
