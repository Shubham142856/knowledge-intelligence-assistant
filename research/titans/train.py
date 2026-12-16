"""Byte LM with random associative recall or user-supplied UTF-8 corpus."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from model import MAC


def batch(args, corpus, generator, device):
    n, b = args.length, args.batch
    if corpus is not None:
        start = torch.randint(len(corpus) - n, (b, 1), generator=generator)
        data = corpus[start + torch.arange(n + 1)].to(device=device, dtype=torch.long)
        return data[:, :-1], data[:, 1:]
    # Query one random earlier field after a gap. Answer is one uniform digit.
    data = torch.full((b, n + 1), 32, dtype=torch.long)
    values = torch.randint(10, (b, 4), generator=generator) + 48
    for j in range(4):
        data[:, j * 4:j * 4 + 4] = torch.tensor([65 + j, 61, 48, 59])
        data[:, j * 4 + 2] = values[:, j]
    choice = torch.randint(4, (b,), generator=generator)
    data[:, -4] = 63
    data[:, -3] = 65 + choice
    data[:, -2] = 61
    data[:, -1] = values[torch.arange(b), choice]
    data = data.to(device)
    target = torch.full_like(data[:, 1:], -100)
    target[:, -1] = data[:, -1]
    return data[:, :-1], target


def loss_fn(logits, target):
    return F.cross_entropy(logits.flatten(0, 1), target.flatten())


@torch.no_grad()
def evaluate(model, args, valid, device):
    rng = torch.Generator().manual_seed(81003)
    totals = {True: [0., 0], False: [0., 0]}
    count = 0
    for _ in range(args.eval_batches):
        x, y = batch(args, valid, rng, device)
        count += int((y != -100).sum())
        for mode, stats in totals.items():
            logits = model(x, adapt=mode)
            stats[0] += loss_fn(logits, y).item()
            stats[1] += int((logits.argmax(-1) == y).sum())
    return {name: dict(bits_per_target=loss / args.eval_batches / math.log(2),
                       accuracy=hits / count, targets=count)
            for name, (loss, hits) in zip(('adaptive', 'frozen'), totals.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--out', type=Path, default=Path('run'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--length', type=int, default=48)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--every', type=int, default=100)
    parser.add_argument('--eval-batches', type=int, default=16)
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--require-gpu', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.batch, args.every, args.eval_batches) < 1 or args.length < 35:
        parser.error('Use positive counts and at least 35 input bytes')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.require_gpu and device != 'cuda':
        parser.error('Enable a Kaggle GPU accelerator before training')
    if device == 'cpu':
        torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    train = valid = None
    digest = 'recall-v1'
    if args.corpus:
        raw = args.corpus.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        cut = int(len(raw) * 0.9)
        if len(raw) - cut <= args.length:
            parser.error('Corpus validation tail needs more than --length bytes')
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        train, valid = buf[:cut], buf[cut:]
    model = MAC().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    config = dict(data=digest, seed=args.seed, length=args.length,
                  batch=args.batch, frozen=args.frozen)
    start = 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved['config'] != config:
            parser.error('Mismatched data, seed, batch, length or training mode')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['rng'])
        start = saved['step']
    if start >= args.steps:
        parser.error('--steps must exceed the resumed step')
    args.out.mkdir(parents=True, exist_ok=True)
    print(config, torch.__version__, device, sum(p.numel() for p in model.parameters()))
    for step in range(start + 1, args.steps + 1):
        x, y = batch(args, train, rng, device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x, adapt=not args.frozen), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % args.every == 0 or step == args.steps:
            model.eval()
            metrics = evaluate(model, args, valid, device)
            model.train()
            row = dict(step=step, config=config, train_loss=loss.item(), **metrics)
            print(json.dumps(row, allow_nan=False), flush=True)
            with (args.out / 'metrics.jsonl').open('a') as f:
                print(json.dumps(row, allow_nan=False), file=f)
            tmp = args.out / 'latest.tmp'
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            step=step, rng=rng.get_state(), config=config), tmp)
            tmp.replace(args.out / 'latest.pt')


if __name__ == '__main__':
    main()
