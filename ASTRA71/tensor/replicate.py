"""Paired training and held-out data seeds. Explicitly separated from initial pilot."""
import json
import statistics
import torch
from torch import nn
from torch.nn import functional as F
from learner import Dual, episodes


def fit(seed, horizon, device):
    torch.manual_seed(seed)
    model = Dual().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for i in range(100):
        *inputs, truth = episodes(100000+seed*100+i, 8, i % (horizon+1), device)
        loss = F.cross_entropy(4*model(*inputs), truth)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def compare(short, mixed, data_seed, gap, device):
    *inputs, truth = episodes(8000000+data_seed*100+gap,128,gap,device)
    x, y, mask, q = inputs
    predictions = {}
    for name, model, learned in [("fixed",short,False),("short",short,True),("mixed",mixed,True)]:
        logits = model(x, y, mask, q, learned)
        if not torch.isfinite(logits).all():
            raise ValueError("invalid scores")
        altered = y.clone()
        altered[:, -1] = altered[:, -1].roll(1, -1)
        torch.testing.assert_close(model(x, altered, mask, q, learned), logits)
        predictions[name] = logits.argmax(-1).eq(truth).reshape(-1,2).all(-1)
    counts = {k: int(v.sum()) for k,v in predictions.items()}
    for k in ("short", "mixed"):
        counts[k+"_wins"] = int((predictions[k] & ~predictions["fixed"]).sum())
        counts[k+"_losses"] = int((~predictions[k] & predictions["fixed"]).sum())
    return counts


def replicate(device="cpu"):
    results = {}
    for seed in (101,102,103):
        short = fit(seed,4,device)
        mixed = fit(seed,16,device)
        results[seed] = {gap: compare(short,mixed,seed+200,gap,device)
                         for gap in (0,4,8,16,32)}
    print("REPLICATION", json.dumps(results))
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    replicate()
