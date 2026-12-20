"""Synthetic dual trace learner. PyTorch only. No file writes or external data."""
import json
import torch
from torch import nn
import torch.nn.functional as fn


def step(w, h, x, y, rates, valid):
    eta, beta, decay = [a[:, None, None] for a in rates.unbind(-1)]
    residual = y - (w @ x.unsqueeze(-1)).squeeze(-1)
    velocity = beta*h + eta*residual.unsqueeze(-1)*x.unsqueeze(1)
    gate = valid[:, None, None]
    return torch.where(gate, (1-decay)*w+velocity, w), torch.where(gate, velocity, h)


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 6))

    def forward(self, X, Y, accepted, query, learned=True):
        batch, length, width = X.shape
        zero = X.new_zeros(batch, Y.size(-1), width)
        fast = slow = (zero, zero)
        for t in range(length):
            x, y = X[:, t], Y[:, t]
            if learned:
                a, b = [(w @ x.unsqueeze(-1)).squeeze(-1) for w, _ in (fast, slow)]
                inputs = torch.stack([torch.log1p((a-y).square().sum(-1)),
                                      torch.log1p((b-y).square().sum(-1)),
                                      (a-b).abs().mean(-1)], dim=-1)
                raw = self.gate(inputs).sigmoid()
                rates = raw * X.new_tensor([1,.8,.1,.35,.8,.02])
            else:
                rates = X.new_tensor([1,0,0,.2,.5,.001]).expand(batch,-1)
            fast = step(*fast, x, y, rates[:, :3], accepted[:, t])
            slow = step(*slow, x, y, rates[:, 3:], accepted[:, t])
        return ((.75*fast[0]+.25*slow[0]) @ query.unsqueeze(-1)).squeeze(-1)


def episodes(seed, n, gap, device, width=8):
    # Query ID 0. Two twins differ only at the confirmed correction.
    g = torch.Generator().manual_seed(seed)
    keys = torch.randint(2, (n, 32, width), generator=g).float().mul(2).sub(1)/width**.5
    order = torch.rand(n,4,generator=g).argsort(-1)
    old, left, right = order[:,0], order[:,1], order[:,2]
    indices = torch.randint(1,32,(n,gap+3),generator=g)
    indices[:, :2] = 0
    indices[:, -1] = 0
    labels = torch.randint(4,(n,gap+3),generator=g)
    labels[:,0] = labels[:,-1] = old
    X = keys[torch.arange(n)[:,None], indices].repeat_interleave(2,0)
    labels = labels.repeat_interleave(2,0)
    truth = torch.stack((left,right),1).flatten()
    labels[:,1] = truth
    valid = torch.ones_like(labels, dtype=torch.bool)
    valid[:,-1] = False
    return tuple(v.to(device) for v in (X,fn.one_hot(labels,4).float(),valid,X[:,0],truth))


def train(steps=40, device="cpu"):
    torch.manual_seed(71)
    model = Dual().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    losses = []
    for i in range(steps):
        *inputs, truth = episodes(10000+i,8,i%5,device)
        loss = fn.cross_entropy(4*model(*inputs),truth)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    result = dict(torch=str(torch.__version__), device=device, steps=steps,
                  params=sum(p.numel() for p in model.parameters()),
                  first_loss=losses[0], last_loss=losses[-1], pairs_per_gap=128)
    with torch.no_grad():
        for gap in (0,4,8,16):
            *inputs, truth = episodes(900000+gap,128,gap,device)
            for learned in (False,True):
                logits = model(*inputs, learned=learned)
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite predictions")
                correct = logits.argmax(-1).eq(truth).reshape(-1,2).all(-1)
                result[f"{'learned' if learned else 'fixed'}_{gap}"] = int(correct.sum())
    print("NEURAL_RESULT", json.dumps(result))
    return model, result


if __name__ == "__main__":
    torch.set_num_threads(1)
    train()
