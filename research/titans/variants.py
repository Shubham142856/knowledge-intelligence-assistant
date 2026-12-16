"""Small MAG and MAL adaptations, plus segment-level selective MAC commits."""
import torch
from torch import nn
import torch.nn.functional as F

from model import MAC, read, surprise


class Sliding(MAC):
    """Dense masked reference. Compute grows quadratically despite local visibility."""
    def __init__(self, variant, **kwargs):
        super().__init__(**kwargs)
        if variant not in ('mag', 'mal'):
            raise ValueError(variant)
        self.variant = variant
        if variant == 'mag':
            del self.context
        else:
            del self.out_gate

    def forward(self, ids, adapt=True):
        b, n = ids.shape
        p = self.prefix.shape[0]
        pos = torch.arange(n, device=ids.device) % self.segment
        x = torch.cat((self.prefix.expand(b, -1, -1),
                       self.embed(ids) + self.position[pos]), dim=1)
        w, m = self.start(b)
        q = F.normalize(self.q(x), dim=-1)
        k = F.normalize(self.k(x), dim=-1)
        v = F.silu(self.v(x))
        ctrl = self.controls(x).sigmoid()
        reads = []
        for i in range(x.size(1)):
            sl = slice(i, i + 1)
            if adapt:
                decay, retain, rate = ctrl[:, sl].chunk(3, -1)
                g = surprise(k[:, sl], v[:, sl], w)
                m = tuple(.95 * retain * old - .05 * rate * grad
                          for old, grad in zip(m, g))
                w = tuple((1 - .1 * decay) * old + delta for old, delta in zip(w, m))
            reads.append(read(q[:, sl], w))
        memory = torch.cat(reads, 1)
        z = x if self.variant == 'mag' else x + self.context(memory)
        t = torch.arange(n + p, device=x.device)
        distance = t[:, None] - t[None, :]
        mask = (distance < 0) | ((distance >= self.segment) & (t[None, :] >= p))
        att, _ = self.attn(F.normalize(self.attn_q(z), dim=-1),
                           F.normalize(self.attn_k(z), dim=-1),
                           self.attn_v(z), attn_mask=mask, need_weights=False)
        if self.variant == 'mag':
            att = att * self.out_gate(memory).sigmoid()
        return self.head(self.norm(z + att)[:, p:])

    def step(self, *args, **kwargs):
        raise NotImplementedError("Sliding variants require full sequences")


def select(old, candidate, gate):
    return tuple(tuple(a + gate * (b - a) for a, b in zip(left, right))
                 for left, right in zip(old, candidate))


class Selective(MAC):
    """Compute each candidate normally. Only selected state survives the boundary."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.policy = nn.Sequential(nn.Linear(self.embed.embedding_dim + 2, 16),
                                    nn.SiLU(), nn.Linear(16, 1))

    def run(self, ids, override=None, intervene=None, explore=None):
        parts = ids.split(self.segment, 1)
        state = self.start(len(ids))
        scores, decisions = [], []
        for i, part in enumerate(parts):
            logits, proposed = self.step(part, state)
            if i == len(parts) - 1:
                break
            # The decision affects only later segments. No future inputs or labels.
            change = [(a - b).square().mean((1, 2)) for a, b in zip(proposed[0], state[0])]
            features = torch.cat((self.embed(part).mean(1), torch.stack(change, 1)), 1)
            score = self.policy(features.detach()).squeeze(1)
            prob = score.sigmoid()
            # Sample only during explicitly requested training exploration.
            if explore is not None:
                hard = (explore[:, i] < .1 + .8 * prob).float()
            else:
                hard = (score >= 0).float()
            gate = hard + (prob - prob.detach())
            if override is not None:
                gate = override[:, i]
            if intervene is not None and i == intervene[0]:
                gate = torch.full_like(gate, float(intervene[1]))
            state = select(state, proposed, gate[:, None, None])
            scores.append(score)
            decisions.append(gate.detach())
        return logits[:, -1], torch.stack(scores, 1), torch.stack(decisions, 1)

    def forward(self, ids, adapt=True):
        if not adapt:
            return super().forward(ids, False)[:, -1]
        return self.run(ids)[0]

    @torch.no_grad()
    def utility(self, ids, labels, index, plan=None):
        # Training teacher only. Hold every other commit decision fixed.
        if plan is None:
            _, _, plan = self.run(ids)
        def cost(commit):
            pred = self.run(ids, override=plan, intervene=(index, commit))[0]
            return F.cross_entropy(pred, labels, reduction='none')
        return cost(False) - cost(True)
