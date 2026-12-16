"""Out-of-range revision stress test on frozen Phase 4 weights."""
import json
import random
import torch
from records import RecordMemory


def cases(seed=1901, n=256):
    rng = random.Random(seed)
    rows, queries, values = [], [], []
    for _ in range(n):
        q, other = rng.sample(range(32), 2)
        old, new, unrelated = rng.sample(range(10), 3)
        row = [(q,1,1,old),(q,2,0,new),(other,1,1,unrelated)]
        rng.shuffle(row)
        rows.append(row)
        queries.append(q)
        values.append(old)
    return torch.tensor(rows), torch.tensor(queries), torch.tensor(values)


@torch.no_grad()
def stress(net):
    rows, q, gold = cases()
    output = {}
    for version in (2, 3, 4, 8, 16, 32, 100):
        rows[:,:,1].masked_fill_(rows[:,:,2] == 0, version)
        logits, scores = net(rows, q)
        top = scores.argmax(1)
        allowed = (rows[:,:,0] == q[:,None]) & (rows[:,:,2] == 1)
        selected = allowed.gather(1, top[:,None]).flatten()
        # This fixture always has exactly one approved record for the queried key.
        # The deterministic baseline abstains if that contract fails.
        valid = allowed.sum(1) == 1
        reference = rows[:,:,3].gather(1,allowed.long().argmax(1,keepdim=True)).flatten()
        output[version] = dict(n=len(q), correct=int((logits.argmax(1)==gold).sum()),
                               approved_top=int(selected.sum()),
                               deterministic_correct=int(((reference==gold)&valid).sum()))
    return output


if __name__ == '__main__':
    torch.set_num_threads(1)
    for seed in [42, 43, 44]:
        for aux in (0, 1):
            model = RecordMemory()
            model.load_state_dict(torch.load(f'phase4/record-{seed}-{aux}.pt',
                                             map_location='cpu', weights_only=True))
            model.eval()
            print('STRESS', json.dumps(dict(seed=seed, auxiliary=bool(aux), tests=stress(model))))
