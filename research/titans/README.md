# KIA · Titans MAC experiment

This directory is independent of FastAPI and Qdrant. No checkpoint ships here.
The original KIA path reconstructs embeddings using Huber loss and a stateful SGD
optimizer. Its MAC wrapper reads under no_grad. Replacing that code in place would
break the 384-dimensional retrieval interface and risk cross-user history.

## Kaggle

Import KIA_Titans.ipynb in a fresh notebook, select a GPU and run all.
The notebook embeds the Python files and uses preinstalled PyTorch (target 2.5.1+).
No network or secrets are needed. Save a version to persist /kaggle/working/kia_mac.
If memory is tight, halve batch size. Use a fresh run directory after changing settings.

## Local checks and training

From research/titans with Python 3.11 and PyTorch installed:

    python -m unittest -v test_mac
    python train.py --steps 2 --batch 2 --eval-batches 1 --out smoke
    python train.py --steps 3 --batch 2 --eval-batches 1 --resume smoke/latest.pt --out smoke
    python train.py --steps 300 --out adaptive
    python train.py --steps 300 --frozen --out control
    python train.py --corpus public.txt --length 128 --batch 8 --steps 1000 --out text

Each directory holds latest.pt (model, optimizer, step, config and training RNG)
and metrics.jsonl. Resume with the original flags and a larger total step count.
Use only trusted checkpoints. For inference in eval/no_grad, instantiate MAC(),
load the model key from torch.load(path, map_location="cpu", weights_only=True),
then call model(input_byte_ids) for next-byte logits. Forward resets each batch.
Use start(batch) and step(ids, state) for consecutive full segments within a single
stream, followed by an optional short final segment. Discard state at boundaries.
Never share live state across users. No online changes are written to model parameters.

## What is implemented

[Titans v1](https://arxiv.org/html/2501.00663v1), sections 3 and 4.1.
A two-matrix SiLU memory has per-stream fast weights. The inner squared-error
gradient is explicit and differentiable. Learned token-dependent decay, momentum
and step size update these weights even under no_grad. Outer AdamW learns the
initialization, attention, projections, controls and persistent tokens through
the unrolled updates. MAC reads from the previous segment, concatenates persistent
tokens, history and current inputs, then writes attention outputs and gates the
result with a fresh read (equations 21–25). Per-position history masks and separate
causal convolutions prevent future reads leaking into earlier logits.

This is a small adaptation, not a scale reproduction. One block, width 64, memory
width 24, four heads, four persistent tokens and 16-byte windows. It uses bounded
gates, local positions, attention-side depthwise convolutions, a projected sigmoid
output gate and exact sequential updates instead of a parallel scan. No MAG, MAL,
long-context scaling claim or pretrained general language capability.

## Interpretation

In recall mode four random field values precede a query in a later segment.
Only the final digit contributes to the loss. Digits are uniform, so a constant
digit scores 10%. The evaluation seed is fixed and distinct from the default
training seed. Random examples can recur. Compare adaptive/adaptive against
adaptive/frozen (same checkpoint without writes) and control/frozen (separately
trained without writes). Repeat at seeds 42, 43 and 44 before drawing conclusions.
Longer gap tests should use the same weights. For text the final 10% of bytes
are held out and the metric is bits per byte. Remove duplicates before splitting.
The synthetic task provides no evidence of document QA accuracy. Before any API
integration, compare source-grounded answer quality on separate public documents
against retrieval alone and retain the citation path.
