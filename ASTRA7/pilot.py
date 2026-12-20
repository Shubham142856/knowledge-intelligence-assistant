"""Paired online associative recall. Python standard library only."""
import csv
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

SEEDS = (42, 43, 44)
GAPS = (0, 4, 8, 16)
METHODS = ("last", "fifo", "delta", "hybrid", "no_write", "ungated", "exact")
WIDTH = 8
CLASSES = 4


def twins(seed, gap, index):
    rng = random.Random(f"{seed}/{gap}/{index}")
    key = rng.randrange(32)
    old, a, b = rng.sample(range(CLASSES), 3)
    others = [k for k in range(32) if k != key]
    tail = [(rng.choice(others), rng.randrange(CLASSES), True) for _ in range(gap)]
    tail.insert(rng.randrange(gap + 1), (key, old, False))
    return key, old, [([(key, old, True), (key, value, True)] + tail, value)
                      for value in (a, b)]


def features(seed):
    rng = random.Random(seed)
    return [[rng.choice((-1, 1)) / WIDTH**0.5 for _ in range(WIDTH)]
            for _ in range(32)]


def read(weights, x):
    return [sum(a*b for a, b in zip(row, x)) for row in weights]


def predict(method, events, key, vectors):
    if method not in METHODS:
        raise ValueError(method)
    cache = []
    weights = [[0.0]*WIDTH for _ in range(CLASSES)]
    updates = 0
    for k, v, confirmed in events:
        if not confirmed and method != "ungated":
            continue
        if method in ("last", "fifo", "hybrid", "exact"):
            cache.append((k, v))
            if method != "exact":
                cache = cache[-(1 if method == "last" else 8):]
        if method in ("delta", "hybrid", "ungated"):
            x = vectors[k]
            for c, y in enumerate(read(weights, x)):
                error = float(c == v) - y
                for j in range(WIDTH):
                    weights[c][j] += error*x[j]
            updates += 1
    for k, value in reversed(cache):
        if k == key:
            return value, updates
    if method in ("last", "fifo", "exact", "no_write"):
        return None, updates
    scores = read(weights, vectors[key])
    return max(range(CLASSES), key=scores.__getitem__), updates


def evaluate(n=64):
    for seed in SEEDS:
        vectors = features(seed)
        for gap in GAPS:
            for i in range(n):
                key, old, pair = twins(seed, gap, i)
                for method in METHODS:
                    start = time.perf_counter_ns()
                    outputs = [predict(method, events, key, vectors) for events, _ in pair]
                    ns = time.perf_counter_ns() - start
                    guesses = [p for p, _ in outputs]
                    truth = [v for _, v in pair]
                    yield dict(seed=seed, gap=gap, family=i, method=method,
                               target=key, old=old, truth=truth, predictions=guesses,
                               both=int(guesses == truth), stale=guesses.count(old),
                               abstain=guesses.count(None), updates=sum(u for _, u in outputs),
                               ns_pair=ns)


def summarize(rows):
    result = {}
    for method in METHODS:
        result[method] = {}
        for gap in GAPS:
            sample = [r for r in rows if r["method"] == method and r["gap"] == gap]
            result[method][gap] = {
                **{k: sum(r[k] for r in sample) for k in ("both", "stale", "abstain", "updates")},
                "pairs": len(sample),
                "median_ns": statistics.median(r["ns_pair"] for r in sample)}
    return result


def comparison(rows):
    # Resample matched families within seed and gap, conditional on these projections.
    rng = random.Random(700)
    groups = {}
    for r in rows:
        if r["gap"] >= 8 and r["method"] in ("hybrid", "fifo"):
            block = groups.setdefault((r["seed"], r["gap"]), {})
            block.setdefault(r["family"], {})[r["method"]] = r["both"]
    diffs = [[a["hybrid"] - a["fifo"] for a in block.values()] for block in groups.values()]
    count = sum(map(len, diffs))
    boot = sorted(sum(sum(rng.choices(d, k=len(d))) for d in diffs)/count
                  for _ in range(2000))
    return dict(delta=sum(map(sum, diffs))/count, interval=[boot[49], boot[1949]])


def run(folder):
    out = Path(folder).resolve()
    if sys.platform == "win32" and out.drive.upper() != "D:":
        raise ValueError("Use D drive only")
    out.mkdir(parents=True, exist_ok=False)
    rows = list(evaluate())
    with (out/"pairs.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(python=sys.version, seeds=SEEDS, gaps=GAPS, width=WIDTH,
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  methods=summarize(rows), comparison=comparison(rows))
    (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    run(sys.argv[1])
