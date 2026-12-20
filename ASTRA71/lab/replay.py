"""Reproducible CPU diagnostic. Not a locked confirmatory study."""
import argparse
import copy
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter_ns

from memory import Exact, Memory, METHODS

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT.parent/"study.json").read_text())


def family(space, active, classes, seed, gap, cycles, index):
    tag = f"{space}/{active}/{classes}/{seed}/{gap}/{cycles}/{index}"
    rng = random.Random(sha256(tag.encode()).digest())
    keys = rng.sample(range(space), active)
    target, probe, editor = keys[:3]
    old, a, b = rng.sample(range(classes), 3)
    start = {k: rng.randrange(classes) for k in keys}
    start[target] = old
    tail = []
    while len(tail) < gap:
        rest = keys[2:]
        rng.shuffle(rest)
        tail.extend((k, rng.randrange(classes), True) for k in rest)
    tail = tail[:gap]
    tail.insert(rng.randrange(gap+1), (target, old, False))
    unknown = next((k for k in range(space) if k not in start), None)
    for changed in (False, True):
        prefix = [(k, v, True) for k, v in start.items()]
        original = start[editor]
        for _ in range(cycles):
            prefix.extend([(editor, (original+int(changed)) % classes, True),
                           (editor, original, True)])
        twins = [[(target, value, True)] + tail for value in (a, b)]
        yield changed, prefix, twins, (target, probe, start[probe], unknown, old, a, b)


def adapter(method, space, classes, seed, width):
    if method in ("dense", "sparse"):
        return Exact(space, classes, method == "sparse")
    return Memory(method, space, classes, seed, width)


def measure(model, prefix, twins, labels):
    target, probe, expected, unknown, old, a, b = labels
    peak = 0
    start = perf_counter_ns()
    for e in prefix:
        model.observe(*e)
        peak = max(peak, len(model.dump()))
    prefix_ns = perf_counter_ns()-start
    before = copy.deepcopy(model).suggest(probe)
    guesses = []
    probes = stale = unknown_accept = leaks = 0
    for events in twins:
        twin = copy.deepcopy(model)
        for e in events:
            twin.observe(*e)
            peak = max(peak, len(twin.dump()))
        guess = twin.suggest(target)
        guesses.append(guess)
        stale += int(guess == old)
        probes += int(twin.suggest(probe) == expected)
        if unknown is not None:
            unknown_accept += int(twin.suggest(unknown) is not None)
        twin.erase(target)
        leaks += int(twin.suggest(target) is not None)
        twin.reset()
        leaks += int(twin.suggest(probe) is not None)
    return dict(truth=[a,b], predictions=guesses, both=int(guesses == [a,b]),
                covered=sum(x is not None for x in guesses), stale=stale,
                before=int(before == expected), probes=probes,
                unknown_trials=2*int(unknown is not None), unknown_accept=unknown_accept,
                leaks=leaks, peak=peak, prefix_with_dump_ns=prefix_ns)


def rows(panel, n, gaps, cycles, seeds, features, width):
    p = CONFIG["panels"][panel]
    space, active, classes = p["key_space"], p["active"], p["classes"]
    for seed in seeds:
        for gap in gaps:
            for count in cycles:
                for i in range(n):
                    for changed, prefix, twins, labels in family(space, active, classes, seed, gap, count, i):
                        for fs in features:
                            for method in ("sparse", "dense", *METHODS):
                                model = adapter(method, space, classes, fs, width)
                                metrics = measure(model, prefix, twins, labels)
                                if method in ("dense", "sparse") and not metrics["both"]:
                                    raise AssertionError("exact baseline disagrees with generator")
                                yield dict(panel=panel, seed=seed, gap=gap, cycles=count,
                                           family=i, changed=changed, features=fs, method=method,
                                           **metrics)


def summarize(data):
    result = {}
    for mode in sorted({r["method"] for r in data}):
        batch = [r for r in data if r["method"] == mode and r["changed"]]
        result[mode] = dict(pairs=len(batch), peak_bytes=max(r["peak"] for r in batch),
                            **{k: sum(r[k] for r in batch) for k in
                               ("both", "covered", "stale", "before", "probes",
                                "unknown_trials", "unknown_accept", "leaks")})
    return result


def paired(data, candidate="damage_defer", control="dual_trace", draws=5000):
    groups = {}
    for row in data:
        if row["changed"] and row["method"] in (candidate, control):
            key = (row["seed"], row["gap"], row["cycles"])
            pairs = groups.setdefault(key, {}).setdefault(row["family"], {})
            scores = pairs.setdefault(row["features"], {})
            if row["method"] in scores:
                raise ValueError("duplicate comparison")
            scores[row["method"]] = row["both"]
    blocks = [[statistics.mean(s[candidate]-s[control] for s in fam.values())
               for fam in block.values()] for block in groups.values()]
    rng = random.Random(CONFIG["seeds"]["bootstrap"])
    values = sorted(sum(sum(rng.choices(b, k=len(b)))/len(b) for b in blocks)/len(blocks)
                    for _ in range(draws))
    return dict(candidate=candidate, control=control,
                difference=statistics.mean(map(statistics.mean, blocks)),
                interval=[values[int(.025*draws)], values[int(.975*draws)]])


def run(folder, panel="tiny", n=4, width=4, full=False):
    out = Path(folder).resolve()
    if sys.platform == "win32" and out.drive.upper() != "D:":
        raise ValueError("D drive required")
    if n < 1 or not 1 <= width <= 256:
        raise ValueError("invalid dimensions")
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(panel=panel, n=n, width=width, gaps=[0,16], cycles=[1,8],
                seeds=[201], features=[701,702])
    if full:
        plan.update(gaps=CONFIG["primary"]["gaps"], cycles=CONFIG["primary"]["cycles"],
                    seeds=CONFIG["seeds"]["test"], features=CONFIG["seeds"]["features"],
                    n=CONFIG["families_per_test_cell"], panel="sparse")
    sources = [ROOT/"memory.py", ROOT/"replay.py", ROOT.parent/"study.json"]
    report = dict(plan=plan, python=sys.version,
                  digests={p.name: sha256(p.read_bytes()).hexdigest() for p in sources})
    (out/"manifest.json").write_text(json.dumps(report, indent=2))
    data = []
    with (out/"rows.csv").open("x", newline="", encoding="utf8") as stream:
        for row in rows(**plan):
            if not data:
                writer = csv.DictWriter(stream, list(row))
                writer.writeheader()
            writer.writerow(row)
            data.append(row)
    report.update(scores=summarize(data), paired=paired(data))
    if any(v["leaks"] for v in report["scores"].values()):
        raise RuntimeError("erase/reset invariant failed")
    tmp = out/"report.partial"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(out/"report.json")
    print("ASTRA_RESULT", json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--panel", choices=["tiny", "sparse"], default="tiny")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--primary-grid", action="store_true",
                        help="expensive raw grid, does not enforce budget matching")
    args = parser.parse_args()
    run(args.folder, args.panel, args.n, args.width, args.primary_grid)
