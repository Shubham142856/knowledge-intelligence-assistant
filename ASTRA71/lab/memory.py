"""Small deterministic memory adapters. Synthetic key/value IDs only."""
from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256
from math import sqrt
import struct


def validate(k, v, space, classes):
    if type(k) is not int or not 0 <= k < space:
        raise ValueError("key outside domain")
    if type(v) is not int or not 0 <= v < classes:
        raise ValueError("label outside domain")


class Exact:
    """Dense bit fields or canonical sorted 16-bit-key records."""
    def __init__(self, space, classes, sparse=False):
        if not (1 <= space <= 65536 and 2 <= classes <= 255):
            raise ValueError("unsupported dimensions")
        self.space, self.classes, self.sparse = space, classes, sparse
        self.bits = classes.bit_length()
        self.reset()

    def reset(self):
        self.state = {} if self.sparse else 0

    def suggest(self, k):
        validate(k, 0, self.space, self.classes)
        if self.sparse:
            return self.state.get(k)
        field = (self.state >> (k*self.bits)) & ((1 << self.bits)-1)
        return field-1 if field else None

    def erase(self, k):
        validate(k, 0, self.space, self.classes)
        if self.sparse:
            self.state.pop(k, None)
        else:
            self.state &= ~(((1 << self.bits)-1) << (k*self.bits))

    def observe(self, k, v, accepted=True):
        validate(k, v, self.space, self.classes)
        if accepted is not True:
            return
        if self.sparse:
            self.state[k] = v
        else:
            self.erase(k)
            self.state |= (v+1) << (k*self.bits)

    def dump(self):
        if self.sparse:
            return b"".join(struct.pack("<HB", k, v) for k, v in sorted(self.state.items()))
        return self.state.to_bytes((self.bits*self.space+7)//8, "little")

    def restore(self, raw):
        fresh = Exact(self.space, self.classes, self.sparse)
        if self.sparse:
            if len(raw) % 3:
                raise ValueError("partial record")
            for k, v in struct.iter_unpack("<HB", raw):
                fresh.observe(k, v)
        else:
            fresh.state = int.from_bytes(raw, "little")
            if fresh.state >> (self.bits*self.space):
                raise ValueError("invalid padding")
            for k in range(self.space):
                v = fresh.suggest(k)
                if v is not None:
                    validate(k, v, self.space, self.classes)
        if fresh.dump() != raw:
            raise ValueError("noncanonical snapshot")
        self.state = fresh.state


@lru_cache(maxsize=8192)
def feature(seed, key, d):
    if not 1 <= d <= 256:
        raise ValueError("width")
    n = int.from_bytes(sha256(f"{seed}/{key}".encode()).digest(), "little")
    return tuple((1 if n >> j & 1 else -1)/sqrt(d) for j in range(d))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def direction(x, protected, ridge=0.1):
    """Apply inverse ridge covariance with rank-one inverse updates."""
    if ridge <= 0:
        raise ValueError("positive ridge required")
    d = len(x)
    inv = [[float(i == j)/ridge for j in range(d)] for i in range(d)]
    for z in protected:
        p = [dot(row, z) for row in inv]
        den = 1 + dot(z, p)
        inv = [[a-b*c/den for a, c in zip(row, p)] for row, b in zip(inv, p)]
    y = [dot(row, x) for row in inv]
    return [v/dot(x, y) for v in y]


def matrix(c, d):
    return [[0.0]*d for _ in range(c)]


def proposal(w, velocity, x, u, v, eta, beta, decay, prior=None):
    new, speed = [], []
    for i, (row, step) in enumerate(zip(w, velocity)):
        error = float(v == i) - (dot(row, x) if prior is None else float(prior == i))
        h = [beta*a + eta*error*b for a, b in zip(step, u)]
        speed.append(h)
        new.append([(1-decay)*a+b for a, b in zip(row, h)])
    return new, speed


def damage(w, candidate, probes):
    return sum((dot(a, z)-dot(b, z))**2 for a, b in zip(w, candidate)
               for z in probes)/max(1, len(probes))


METHODS = ("fifo", "lru", "cache_only", "plain_delta", "cached_diff",
           "protected_direction", "dual_trace", "random_defer", "damage_defer")


class Memory:
    def __init__(self, mode, space, classes, seed, width=8, capacity=8,
                 threshold=0.1, margin=0.1, defer_rate=0.5):
        if mode not in METHODS or not 1 <= capacity <= 255:
            raise ValueError("invalid adapter")
        self.mode, self.space, self.classes = mode, space, classes
        self.seed, self.d, self.cap = seed, width, capacity
        self.threshold, self.margin, self.rate = threshold, margin, defer_rate
        self.dual = mode in ("dual_trace", "random_defer", "damage_defer")
        self.linear = mode not in ("fifo", "lru", "cache_only")
        self.reset()

    def reset(self):
        self.cache = OrderedDict()
        self.blocked = set()
        self.t = self.writes = self.rejected = 0
        self.clear_traces()

    def clear_traces(self):
        self.traces = [(matrix(self.classes, self.d), matrix(self.classes, self.d))
                       for _ in range((2 if self.dual else 1) if self.linear else 0)]
        self.blocked.clear()

    def erase(self, key):
        # A conservative reset avoids residual influence in other responses.
        validate(key, 0, self.space, self.classes)
        self.reset()

    def observe(self, k, v, accepted=True):
        validate(k, v, self.space, self.classes)
        if accepted is not True:
            return
        self.t += 1
        old = self.cache.get(k)
        if self.linear:
            x = feature(self.seed, k, self.d)
            probes = [feature(self.seed, j, self.d) for j in reversed(self.cache) if j != k][:4]
            u = direction(x, probes) if self.mode == "protected_direction" else x
            for i, (w, h) in enumerate(self.traces):
                if i and old != v:
                    continue
                params = (0.2, 0.5, 0.001) if i else (1.0, 0.0, 0.0)
                prior = old if self.mode == "cached_diff" else None
                cand = proposal(w, h, x, u, v, *params, prior)
                reject = self.mode == "damage_defer" and damage(w, cand[0], probes) > self.threshold
                if self.mode == "random_defer":
                    token = sha256(f"{self.seed}/{self.t}/{i}".encode()).digest()
                    reject = int.from_bytes(token[:8], "big")/2**64 < self.rate
                if reject:
                    self.rejected += 1
                    self.blocked.add(k)
                else:
                    self.traces[i] = cand
                    self.writes += 1
            if self.dual and old is not None and old != v:
                self.blocked.add(k)
            if len(self.blocked) > self.cap:
                self.clear_traces()
        self.cache[k] = v
        if self.mode != "fifo":
            self.cache.move_to_end(k)
        if len(self.cache) > self.cap:
            self.cache.popitem(last=False)

    def suggest(self, k):
        validate(k, 0, self.space, self.classes)
        if self.mode not in ("plain_delta", "protected_direction") and k in self.cache:
            if self.mode == "lru":
                self.cache.move_to_end(k)
            return self.cache[k]
        if not self.linear or k in self.blocked or not self.t:
            return None
        x = feature(self.seed, k, self.d)
        scores = [dot(row, x) for row in self.traces[0][0]]
        if self.dual:
            scores = [0.75*a+0.25*dot(row, x) for a, row in zip(scores, self.traces[1][0])]
        first, second = sorted(range(self.classes), key=scores.__getitem__, reverse=True)[:2]
        return first if scores[first]-scores[second] > self.margin else None

    def dump(self):
        # Canonical float64 payload for reference accounting, excluding shared config.
        blob = bytearray(struct.pack("<QQQBB", self.t, self.writes, self.rejected,
                                     len(self.cache), len(self.blocked)))
        for k, v in self.cache.items():
            blob.extend(struct.pack("<HB", k, v))
        for k in sorted(self.blocked):
            blob.extend(struct.pack("<H", k))
        for pair in self.traces:
            for mat in pair:
                for row in mat:
                    blob.extend(struct.pack(f"<{self.d}d", *row))
        return bytes(blob)
