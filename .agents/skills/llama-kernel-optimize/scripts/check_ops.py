"""Portable synthetic operator checks. Python 3.8+, standard library only.

The two implementations are arithmetic examples, not optimized device kernels.
Candidate output is a JSON array on stdin. No files or model data are loaded.
"""
import argparse
import json
import math
import sys

# Each case has literal inputs and independently specified expected output.
CASES = {
    "linear": (
        dict(x=[[1, 2, -1], [0, 1, 2]], w=[[1, 0, 2], [-1, 1, 0], [2, -1, 1]]),
        [[-1, 1, -1], [4, 1, 1]],
    ),
    "affine": (
        dict(u=[1, 4, 3, 6], v=[2, 1, 5, 0], zw=3, zx=2, sw=0.5, sx=0.25),
        [-0.875],
    ),
    "moe": (
        dict(w=[[[1, 0], [0, 1]], [[2, 0], [0, 2]], [[1, 1], [1, -1]]],
             ids=[2, 0, 2, -1], x=[[1, 2], [3, 4], [-1, 2], [9, 9]],
             gate=[0.25, 0.25, 0.5, 0]),
        [[3, -1], [3, 4], [1, -3], [0, 0], [2, -0.75]],
    ),
    "ffn": (
        dict(x=[1, 2], wg=[[2, -1], [1, 0], [-1, 0]], wu=[[-1, 0], [0, 1], [1, 1]]),
        [0, 1.4621171572600098, -0.8068242641099853],
    ),
    "clip": (
        dict(x=[[0, 0], [3, 4], [0, 8], [6, 8], [-6, 8]], threshold=8),
        [[0, 0], [3, 4], [0, 8], [4.8, 6.4], [-4.8, 6.4]],
    ),
    "gqa": (
        dict(q=[1, -1, 1, 0], k=[[0, 1, 2], [1, 0, -1]],
             v=[[[1, 0], [0, 2], [3, 1]], [[2, 2], [4, 0], [0, 8]]],
             scale=math.log(2), valid=[[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]),
        [[13/7, 8/7], [7/5, 1/5], [8/3, 8/3], [2, 10/3]],
    ),
}


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("incompatible dot operands")
    return math.fsum(v * w for v, w in zip(a, b))


def silu(x):
    return x / (1 + math.exp(-x)) if x >= 0 else x * math.exp(x) / (1 + math.exp(x))


def linear(x, w, variant):
    if not variant:
        return [[dot(row, a) for row in w] for a in x]
    # Two-row tiles, including a one-row prefix. Split the output at row 1.
    y = [[] for _ in x]
    for lo, hi in ((0, 1), (1, len(w))):
        for m in range(lo, hi, 2):
            tile = w[m:min(m + 2, hi)]
            for n, a in enumerate(x):
                acc = [0] * len(tile)
                for k, value in enumerate(a):
                    for i, row in enumerate(tile):
                        acc[i] += row[k] * value
                y[n].extend(acc)
    return y


def affine(u, v, zw, zx, sw, sx, variant):
    if not variant:
        return [dot([(a - zw) * sw for a in u], [(b - zx) * sx for b in v])]
    return [sw * sx * (dot(u, v) - zw * sum(v) - zx * sum(u) + len(u) * zw * zx)]


def moe(w, ids, x, gate, variant):
    out = [[0] * len(w[0]) for _ in ids]
    if any(e < -1 or e >= len(w) for e in ids):
        raise ValueError("invalid expert")
    # Compare expert-group order against direct slot order.
    slots = range(len(ids)) if variant else sorted(range(len(ids)), key=ids.__getitem__)
    for r in slots:
        if ids[r] != -1:
            out[r] = [dot(row, x[r]) for row in w[ids[r]]]
    return out + [[dot(col, gate) for col in zip(*out)]]


def ffn(x, wg, wu, variant):
    if not variant:
        g = [dot(row, x) for row in wg]
        u = [dot(row, x) for row in wu]
        return [silu(a) * b for a, b in zip(g, u)]
    return [silu(dot(a, x)) * dot(b, x) for a, b in zip(wg, wu)]


def clip(x, threshold, variant):
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    out = []
    for row in x:
        if variant:
            factor = threshold / math.sqrt(max(dot(row, row), threshold ** 2))
        else:
            norm = math.sqrt(dot(row, row))
            factor = 1 if norm <= threshold else threshold / norm
        out.append([v * factor for v in row])
    return out


def merge(left, right):
    if left is None or right is None:
        return right if left is None else left
    ma, la, a = left
    mb, lb, b = right
    peak = max(ma, mb)
    p, q = math.exp(ma - peak), math.exp(mb - peak)
    return peak, p * la + q * lb, [p * x + q * y for x, y in zip(a, b)]


def gqa(q, k, v, scale, valid, variant, parts=2):
    # One query position. Scalar q and k, vector v.
    group, length, width = len(q) // len(k), len(k[0]), len(v[0][0])
    if not variant:
        out = []
        for h, query in enumerate(q):
            s = h // group
            scores = [scale * query * key for key in k[s]]
            peak = max((z for z, ok in zip(scores, valid[h]) if ok), default=0)
            weights = [math.exp(z - peak) if ok else 0 for z, ok in zip(scores, valid[h])]
            out.append([dot(weights, col) / (sum(weights) or 1) for col in zip(*v[s])])
        return out
    states = [None] * len(q)
    for s in range(len(k)):
        heads = range(s * group, (s + 1) * group)
        for t in range(parts):
            local = [None] * len(q)
            for i in range(length * t // parts, length * (t + 1) // parts):
                key, value = k[s][i], v[s][i]
                for h in heads:
                    if valid[h][i]:
                        local[h] = merge(local[h], (scale * q[h] * key, 1, value))
            for h in heads:
                states[h] = merge(states[h], local[h])
    return [[u / state[1] for u in state[2]] if state else [0] * width for state in states]


FUNCTIONS = dict(linear=linear, affine=affine, moe=moe, ffn=ffn, clip=clip, gqa=gqa)


def compare(actual, expected, path="output", atol=1e-6, rtol=1e-6):
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path}: expected array length {len(expected)}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{path}[{i}]", atol, rtol)
    elif (type(actual) not in (int, float) or not math.isfinite(actual)
          or abs(actual - expected) > atol + rtol * abs(expected)):
        raise ValueError(f"{path}: expected {expected}, got {actual!r}")


def self_test():
    for name, (data, expected) in CASES.items():
        for variant in (False, True):
            compare(FUNCTIONS[name](**data, variant=variant), expected, name, 1e-12, 1e-12)
        print(f"PASS {name}")
    data, _ = CASES["gqa"]
    for validity in (data["valid"], [[0, 0, 0]] * 4, [[0, 0, 1]] * 4):
        for scale in (math.log(2), 1000):
            d = dict(data, valid=validity, scale=scale)
            for parts in (1, 2, 3, 5):
                compare(gqa(**d, variant=True, parts=parts), gqa(**d, variant=False),
                        "gqa-partial", 1e-12, 1e-12)
    print("PASS 24 attention partition/mask/scale combinations")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--case", choices=CASES, help="emit synthetic inputs and expected values")
    mode.add_argument("--check", choices=CASES, help="read candidate JSON array from stdin")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.case:
        data, expected = CASES[args.case]
        print(json.dumps(dict(inputs=data, expected=expected), allow_nan=False))
    else:
        try:
            compare(json.load(sys.stdin), CASES[args.check][1])
        except (ValueError, OverflowError) as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 1
        print("PASS", args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
