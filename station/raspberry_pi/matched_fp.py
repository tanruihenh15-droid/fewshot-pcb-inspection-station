#!/usr/bin/env python3
"""Recall at MATCHED false-alarm counts, from compare_days.py's CSVs (no re-run, laptop or Pi).

Rule A3 puts each backbone's pass line somewhere different, so "FP 12 / recall 228" vs "FP 1 /
recall 214" mixes two things: how good the features are and where the line happened to land.
Here every export gets the same budget of false alarms on the 68 day-test normals: the line is
moved to just above the k-th highest normal score, and recall is counted at that line. The
references, the scores and the boards are untouched; only the line moves.

This is an analysis, not a deployable setting: the line is chosen on the very normals it is
evaluated on, so it shows what the features can separate, not what a five-shot install achieves.

INVALID boards (no score) count as missed defects / not false alarms, as in compare_days.py.
Paired test: the same defect boards under both exports, exact McNemar on the discordant pairs.

    python Raspi/matched_fp.py --dir compare_days_out
"""
import argparse
import csv
import glob
import os
import re
from math import comb

import numpy as np


def load(d):
    """{export: {"normal": {key: score}, "defect": {key: (type, score)}}}, score None = INVALID"""
    out = {}
    for p in glob.glob(os.path.join(d, "*.csv")):
        m = re.match(r"(.+)_(D\d+)_(\w+)\.csv$", os.path.basename(p))
        if not m:
            continue
        tag, day, kind = m.groups()
        e = out.setdefault(tag, {"normal": {}, "defect": {}})
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                s = float(r["score"]) if r.get("score") else None
                key = (day, kind, r["file"])
                if kind == "normal":
                    e["normal"][key] = s
                else:
                    e["defect"][key] = (kind, s)
    return out


def line_for(normal_scores, k):
    """the lowest line with exactly k normals above it (ties pushed to fewer FPs)"""
    s = np.sort([x for x in normal_scores if x is not None])[::-1]
    return s[k] if k < len(s) else -np.inf


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="compare_days_out")
    ap.add_argument("--fp", type=int, nargs="+", default=[0, 1, 2, 3, 5, 8, 12])
    a = ap.parse_args()
    res = load(a.dir)
    tags = sorted(res, key=lambda t: ("cpu" in t, "effb4" in t))
    keys = sorted(set.intersection(*(set(res[t]["defect"]) for t in tags)))
    nkeys = sorted(set.intersection(*(set(res[t]["normal"]) for t in tags)))
    types = sorted({res[tags[0]]["defect"][k][0] for k in keys})
    print(f"{len(nkeys)} normals, {len(keys)} defects common to {', '.join(tags)}\n")

    hit = {}                                                # hit[t][k] = boolean per defect key
    for t in tags:
        ns = [res[t]["normal"][k] for k in nkeys]
        hit[t] = {}
        for k in a.fp:
            thr = line_for(ns, k)
            hit[t][k] = np.array([(s := res[t]["defect"][d][1]) is not None and s > thr for d in keys])

    w = max(22, *(len(t) + 2 for t in tags))
    print("RECALL AT MATCHED FALSE ALARMS (line moved to allow exactly k of the normals)")
    print(f"{'FP':<12}" + "".join(f"{t:>{w}}" for t in tags))
    for k in a.fp:
        print(f"{f'{k}/{len(nkeys)}':<12}" + "".join(f"{f'{hit[t][k].sum()}/{len(keys)}':>{w}}" for t in tags))

    base = tags[0]
    for t in tags[1:]:
        print(f"\npaired vs {base} (defects caught only by one side; exact McNemar)")
        for k in a.fp:
            b = int((hit[t][k] & ~hit[base][k]).sum())
            c = int((~hit[t][k] & hit[base][k]).sum())
            print(f"  FP {k:>2}: only {t} {b:>3}, only {base} {c:>3}, p = {mcnemar(b, c):.3g}")

    for k in (1, 12):
        if k not in a.fp:
            continue
        print(f"\nPER DEFECT TYPE at FP {k}/{len(nkeys)}")
        print(f"{'type':<12}" + "".join(f"{t:>{w}}" for t in tags))
        for ty in types:
            m = np.array([res[tags[0]]["defect"][d][0] == ty for d in keys])
            print(f"{ty:<12}" + "".join(f"{f'{hit[t][k][m].sum()}/{m.sum()}':>{w}}" for t in tags))


if __name__ == "__main__":
    main()
