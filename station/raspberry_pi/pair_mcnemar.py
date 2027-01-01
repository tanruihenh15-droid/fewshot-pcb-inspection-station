#!/usr/bin/env python3
"""Paired tests between chosen exports, and what changes between two false-alarm counts of one export.

matched_fp.py tests every export against the first one only. This uses the same CSVs, matched lines and
exact McNemar for any pair, and lists the boards behind a jump in recall: the normals that become false
alarms and the defects newly caught when the line moves from FP k1 to FP k2.

Several pairs at several lines make several tests, so the Bonferroni limit is printed. The lines are set
on the test normals, and a line sits on one normal board, so a jump can depend on very few boards.

    python Raspi/pair_mcnemar.py --dir compare_days_out
"""
import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matched_fp import line_for, load, mcnemar  # noqa: E402

DINO, INT8, CPU = "pi_export_dino_L3b_bf", "pi_export_effb4_int8", "pi_export_effb4_cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="compare_days_out")
    ap.add_argument("--pairs", nargs="+", default=[f"{DINO},{INT8}", f"{DINO},{CPU}", f"{INT8},{CPU}"],
                    help="comma-separated pairs of export names")
    ap.add_argument("--fp", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--focus", default=DINO, help="export whose jump is listed")
    ap.add_argument("--jump", type=int, nargs=2, default=[3, 5], metavar=("K1", "K2"))
    a = ap.parse_args()
    res = load(a.dir)
    pairs = [p.split(",") for p in a.pairs]
    tags = sorted({t for p in pairs for t in p} | {a.focus})
    for t in tags:
        if t not in res:
            sys.exit(f"no CSVs for {t} in {a.dir}")
    keys = sorted(set.intersection(*(set(res[t]["defect"]) for t in tags)))
    nkeys = sorted(set.intersection(*(set(res[t]["normal"]) for t in tags)))
    types = sorted({res[tags[0]]["defect"][k][0] for k in keys})
    limit = 0.05 / (len(pairs) * len(a.fp))
    print(f"{len(nkeys)} normals, {len(keys)} defects, {len(pairs) * len(a.fp)} tests, "
          f"Bonferroni limit p < {limit:.3g}\n")

    def line(t, k):
        return line_for([res[t]["normal"][n] for n in nkeys], k)

    def hit(t, thr):
        return np.array([(s := res[t]["defect"][d][1]) is not None and s > thr for d in keys])

    def by_type(mask):
        c = collections.Counter(res[tags[0]]["defect"][d][0] for d, m in zip(keys, mask) if m)
        return " ".join(f"{ty} {c[ty]}" for ty in types if c[ty]) or "-"

    for x, y in pairs:
        print(f"{x} vs {y}")
        for k in a.fp:
            hx, hy = hit(x, line(x, k)), hit(y, line(y, k))
            b, c = int((hx & ~hy).sum()), int((~hx & hy).sum())
            p = mcnemar(b, c)
            print(f"  FP {k:>2}: recall {hx.sum()} vs {hy.sum()}, only first {b}, only second {c}, p = {p:.3g}"
                  f"{' *' if p < limit else ''}")
            print(f"         only first: {by_type(hx & ~hy)}")
            print(f"         only second: {by_type(~hx & hy)}")
        print()

    k1, k2 = a.jump
    t = a.focus
    t1, t2 = line(t, k1), line(t, k2)
    print(f"{t}: line at FP {k1} = {t1:.4f}, at FP {k2} = {t2:.4f}")
    print("highest normals (* = false alarm only at the lower line):")
    ranked = sorted(((res[t]["normal"][n], n) for n in nkeys if res[t]["normal"][n] is not None), reverse=True)
    for s, n in ranked[:k2 + 3]:
        print(f"  {s:.4f}{' *' if t2 < s <= t1 else '  '} {n[0]} {n[1]} {n[2]}")
    new = sorted(((res[t]["defect"][d][1], d) for d, h1, h2 in zip(keys, hit(t, t1), hit(t, t2)) if h2 and not h1))
    print(f"\n{len(new)} defects caught at FP {k2} but not at FP {k1}: {by_type(hit(t, t2) & ~hit(t, t1))}")
    days = collections.Counter(d[0] for _, d in new)
    print("by day: " + " ".join(f"{k} {days[k]}" for k in sorted(days)))
    for s, d in new:
        print(f"  {s:.4f} {d[0]} {d[1]} {d[2]}")
    left = sorted((res[t]["defect"][d][1] or float("nan"), d) for d, h in zip(keys, hit(t, t2)) if not h)
    print(f"\nstill missed at FP {k2}: {len(left)}")
    for s, d in left:
        print(f"  {s:.4f} {d[0]} {d[1]} {d[2]}")


if __name__ == "__main__":
    main()
