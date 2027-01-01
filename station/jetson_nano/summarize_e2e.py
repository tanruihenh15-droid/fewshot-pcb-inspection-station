#!/usr/bin/env python3
"""Accuracy and stage times of one or more Nano scoring folders (cpu_stages.csv from nano_cpu_stages.py).

Normal boards are the sets with "_normal" in the name, everything else under "_test_" is a defect.
Reference sets are left out. AUROC uses the raw score (relative to the pass line, so it is comparable
between runs); a false alarm is a normal board with verdict NG.

    python jetson_nano/summarize_e2e.py jetson_nano/cpu_nano/score_dino_e2e jetson_nano/cpu_nano/score_dino_ms050
Optionally a second CSV with --ref gives the verdicts that changed against a baseline folder.
"""
import argparse
import csv
import os

import numpy as np


def load(d):
    rows = list(csv.DictReader(open(os.path.join(d, "cpu_stages.csv"))))
    return [r for r in rows if "_test_" in r["set"]]


def auroc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def med(rows, col):
    v = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
    return float(np.median(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--ref", help="baseline folder for the changed-verdict count")
    a = ap.parse_args()
    base = {r["file"]: r for r in load(a.ref)} if a.ref else None
    print("%-28s %8s %9s %7s %9s %9s %9s %s" % ("folder", "FP", "caught", "AUROC", "register", "confirm",
                                               "score", "changed vs ref"))
    for d in a.dirs:
        rows = load(d)
        nor = [r for r in rows if "_normal" in r["set"]]
        dfx = [r for r in rows if "_normal" not in r["set"]]
        fp = sum(r["verdict"] != "OK" for r in nor)
        tp = sum(r["verdict"] != "OK" for r in dfx)
        au = auroc([float(r["score"]) for r in nor], [float(r["score"]) for r in dfx])
        ch = ""
        if base:
            diff = [r for r in rows if r["file"] in base and base[r["file"]]["verdict"] != r["verdict"]]
            ch = "%d (%s)" % (len(diff), ", ".join("%s %s->%s" % (r["set"].split("_test_")[-1], base[r["file"]]["verdict"],
                                                                r["verdict"]) for r in diff[:8]))
        print("%-28s %4d/%-3d %5d/%-3d %7.3f %7.0f ms %7.0f ms %7.0f ms %s" % (
            os.path.basename(os.path.normpath(d)), fp, len(nor), tp, len(dfx), au,
            med(rows, "ms_register"), med(rows, "ms_confirm"), med(rows, "ms_score"), ch))


if __name__ == "__main__":
    main()
