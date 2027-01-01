#!/usr/bin/env python3
"""Laptop: round-4 results per defect, scored ONLY at the defect's own place (rule fixed 2026-11-29).

A defect photo counts as detected when the board is NG and the flag sits on the removed part:
  - stage 1: the peak of the distance map (distance / threshold) is > 1 and lies within the part's box
    widened by 2 patches, or
  - stage 2: a presence outline overlapping the part's box is over its threshold.
The part boxes are written on the round-2 template (esp32/roi_work, 2304 px) and mapped onto each export's
own template with SIFT. Normal boards: seen = r4_norm vs the 5-shot bank, unseen = leave-one-board-out.
"""
import csv
import glob
import json
import os

import cv2
import numpy as np

BOXES = {"R": [1230, 1530, 86, 58], "C": [421, 1380, 156, 106], "222": [1832, 953, 79, 51],
         "M7": [1241, 706, 189, 112], "TR": [1600, 415, 110, 265]}
SETS = {"r4_F_noR": "R", "r4_F_noC": "C", "r4_F_no222": "222", "r4_F_noM7": "M7", "r4_F_noTR": "TR",
        "r4_F_Crev": "C"}
CFGS = ["wrn768", "dino768", "wrnt2p"]


def homography(src, dst):
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY), None)
    g = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    H, _ = cv2.findHomography(np.float32([k1[m.queryIdx].pt for m in g]),
                              np.float32([k2[m.trainIdx].pt for m in g]), cv2.RANSAC, 6.0)
    return H


def mapped_boxes(H):
    out = {}
    for n, (x, y, w, h) in BOXES.items():
        pts = cv2.perspectiveTransform(np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]), H)[0]
        out[n] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    return out


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def main():
    old = cv2.imread("roi_work/template.png")
    summary = {}
    for c in CFGS:
        for b in ("ref5a", "ref5b"):
            T = cv2.imread(f"r4_out/template_{c}_ref5{b[-1]}.png")
            S = T.shape[0]
            H = homography(old, T)
            box = mapped_boxes(H)                                   # in the export's frame (S px)
            res = {}
            for sname, part in SETS.items():
                R = rows(f"r4_out/{c}_{b}_{sname}.csv")
                if not R:
                    continue
                z = np.load(f"r4_out/maps_{c}_{b}_{sname}.npz", allow_pickle=True)
                x0, y0, x1, y1 = box[part]
                hit = 0
                for r in R:
                    f = r["file"]
                    if r["verdict"] != "NG":
                        continue
                    ok = False
                    m = z[f"map|{f}"]; G = m.shape[0]; ps = S / G
                    pk = np.unravel_index(np.nanargmax(m), m.shape)
                    px, py = (pk[1] + 0.5) * ps, (pk[0] + 0.5) * ps
                    if np.nanmax(m) > 1 and x0 - 2 * ps <= px <= x1 + 2 * ps and y0 - 2 * ps <= py <= y1 + 2 * ps:
                        ok = True
                    if "presence_rois" in z.files and len(z[f"over|{f}"]):
                        k = float(z["presence_size"]) / S
                        for i in z[f"over|{f}"]:
                            rx, ry, rw, rh = z["presence_rois"][i] / k
                            if rx < x1 and rx + rw > x0 and ry < y1 and ry + rh > y0:
                                ok = True
                    hit += ok
                res[sname] = (hit, len(R), sum(r["verdict"] == "NG" for r in R))
            norm = rows(f"r4_out/{c}_{b}_r4_norm.csv")
            uns = [r for X in "ABCDE" for r in rows(f"r4_out/{c}_{b}_lobo_{X}.csv")]
            fod = rows(f"r4_out/{c}_{b}_r4_fod.csv")
            ms = np.median([float(r["ms_total"]) for r in norm if r.get("ms_total")])
            summary[(c, b)] = (res, norm, uns, fod, ms)
            print(f"\n{c} {b}: seen OK {sum(r['verdict'] == 'OK' for r in norm)}/{len(norm)} | unseen OK "
                  f"{sum(r['verdict'] == 'OK' for r in uns)}/{len(uns)} | foreign object NG "
                  f"{sum(r['verdict'] == 'NG' for r in fod)}/{len(fod)} (location not yet checked) | {ms:.0f} ms")
            print("   " + " | ".join(f"{s.replace('r4_F_', '')} at place {h}/{n} (NG {g})" for s, (h, n, g) in res.items()))
    return summary


if __name__ == "__main__":
    main()
