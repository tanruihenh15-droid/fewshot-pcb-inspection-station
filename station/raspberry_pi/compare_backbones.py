#!/usr/bin/env python3
"""Score the same held-out photos with two (or more) exports and put the results side by side.

Built for the DINOv3 (CPU) vs WideResNet-50-2 layer3 (Hailo-8) question: is the faster backbone
worth it? Both exports must be rebuilt from the SAME reference photos (rebuild_bank.py), so the
only thing that differs is the backbone.

    python Raspi/compare_backbones.py --exports pi_export_dino_1005 pi_export_wrn_1005 \\
           --normal dataset/eval_normal_1005 --defect dataset/defect_1005

Each export runs in its own process (inference_onnx.py --csv), one after the other, so the two
never hold the Hailo chip at the same time.

What the summary means
    verdicts        normal boards judged OK, defect boards judged NG, INVALID (not measured)
    normal max      the highest normal score; the pass line is 1.0
    defect min      the lowest defect score
    headroom        how far each side stays from the pass line: 1 - normal max, defect min - 1.
                    Depends on where rule A3 put the threshold, so it is the OPERATING margin.
    separation      defect min / normal max. Threshold-free: both scores are divided by the same
                    threshold, so it cancels. > 1 means some threshold separates the two sets.
    AUROC           the share of (normal, defect) pairs ranked the right way, also threshold-free
"""
import argparse
import csv
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(export, folder, threads, out_csv):
    cmd = [sys.executable, os.path.join(HERE, "inference_onnx.py"), "--export", export,
           "--threads", str(threads), "--dir", folder, "--csv", out_csv]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in r.stdout.splitlines():
        if "onnxruntime" in line and "device_discovery" in line:
            continue                                   # the Pi's harmless GPU-probe warning
        print("  " + line)
    if r.returncode != 0:
        sys.exit(f"inference_onnx.py failed on {export} / {folder}")
    with open(out_csv, newline="") as f:
        return list(csv.DictReader(f))


def auroc(neg, pos):
    if not neg or not pos:
        return float("nan")
    n, p = np.asarray(neg)[:, None], np.asarray(pos)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (n.size * p.size))


def summarise(rows_n, rows_d):
    sn = [float(r["score"]) for r in rows_n if r.get("score")]
    sd = [float(r["score"]) for r in rows_d if r.get("score")]
    tot = [float(r["ms_total"]) for r in rows_n + rows_d if r.get("score") and r.get("ms_total")]
    bb = [float(r["ms_backbone"]) for r in rows_n + rows_d if r.get("ms_backbone")]
    s = {
        "normal OK": f"{sum(r['verdict'] == 'OK' for r in rows_n)}/{len(rows_n)}",
        "defect NG": f"{sum(r['verdict'] == 'NG' for r in rows_d)}/{len(rows_d)}",
        "INVALID": f"{sum(r['verdict'] == 'INVALID' for r in rows_n + rows_d)}",
        "normal max": f"{max(sn):.3f}" if sn else "-",
        "defect min": f"{min(sd):.3f}" if sd else "-",
        "normal headroom": f"{1 - max(sn):+.1%}" if sn else "-",
        "defect headroom": f"{min(sd) - 1:+.1%}" if sd else "-",
        "separation": f"{min(sd) / max(sn):.2f}x" if sn and sd else "-",
        "AUROC": f"{auroc(sn, sd):.3f}",
        "backbone ms": f"{np.median(bb):.0f}" if bb else "-",
        "total ms": f"{np.median(tot):.0f}" if tot else "-",
    }
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exports", nargs="+", required=True)
    ap.add_argument("--normal", required=True, help="folder of held-out NORMAL photos")
    ap.add_argument("--defect", required=True, help="folder of held-out DEFECT photos")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default="compare_out", help="the per-export CSVs land here")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    res = {}
    for e in a.exports:
        tag = os.path.basename(os.path.normpath(e))
        rn = run(e, a.normal, a.threads, os.path.join(a.out_dir, f"{tag}_normal.csv"))
        rd = run(e, a.defect, a.threads, os.path.join(a.out_dir, f"{tag}_defect.csv"))
        res[tag] = (rn, rd)
    tags = list(res)
    w = max(16, *(len(t) + 2 for t in tags))

    # ---------------------------------------------------------------- board by board
    print("\n" + "=" * (40 + w * len(tags)))
    print("BOARD BY BOARD (score, verdict)")
    print(f"{'file':<38}" + "".join(f"{t:>{w}}" for t in tags))
    for kind, idx in (("normal", 0), ("defect", 1)):
        files = [r["file"] for r in res[tags[0]][idx]]
        print(f"-- {kind}")
        for f in files:
            cells = []
            for t in tags:
                r = next((x for x in res[t][idx] if x["file"] == f), None)
                if r is None:
                    cells.append("-")
                elif r.get("score"):
                    cells.append(f"{float(r['score']):.3f} {r['verdict']}")
                else:
                    cells.append(f"INVALID {r.get('reason', '')}"[:w - 1])
            print(f"{f[:36]:<38}" + "".join(f"{c:>{w}}" for c in cells))

    # ---------------------------------------------------------------- summary
    print("\n" + "=" * (40 + w * len(tags)))
    print("SUMMARY")
    print(f"{'':<38}" + "".join(f"{t:>{w}}" for t in tags))
    sums = {t: summarise(*res[t]) for t in tags}
    for k in sums[tags[0]]:
        print(f"{k:<38}" + "".join(f"{sums[t][k]:>{w}}" for t in tags))
    print(f"\nCSVs in {a.out_dir}/")


if __name__ == "__main__":
    main()
