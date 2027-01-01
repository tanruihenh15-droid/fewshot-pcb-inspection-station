#!/usr/bin/env python3
"""Score every day-test folder with several exports and put them side by side, per day and per defect type.

compare_backbones.py takes one normal and one defect folder; the day sets have one folder per
board type (dataset/D1_test_normal, D1_test_hair, D1_test_icrev, ...). This runs each export on
each folder (its own inference_onnx.py process, so no two ever hold the Hailo chip together) and
summarises:

    FP         normal boards judged NG, per day and pooled
    recall     defect boards judged NG, per day, per defect type, and pooled
    AUROC      pooled normal vs pooled defect scores (threshold-free)
    ms         median backbone and total time per fully scored board

    cd ~/yolo_project && source venv/bin/activate
    python Raspi/compare_days.py --exports pi_export_wrn_L3b_bf pi_export_wrn_cpu pi_export_effb4_cpu
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_backbones import auroc, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exports", nargs="+", required=True)
    ap.add_argument("--days", nargs="+", default=["D0", "D1", "D3", "D7"])
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default="compare_days_out")
    ap.add_argument("--fresh", action="store_true", help="re-run folders whose CSV already exists")
    ap.add_argument("--pause", type=float, default=0,
                    help="seconds of rest after each scored folder (the Pi has powered off under long loads)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    folders = {d: sorted(glob.glob(os.path.join(a.dataset, f"{d}_test_*"))) for d in a.days}
    for d, fs in folders.items():
        if not any(f.endswith("_normal") for f in fs):
            sys.exit(f"no {a.dataset}/{d}_test_normal")
        print(f"{d}: " + ", ".join(os.path.basename(f) for f in fs))

    # res[export][day][type] = rows
    res = {}
    for e in a.exports:
        tag = os.path.basename(os.path.normpath(e))
        res[tag] = {}
        for d, fs in folders.items():
            res[tag][d] = {}
            for f in fs:
                kind = os.path.basename(f).split("_test_", 1)[1]
                out = os.path.join(a.out_dir, f"{tag}_{d}_{kind}.csv")
                # resumable: inference_onnx.py writes its CSV only after the whole folder, so an existing
                # file is a finished folder; a power cut loses at most the folder in progress
                if os.path.exists(out) and not a.fresh:
                    with open(out, newline="") as fh:
                        rows = list(csv.DictReader(fh))
                    n_img = sum(x.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) for x in os.listdir(f))
                    if len(rows) == n_img:
                        res[tag][d][kind] = rows
                        print(f"  kept {out} ({len(rows)} boards)", flush=True)
                        continue
                    # a power cut while the CSV was written can leave it empty or short
                    print(f"  {out} has {len(rows)} of {n_img} boards - scoring the folder again", flush=True)
                res[tag][d][kind] = run(e, f, a.threads, out)
                os.sync()                              # the finished CSV reaches the SD card before any power cut
                if a.pause:
                    print(f"  resting {a.pause:g} s", flush=True)
                    time.sleep(a.pause)

    tags = list(res)
    types = sorted({k for t in tags for d in res[t] for k in res[t][d] if k != "normal"})
    w = max(18, *(len(t) + 2 for t in tags))

    def cell(rows, want):
        n = sum(r["verdict"] == want for r in rows)
        inv = sum(r["verdict"] == "INVALID" for r in rows)
        return f"{n}/{len(rows)}" + (f" ({inv} inv)" if inv else "")

    print("\n" + "=" * (24 + w * len(tags)))
    print(f"{'':<24}" + "".join(f"{t:>{w}}" for t in tags))
    for d in a.days:
        print(f"-- {d}")
        print(f"{'  FP (normal NG)':<24}" + "".join(f"{cell(res[t][d].get('normal', []), 'NG'):>{w}}" for t in tags))
        print(f"{'  recall (defect NG)':<24}" + "".join(
            f"{cell([r for k, v in res[t][d].items() if k != 'normal' for r in v], 'NG'):>{w}}" for t in tags))

    print("-- pooled over days")
    allrows = {t: {k: [r for d in res[t] for r in res[t][d].get(k, [])] for k in ["normal"] + types} for t in tags}
    print(f"{'  FP':<24}" + "".join(f"{cell(allrows[t]['normal'], 'NG'):>{w}}" for t in tags))
    for k in types:
        print(f"{'  recall ' + k:<24}" + "".join(f"{cell(allrows[t][k], 'NG'):>{w}}" for t in tags))
    print(f"{'  recall all':<24}" + "".join(
        f"{cell([r for k in types for r in allrows[t][k]], 'NG'):>{w}}" for t in tags))

    def scores(rows):
        return [float(r["score"]) for r in rows if r.get("score")]

    au, bb, tot = {}, {}, {}
    for t in tags:
        sn = scores(allrows[t]["normal"])
        sd = scores([r for k in types for r in allrows[t][k]])
        au[t] = f"{auroc(sn, sd):.3f}"
        every = [r for k in allrows[t] for r in allrows[t][k]]
        b = [float(r["ms_backbone"]) for r in every if r.get("ms_backbone")]
        s = [float(r["ms_total"]) for r in every if r.get("score") and r.get("ms_total")]
        bb[t] = f"{np.median(b):.0f}" if b else "-"
        tot[t] = f"{np.median(s):.0f}" if s else "-"
    print(f"{'  AUROC':<24}" + "".join(f"{au[t]:>{w}}" for t in tags))
    print(f"{'  backbone ms (median)':<24}" + "".join(f"{bb[t]:>{w}}" for t in tags))
    print(f"{'  total ms (median)':<24}" + "".join(f"{tot[t]:>{w}}" for t in tags))
    print(f"\nCSVs in {a.out_dir}/")


if __name__ == "__main__":
    main()
