#!/usr/bin/env python3
"""Run the station's own feature path on a backbone dump: export the features and score the bank as deployed
AND as it would be if rebuilt from the same reference photos registered today (matcher BF).

dump_backbone_inputs.py saved the registered frames; Kaggle then computed features on its GPU. This script uses
Model.features of the export instead (Hailo-8 WRN, or the ONNX DINOv3 on the CPU), so the numbers are the
device's. Outputs:

    <out>/<set>/<stem>_hf.npy        [48, 48, C] float16 features (skipped with --no-save)
    <out>/support_grids_fp16.npy     the export's bank (the one the station really uses), float16
    <out>/support_valid.npy          its patch-valid masks
    <out>/pi_config.json, manifest_dump.json
    <out>/hailo_features.json        marker the notebook looks for (Hailo exports with saved features only)
    <out>/device_scores.csv          every test frame: score with the export's bank, and with the rebuilt bank

Checks printed:
    1. bank    - features of the dumped support frames vs the export's support_grids.npy
    2. A3      - the leave-one-out threshold of the rebuilt bank vs the export's thresholds
    3. counts  - missed / false alarms per day with the export's bank (should equal the station's CSVs)
    4. counts  - the same with the bank rebuilt from the dumped support frames and its own A3

Run on the Pi, from ~/yolo_project:
    OMP_NUM_THREADS=2 python Raspi/dump_hailo_features.py --dump board_dump_d0137 \
        --export pi_export_wrn_L3b --out board_hailo_d0137
    python Raspi/dump_hailo_features.py --dump board_dump_d0137 --export pi_export_dino_L3b \
        --out board_dino_d0137 --threads 2 --no-save
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_onnx import Model  # noqa: E402


def parse_set(name):
    """D<day>_test_<type>[_<board>] -> (day, type), anything else -> None"""
    p = name.split("_")
    if len(p) >= 3 and re.fullmatch(r"D\d+", p[0]) and p[1] == "test":
        return int(p[0][1:]), p[2]
    return None


def with_bank(m, S, V, fn):
    """run fn() with the model's bank temporarily replaced"""
    keep_S, keep_V = m.S, m.SV
    m.S, m.SV = S, V
    try:
        return fn()
    finally:
        m.S, m.SV = keep_S, keep_V


def score(m, f, pv, thr):
    """the station's verdict number: max over modes of raw / threshold (NG if > 1)"""
    ws = m.window_scores(f, pv)
    return max(float(ws[k][0]) / thr[k] for k in m.modes)


def loo_thresholds(m, S, V):
    """rule A3 as rebuild_bank.py computes it: the largest leave-one-out score per mode"""
    per = {k: [] for k in m.modes}
    for i in range(len(S)):
        o = [j for j in range(len(S)) if j != i]
        for k, (raw, _) in with_bank(m, S[o], V[o], lambda: m.window_scores(S[i], V[i])).items():
            per[k].append(float(raw))
    return {k: max(v) for k, v in per.items()}, per


def counts(rows, key):
    out, tot = [], np.zeros(4, int)
    for d in sorted({r["day"] for r in rows}):
        rn = [r for r in rows if r["day"] == d and r["type"] == "normal"]
        rd = [r for r in rows if r["day"] == d and r["type"] != "normal"]
        k = np.array([sum(r[key] <= 1 for r in rd), len(rd), sum(r[key] > 1 for r in rn), len(rn)])
        tot += k
        out.append((f"D{d}", k))
    return out + [("ALL", tot)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="folder written by dump_backbone_inputs.py")
    ap.add_argument("--export", required=True, help="the export the station runs (e.g. pi_export_wrn_L3b)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=0, help="ONNX threads (CPU backbones only)")
    ap.add_argument("--no-save", action="store_true",
                    help="do not save per-frame features; only the reference and test frames are processed")
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    exp_name = os.path.basename(os.path.normpath(a.export))
    if man.get("export") and exp_name != man["export"]:
        print(f"note: the dump was registered with {man['export']}, features come from {exp_name}")
    m = Model(a.export, threads=a.threads)
    print(f"backbone: {m.backbone_kind} ({m.precision}) | thresholds {m.thr}")
    os.makedirs(a.out, exist_ok=True)

    supports = [os.path.basename(s) for s in m.cfg.get("supports", [])]
    items = [it for it in man["items"] if it.get("frame")]
    if a.no_save:
        items = [it for it in items if it["file"] in supports or parse_set(it["set"])]
    by_file = {it["file"]: it for it in items}

    def load(it):
        return (cv2.imread(os.path.join(a.dump, it["frame"])),
                np.load(os.path.join(a.dump, it["frame"].replace(".png", "_pv.npy"))))

    # the rebuilt bank first: the dumped support frames (registered with the matcher the config names today)
    t0 = time.time()
    sup_feat, sup_pv = {}, {}
    for name in supports:
        if name in by_file:
            img, pv = load(by_file[name])
            sup_feat[name], sup_pv[name] = m.features(img), pv
    rebuilt = len(sup_feat) == len(supports) and len(supports) > 1
    if rebuilt:
        S_bf = np.stack([sup_feat[n] for n in supports]).astype(np.float32)
        V_bf = np.stack([sup_pv[n] for n in supports])
        thr_bf, per_bf = loo_thresholds(m, S_bf, V_bf)

    rows = []
    for i, it in enumerate(items):
        if it["file"] in sup_feat:
            f, pv = sup_feat[it["file"]], sup_pv[it["file"]]
        else:
            img, pv = load(it)
            f = m.features(img)
        if not a.no_save:
            dst = os.path.join(a.out, it["frame"].replace(".png", "_hf.npy"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            np.save(dst, f.astype(np.float16))
        st = parse_set(it["set"])
        if st:
            r = dict(set=it["set"], file=it["file"], day=st[0], type=st[1], score_export=round(score(m, f, pv, m.thr), 5))
            if rebuilt:
                r["score_rebuilt"] = round(with_bank(m, S_bf, V_bf, lambda: score(m, f, pv, thr_bf)), 5)
            rows.append(r)
        if (i + 1) % 25 == 0 or i + 1 == len(items):
            el = time.time() - t0
            print(f"  {i + 1}/{len(items)} frames  {el:.0f} s  (~{el / (i + 1) * (len(items) - i - 1):.0f} s left)",
                  flush=True)

    print("\n1. BANK: features of the dumped support frames vs the export's support_grids.npy")
    for i, name in enumerate(supports):
        if name not in sup_feat:
            print(f"   {name}: NOT IN DUMP")
            continue
        v = sup_pv[name] & m.SV[i]
        cos = (sup_feat[name] * m.S[i]).sum(-1)[v]
        print(f"   {name}: patch cosine mean {cos.mean():.6f}  min {cos.min():.6f}  "
              f"max |diff| {np.abs(sup_feat[name] - m.S[i]).max():.2e}  valid masks equal {bool((sup_pv[name] == m.SV[i]).all())}")

    if rebuilt:
        print("\n2. A3 THRESHOLD: bank rebuilt from the dumped support frames vs the export")
        for k in m.modes:
            print(f"   {k}: rebuilt {thr_bf[k]:.4f}   export {m.thr[k]:.4f}   LOO " + " ".join(f"{x:.4f}" for x in per_bf[k]))
    else:
        print("\n2./4. skipped: not every support frame is in the dump")

    print("\n3./4. COUNTS on the dumped test frames: missed / defects, false alarms / normals")
    ce = counts(rows, "score_export")
    cr = counts(rows, "score_rebuilt") if rebuilt else [(lab, None) for lab, _ in ce]
    rb = f"rebuilt bank (dump registered with matcher {man.get('matcher', '?')})" if rebuilt else ""
    print(f"   {'':5s} {'export bank (= the station)':<30s} {rb}")
    for (lab, k), (_, kr) in zip(ce, cr):
        line = f"   {lab:<5s} missed {k[0]:>2d}/{k[1]:<3d} FP {k[2]:>2d}/{k[3]:<3d}"
        if kr is not None:
            line += f"      missed {kr[0]:>2d}/{kr[1]:<3d} FP {kr[2]:>2d}/{kr[3]:<3d}"
        print(line)

    with open(os.path.join(a.out, "device_scores.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.save(os.path.join(a.out, "support_grids_fp16.npy"), m.S.astype(np.float16))
    np.save(os.path.join(a.out, "support_valid.npy"), m.SV)
    shutil.copy(os.path.join(a.export, "pi_config.json"), a.out)
    # renamed on purpose: the notebook finds the DUMP by its manifest.json, and this folder holds no frames
    shutil.copy(os.path.join(a.dump, "manifest.json"), os.path.join(a.out, "manifest_dump.json"))
    if m.backbone_kind == "hailo" and not a.no_save:
        json.dump(dict(export=exp_name, dump=os.path.basename(os.path.normpath(a.dump)),
                       made=time.strftime("%Y-%m-%d %H:%M:%S"), frames=len(items), dtype="float16",
                       note="Model.features on the AI HAT+ (chip layer3 + host 3x3 average + L2)"),
                  open(os.path.join(a.out, "hailo_features.json"), "w"), indent=1)
    print(f"\nwritten {a.out}  ({len(items)} frames, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
