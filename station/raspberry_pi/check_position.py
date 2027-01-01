#!/usr/bin/env python3
"""Is every board in a session placed where the references were? Run it after each session.

SIFT registration is a flat homography, so it cannot undo parallax: a board placed further from
the optical centre than any reference shows the sides of its tall parts (micro-USB, DC jack) and
of the PCB edge, and DINOv3 / EfficientNet score that as an anomaly. On the 2026-11-19 D1 R32 set
every normal shifted 2-4 % of the frame width left of the references was a false positive, and the
defect photos were scored on the same artefact instead of on the missing part.

For every photo it prints where the board box sits, as fractions of the frame, and flags the ones
outside the references' range widened by --tol on each side.

    python ../Raspi/check_position.py --yolo board2_yolo.pt --ref dataset/r2_ref --dir dataset/r2_defect
    python ../Raspi/check_position.py --yolo board2_yolo.pt --dir dataset/r2_ref      # just list them

--class keeps boxes of that class only (d1_r32 for the two-class board YOLO).
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

KEYS = ("left", "top", "right", "bottom")


def boxes(model, folder, cls):
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
    if not paths:
        sys.exit(f"no photos in {folder}")
    names = {str(v): int(k) for k, v in dict(model.names).items()}
    if cls is not None and cls not in names:
        sys.exit(f"--class {cls!r} is not a class of the detector (it has {sorted(names)})")
    out = []
    for p in paths:
        im = cv2.imread(p)
        h, w = im.shape[:2]
        b = model(im, conf=0.25, verbose=False)[0].boxes
        conf = b.conf.cpu().numpy() if len(b) else np.zeros(0)
        if cls is not None and len(b):
            conf = np.where(b.cls.cpu().numpy().astype(int) == names[cls], conf, -1.0)
        if not len(conf) or conf.max() < 0:
            out.append((p, None))
            continue
        x1, y1, x2, y2 = b.xyxy[int(np.argmax(conf))].cpu().numpy()
        out.append((p, dict(left=x1 / w, top=y1 / h, right=x2 / w, bottom=y2 / h)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", required=True, help="board detector .pt")
    ap.add_argument("--dir", required=True, help="photos to check")
    ap.add_argument("--ref", help="reference photos: their range is the allowed placement")
    ap.add_argument("--tol", type=float, default=0.01, help="widen the reference range by this on each side")
    ap.add_argument("--class", dest="cls", default="d1_r32")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.yolo)
    lo = hi = None
    if a.ref:
        ref = [b for _, b in boxes(model, a.ref, a.cls) if b is not None]
        if not ref:
            sys.exit(f"no board found in {a.ref}")
        lo = {k: min(b[k] for b in ref) - a.tol for k in KEYS}
        hi = {k: max(b[k] for b in ref) + a.tol for k in KEYS}
        print("allowed (reference range +- %.2f): " % a.tol
              + "  ".join(f"{k} {lo[k]:.3f}-{hi[k]:.3f}" for k in KEYS))

    bad = 0
    for p, b in boxes(model, a.dir, a.cls):
        name = os.path.basename(p)
        if b is None:
            print(f"  {name:<40} NO BOARD")
            bad += 1
            continue
        line = "  ".join(f"{k} {b[k]:.3f}" for k in KEYS)
        flag = ""
        if lo is not None:
            out = [f"{k} {'low' if b[k] < lo[k] else 'high'}" for k in KEYS if not lo[k] <= b[k] <= hi[k]]
            if out:
                flag = "   <-- OUTSIDE: " + ", ".join(out) + "  (re-place and re-shoot)"
                bad += 1
        print(f"  {name:<40} {line}{flag}")
    if lo is not None:
        print(f"\n{bad} photo(s) outside the reference placement" if bad else "\nall photos inside the reference placement")


if __name__ == "__main__":
    main()
