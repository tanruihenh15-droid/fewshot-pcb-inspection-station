#!/usr/bin/env python3
"""Can the pipeline find and straighten a NEW board? Run this on two or three test photos first.

For every photo and both board-finding modes it prints whether the four corners were found and
how much of the photo the board covers, and saves the straightened 768 x 768 frame that
registration would receive. "color" segments the board by its own hue (the green perfboard);
"dark" finds a dark board on a light mat (the black ESP32 DevKit V1).

    python Raspi/check_quad.py --export pi_export_wrn_base_quad --dir dataset/nb_test --out nb_check

The board has to cover at least 30% of the photo, or the corner finder rejects it.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_onnx import Model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--dir", required=True, help="folder of test photos")
    ap.add_argument("--out", default="nb_check", help="straightened frames are saved here")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.dir, "*.jpg")) + glob.glob(os.path.join(a.dir, "*.png")))
    if not paths:
        sys.exit(f"no photos in {a.dir}")
    os.makedirs(a.out, exist_ok=True)
    m = Model(a.export)
    print(f"export {a.export} | frame mode {m.frame['mode']} | detector {m.detector}\n")
    found_by = {}
    for mode in ("color", "dark"):
        m.frame["mask_mode"] = mode
        found_by[mode] = 0
        for p in paths:
            bgr = cv2.imread(p)
            crop, _ = m.board_box(bgr)
            mask = m.board_mask(crop)
            cover = 0.0 if mask is None else float((mask > 0).mean()) * crop.size / bgr.size
            frame, _, found = m.canonical(bgr)
            # "found" alone is not enough: a mask that grabbed the MAT also yields four corners,
            # and then covers nearly the whole photo
            ok = bool(found) and cover <= 0.90
            found_by[mode] += ok
            name = os.path.splitext(os.path.basename(p))[0]
            cv2.imwrite(os.path.join(a.out, f"{mode}_{name}.png"), frame)
            verdict = ("corners found" if ok else
                       "WRONG - took the mat" if found else "CORNERS NOT FOUND")
            print(f"  {mode:5s}  {os.path.basename(p)[-34:]:<36} {verdict:<21} board covers {cover:5.1%} of the photo")
        print()
    best = max(("dark", "color"), key=found_by.get)        # a tie goes to "dark", the mode made for it
    print(f"color found {found_by['color']}/{len(paths)}, dark found {found_by['dark']}/{len(paths)}")
    if found_by[best] == len(paths):
        print(f'-> use frame.mask_mode "{best}". Look at {a.out}/{best}_*.png: each must show only the '
              f"board, straightened, filling the square.")
    else:
        print("-> neither mode found every board. Check the board covers more than 30% of the photo "
              "(lower the camera) and stands out from the mat (light mat for a black board).")


if __name__ == "__main__":
    main()
