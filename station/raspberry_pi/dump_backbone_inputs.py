#!/usr/bin/env python3
"""Save exactly what the backbone sees, so it can be quantised and tested off the Pi.

The Hailo Dataflow Compiler runs only on x86 (WSL), but the backbone's input is produced here:
board detection, the canonical warp and SIFT registration onto the template. This runs that
same path - Model.canonical then Model.register, as rebuild_bank.py does - and writes, per photo:

    <out>/<set>/<stem>.png       the registered 768x768 BGR frame, lossless
    <out>/<set>/<stem>_pv.npy    the patch-valid mask [48, 48] that scoring uses
    <out>/<set>/<stem>_canon.png the canonical frame BEFORE registration (only with --canonical)
    <out>/manifest.json          every photo, its set, and why it was skipped if it was

--canonical is for comparing with published methods that have no registration step: they get the
same detector crop and corner warp as this pipeline, so any difference comes from the method. The
canonical frame is saved even when registration fails, because those methods never register.

plus a copy of the export's pi_config.json (scoring modes, top_k, edge rings, registration
contrast settings), which is all the off-device scorer needs besides the frames.

    cd ~/yolo_project && source venv/bin/activate && python Raspi/dump_backbone_inputs.py \\
        --export pi_export_v3 --out backbone_inputs \\
        --set v3_support=dataset/pipeline_test/support_5shot \\
        --set v3_calib=dataset/pipeline_test/calib_normal \\
        --set v3_normal=dataset/pipeline_test/eval_normal \\
        --set v3_defect=dataset/pipeline_test/defect \\
        --set new_support=dataset/support_5shot \\
        --set new_normal=dataset/eval_normal \\
        --set new_defect=dataset/defect
"""
import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_onnx import Model, list_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", default="backbone_inputs")
    ap.add_argument("--set", action="append", required=True, metavar="NAME=DIR",
                    help="a named folder of photos; repeat for each set")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--matcher", choices=["bf", "flann"],
                    help="SIFT matcher for registration (default: the export's own). Use the same one "
                         "as the device results the dump is compared with - bf is deterministic")
    ap.add_argument("--canonical", action="store_true",
                    help="also save the canonical frame before registration, for every readable photo")
    a = ap.parse_args()

    model = Model(a.export, threads=a.threads, matcher=a.matcher)
    if os.path.exists(os.path.join(a.out, "manifest.json")):
        sys.exit(f"{a.out}/ already holds a dump - choose another --out so two dumps do not mix")
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(a.export, "pi_config.json"), os.path.join(a.out, "pi_config.json"))
    manifest = {"export": a.export, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
                "matcher": a.matcher or model.cfg.get("registration", {}).get("matcher", "bf"),
                "size": model.size, "grid": model.grid, "items": []}

    for spec in a.set:
        if "=" not in spec:
            sys.exit(f"--set wants NAME=DIR, got {spec!r}")
        name, folder = spec.split("=", 1)
        if not os.path.isdir(folder):
            print(f"[skip] {name}: {folder} does not exist")
            continue
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        paths = list_images(folder)
        kept = 0
        for p in paths:
            stem = os.path.splitext(os.path.basename(str(p)))[0]
            rec = {"set": name, "file": os.path.basename(str(p))}
            bgr = cv2.imread(str(p))
            if bgr is None:
                rec["why"] = "unreadable"
            else:
                frame, _, corners = model.canonical(bgr)
                if a.canonical:
                    cv2.imwrite(os.path.join(a.out, name, stem + "_canon.png"), frame)
                    rec.update(canon=f"{name}/{stem}_canon.png", corners=bool(corners))
                warped, pv, st, why = model.register(frame)
                rec.update(why=why, inliers=st.get("inliers"))
                if why == "ok":
                    cv2.imwrite(os.path.join(a.out, name, stem + ".png"), warped)
                    np.save(os.path.join(a.out, name, stem + "_pv.npy"), pv)
                    rec["frame"] = f"{name}/{stem}.png"
                    kept += 1
            manifest["items"].append(rec)
        print(f"{name:<12} {kept}/{len(paths)} registered   ({folder})")

    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nwritten {a.out}/ - copy it to the PC with:  tar czf {a.out}.tgz {a.out}")


if __name__ == "__main__":
    main()
