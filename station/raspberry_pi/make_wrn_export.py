#!/usr/bin/env python3
"""Build the starting folder for the Hailo WRN-50-2 backbone from an existing export.

    pi_export_v3/  ->  pi_export_wrn_base/   (this script)
                   ->  pi_export_wrn/         (rebuild_bank.py: bank + thresholds from the CHIP)

The base folder is NOT inspectable: its support_grids.npy and thresholds are still DINOv3's (768-d)
and only stand in until rebuild_bank.py replaces them with features the deployed backbone computes.
Everything else - template, board detector, registration, scoring rule - is carried over unchanged.

The references are named explicitly, anchor first: support_5shot/ holds 10 photos, the v3 bank used
the install-procedure five (0000 0001 0004 0010 0014, anchor 0004), and rebuild_bank.py would
otherwise take every image in the folder. Model.anchor_feat = S[0], so the order matters.

    cd ~/yolo_project && source venv/bin/activate
    python Raspi/make_wrn_export.py --src pi_export_v3 --hef wrn50_l3.hef --out pi_export_wrn_base
    python Raspi/rebuild_bank.py --export pi_export_wrn_base --refs dataset/pipeline_test/support_5shot --out pi_export_wrn
"""
import argparse
import json
import os
import shutil
import sys

V3_SUPPORTS = [                       # anchor first
    "support_5shot_20260919_004836_0004.jpg",
    "support_5shot_20260919_004658_0000.jpg",
    "support_5shot_20260919_004737_0001.jpg",
    "support_5shot_20260919_005030_0010.jpg",
    "support_5shot_20260919_005142_0014.jpg",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="pi_export_v3")
    ap.add_argument("--hef", default="wrn50_l3.hef")
    ap.add_argument("--out", default="pi_export_wrn_base")
    ap.add_argument("--refs", default="dataset/pipeline_test/support_5shot",
                    help="only used to check that the five named references exist")
    a = ap.parse_args()

    if not os.path.exists(a.hef):
        sys.exit(f"{a.hef} not found - copy wrn50_l3.hef to the Pi first")
    missing = [n for n in V3_SUPPORTS if not os.path.exists(os.path.join(a.refs, n))]
    if missing:
        sys.exit(f"references missing from {a.refs}: {missing}")

    os.makedirs(a.out, exist_ok=True)
    for f in ("template.png", "board_yolo.pt", "board_yolo.hef", "support_grids.npy", "support_valid.npy"):
        src = os.path.join(a.src, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f))
    shutil.copy(a.hef, os.path.join(a.out, "wrn50_l3.hef"))

    cfg = json.load(open(os.path.join(a.src, "pi_config.json")))
    cfg["backbone"] = {"kind": "hailo", "hef": "wrn50_l3.hef",
                       "model": "WideResNet-50-2 up to layer3, ImageNet weights, frozen; "
                                "3x3 local average + L2 per patch on the host"}
    cfg["onnx"] = "wrn50_l3.hef"      # the file rebuild_bank.py carries over and the dashboard names
    cfg["supports"] = V3_SUPPORTS
    cfg["status"] = "BASE ONLY - bank and thresholds are DINOv3's; run rebuild_bank.py before use"
    json.dump(cfg, open(os.path.join(a.out, "pi_config.json"), "w"), indent=2)

    print(f"written {a.out}: " + ", ".join(sorted(os.listdir(a.out))))
    print(f"detector: {cfg['frame'].get('detector', 'ultralytics')} | references: {len(V3_SUPPORTS)}, "
          f"anchor {V3_SUPPORTS[0]}")
    print(f"\nnext:  python Raspi/rebuild_bank.py --export {a.out} --refs {a.refs} --out pi_export_wrn")


if __name__ == "__main__":
    main()
