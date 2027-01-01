#!/usr/bin/env python3
"""Build the starting folder for a CNN backbone that runs on the Pi's CPU instead of the Hailo-8.

    pi_export_wrn_L3b_bf/  ->  pi_export_effb4_cpu_base/   (this script)
                           ->  pi_export_effb4_cpu/        (rebuild_bank.py: bank + thresholds on the device)

Everything except the backbone is carried over from the source export unchanged: template, board
detector (still the Hailo YOLO, as deployed), BF matcher, the five named references, scoring rule
and GEMM settings. The graph is a raw CNN stage (wrn50_l3.onnx, effb4_s16.onnx from
hailo_toolchain) and backbone.kind "cnn" applies the Hailo path's own host post-processing, so the
two CPU exports and the deployed Hailo export differ only in the backbone and where it runs.

Like make_wrn_export.py, the base folder is NOT inspectable until rebuild_bank.py replaces the bank.

    cd ~/yolo_project && source venv/bin/activate
    python Raspi/make_cnn_export.py --onnx pi_bench/effb4_s16.onnx --out pi_export_effb4_cpu_base
    python Raspi/rebuild_bank.py --export pi_export_effb4_cpu_base --refs dataset/ref5_L3b --out pi_export_effb4_cpu --threads 4
"""
import argparse
import json
import os
import shutil
import sys

MODELS = {
    "wrn50_l3.onnx": "WideResNet-50-2 up to layer3, ImageNet weights, frozen, on the CPU (ONNX Runtime); "
                     "3x3 local average + L2 per patch on the host",
    "effb4_s16.onnx": "EfficientNet-B4 up to features.5 (stride 16, 160 channels), ImageNet weights, frozen, "
                      "on the CPU (ONNX Runtime); 3x3 local average + L2 per patch on the host",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="pi_export_wrn_L3b_bf")
    ap.add_argument("--onnx", required=True, help="raw-stage CNN graph, e.g. pi_bench/effb4_s16.onnx")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    name = os.path.basename(a.onnx)
    if not os.path.exists(a.onnx):
        sys.exit(f"{a.onnx} not found - copy it to the Pi first")
    if not os.path.exists(os.path.join(a.src, "pi_config.json")):
        sys.exit(f"{a.src}/pi_config.json not found")

    os.makedirs(a.out, exist_ok=True)
    for f in ("template.png", "board_yolo.pt", "board_yolo.hef", "support_grids.npy", "support_valid.npy"):
        src = os.path.join(a.src, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f))
    shutil.copy(a.onnx, os.path.join(a.out, name))

    cfg = json.load(open(os.path.join(a.src, "pi_config.json")))
    cfg["backbone"] = {"kind": "cnn", "model": MODELS.get(name, name)}
    cfg["onnx"] = name
    for k in ("rebuilt_with", "created"):
        cfg.pop(k, None)
    cfg["status"] = f"BASE ONLY - bank and thresholds are {a.src}'s; run rebuild_bank.py before use"
    json.dump(cfg, open(os.path.join(a.out, "pi_config.json"), "w"), indent=2)

    refs = cfg.get("supports") or cfg.get("references") or []
    print(f"written {a.out}: " + ", ".join(sorted(os.listdir(a.out))))
    print(f"backbone cnn {name} | detector {cfg['frame'].get('detector', 'ultralytics')} | "
          f"matcher {cfg['registration'].get('matcher', 'bf') if 'registration' in cfg else '?'} | "
          f"scorer {cfg['scoring'].get('scorer', 'einsum')} | references {len(refs)}")


if __name__ == "__main__":
    main()
