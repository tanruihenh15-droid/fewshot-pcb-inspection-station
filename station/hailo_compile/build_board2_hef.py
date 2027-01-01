"""Compile board_yolo to a .hef, cutting the head at the six detection convs.

First attempt cut at /model.22/Sigmoid and /model.22/Concat and the allocator refused:

    No successful assignments: concat14 errors: Agent infeasible

concat14 is the Concat that joins the three scales AFTER each has been reshaped from a feature
map into a flat sequence (6400 + 1600 + 400). Hailo's dataflow places spatial feature maps; a
concatenation of flattened sequences coming from three different strides has nowhere to live.
Cutting before the reshapes gives six ordinary convolution outputs, which is also what Hailo's
own yolov8 flow does.

    cv2.{0,1,2}  [1, 64, S, S]  box, 4 sides x 16 DFL bins     strides 8 / 16 / 32
    cv3.{0,1,2}  [1,  1, S, S]  class logit, one class

The sigmoid and the DFL decode are left to the Pi: a sigmoid over 8400 values and a decode of the
single best proposal are microseconds of numpy, and keeping them off the chip removes any need to
name Hailo's internal layers in the model script.

hailomz is bypassed because the installed Model Zoo wheel ships no cfg/postprocess_config/, which
its yolov8n.alls references; that NMS was engine=cpu anyway.
"""
import glob
import os
import sys

import cv2
import numpy as np
from hailo_sdk_client import ClientRunner

ONNX, CALIB, OUT, SIZE = "board2_yolo.onnx", "calib", "board2_yolo.hef", 640
END = [f"/model.22/cv{b}.{s}/cv{b}.{s}.2/Conv" for s in (0, 1, 2) for b in (2, 3)]

# normalization only: the chip then takes raw 0-255 pixels and divides, so the Pi hands it the
# letterboxed image untouched. No change_output_activation - sigmoid happens on the host.
ALLS = """
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
allocator_param(width_splitter_defuse=disabled)
"""


def letterbox(bgr, s=SIZE):
    """ultralytics-style: scale to fit, pad to square with 114 grey, so calibration sees the
    same input distribution the Pi will send."""
    h, w = bgr.shape[:2]
    r = min(s / h, s / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((s, s, 3), 114, np.uint8)
    top, left = (s - nh) // 2, (s - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out


paths = sorted(glob.glob(os.path.join(CALIB, "*.jpg")) + glob.glob(os.path.join(CALIB, "*.png")))
if len(paths) < 8:
    sys.exit(f"only {len(paths)} calibration images in {CALIB}/")
calib = np.stack([letterbox(cv2.imread(p)[:, :, ::-1]) for p in paths]).astype(np.float32)
print(f"calibration {calib.shape}, range {calib.min():.0f}-{calib.max():.0f}")

runner = ClientRunner(hw_arch="hailo8")
print("\nparse, cutting at the six head convs ...", flush=True)
runner.translate_onnx_model(ONNX, "board2_yolo", end_node_names=END)
runner.save_har("board2_yolo_parsed.har")

runner.load_model_script(ALLS)
print("\noptimize ...", flush=True)
runner.optimize(calib)
runner.save_har("board2_yolo_quantized.har")

print("\ncompile ...", flush=True)
hef = runner.compile()
with open(OUT, "wb") as f:
    f.write(hef)
print(f"\nwritten {OUT}  {os.path.getsize(OUT) / 1e6:.1f} MB")
print("output order is the END list above: "
      + ", ".join(f"{n.split('/')[-2]}" for n in END))
