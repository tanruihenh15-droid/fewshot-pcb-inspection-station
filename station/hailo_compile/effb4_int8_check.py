#!/usr/bin/env python3
"""EfficientNet-B4 stride 16 as an ONNX Runtime int8 model: does it keep the fp32 features?

Hailo's 8-bit model fell to a per-patch cosine of 0.545 (depthwise layers). ONNX Runtime quantises
differently (per-channel QDQ), so that result does not carry over and is tested here. This is the
cheap first gate: if the cosine is not close to 1, the model is not worth timing on the Pi.

Calibration uses reference frames, evaluation uses other frames. The cosine is taken on the final
features the scorer sees (3x3 local average + L2 per patch), as for WRN and for Hailo's 0.545.

On the laptop, from the FYP Project folder, with backbone_inputs.tgz unpacked into --inputs:
    python hailo_toolchain/pi_bench/effb4_int8_check.py --inputs <folder> --out <folder>
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "effb4_s16.onnx")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VARIANTS = {
    "minmax": dict(calibrate_method=CalibrationMethod.MinMax),
    "minmax_rr": dict(calibrate_method=CalibrationMethod.MinMax, reduce_range=True),   # 7-bit weights, no x86 saturation
    # histograms hold every intermediate tensor, so these need --cal 1 on the laptop
    "pct9999": dict(calibrate_method=CalibrationMethod.Percentile,
                    extra_options={"CalibMaxIntermediateOutputs": 1, "CalibPercentile": 99.99}),
}


def load(path):
    bgr = cv2.imread(path)
    assert bgr is not None and bgr.shape == (768, 768, 3), (path, None if bgr is None else bgr.shape)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def features(raw):
    """[1, C, G, G] -> [G * G, C]: 3x3 average with zero padding (as avg_pool2d(x, 3, 1, 1)), then L2."""
    f = np.pad(raw[0], ((0, 0), (1, 1), (1, 1)))
    v = f[:, :-2] + f[:, 1:-1] + f[:, 2:]
    s = (v[:, :, :-2] + v[:, :, 1:-1] + v[:, :, 2:]) / 9
    s = s.reshape(s.shape[0], -1).T
    return s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-12)


class Frames(CalibrationDataReader):
    def __init__(self, paths):
        self.left = list(paths)

    def get_next(self):
        return {"image": load(self.left.pop())} if self.left else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal", type=int, default=10)
    ap.add_argument("--eval", type=int, default=12)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()

    sets = sorted(d for d in os.listdir(a.inputs) if os.path.isdir(os.path.join(a.inputs, d)))
    frames = {s: sorted(glob.glob(os.path.join(a.inputs, s, "*.png"))) for s in sets}
    print({s: len(v) for s, v in frames.items()})
    cal = frames["v3_support"][:: max(1, len(frames["v3_support"]) // a.cal)][:a.cal]
    pool = [p for s, v in frames.items() if s != "v3_support" for p in v]
    test = pool[:: max(1, len(pool) // a.eval)][:a.eval]
    print(f"calibration {len(cal)} frames, evaluation {len(test)} frames")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    base = ort.InferenceSession(SRC, so, providers=["CPUExecutionProvider"])
    ref = [features(base.run(None, {"image": load(p)})[0]) for p in test]

    print(f"{'variant':<12}{'median':>9}{'5th pct':>9}{'min':>9}{'MB':>7}{'ms x86':>8}")
    for name in a.variants.split(","):
        kw = VARIANTS[name]
        dst = os.path.join(a.out, f"effb4_s16_int8_{name}.onnx")
        t0 = time.time()
        quantize_static(SRC, dst, Frames(cal), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, per_channel=True, **kw)
        s = ort.InferenceSession(dst, so, providers=["CPUExecutionProvider"])
        cos, ms = [], []
        for p, r in zip(test, ref):
            x = load(p)
            t = time.perf_counter()
            raw = s.run(None, {"image": x})[0]
            ms.append(1000 * (time.perf_counter() - t))
            cos.append((features(raw) * r).sum(1))
        c = np.concatenate(cos)
        print(f"{name:<12}{np.median(c):>9.4f}{np.percentile(c, 5):>9.4f}{c.min():>9.4f}"
              f"{os.path.getsize(dst) / 1e6:>7.1f}{np.median(ms):>8.0f}   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
