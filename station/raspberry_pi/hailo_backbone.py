#!/usr/bin/env python3
"""The patch-feature backbone on the AI HAT+ (Hailo-8): WideResNet-50-2 up to layer3.

Why this backbone. DINOv3 cannot run accurately on the Hailo-8 (final feature cosine 0.46: its
attention matrix products are 8-bit only). A frozen ImageNet CNN has no attention. Used PatchCore-
style - layer3, 3x3 local average, L2 per patch - WRN-50-2 gave the deployed pipeline DINOv3's
verdicts with no training (Kaggle T4, 2026-10-04), and after Hailo quantisation the DFC emulator
still gave identical verdicts on both held-out sets (per-patch cosine 0.9989 to fp32). On the chip
`hailortcli run` measured 8.99 FPS (~111 ms) against 3,700 ms for DINOv3 on the Pi CPU.

What runs where:
    chip   raw RGB 0-255 [768, 768, 3] uint8 -> ImageNet normalisation (inside the .hef)
           -> stem, layer1-3 -> layer3 [48, 48, 1024], 16-bit output, dequantised to float32
    host   3x3 average (zero padding, divide by 9, as torch's avg_pool2d) and L2 per patch, fp32

Two networks share one chip here (the YOLO board detector and this backbone), so both are
configured on ONE VDevice with HailoRT's round-robin scheduler, which activates whichever network
has work. A network is never activated by hand on that VDevice.

Standalone check on the Pi, before trusting it in the pipeline:

    python3 Raspi/hailo_backbone.py --hef pi_export_wrn_base/wrn50_l3.hef \\
            --frames backbone_inputs/v3_normal -n 4 --onnx wrn50_l3.onnx \\
            --detector-hef pi_export_v3/board_yolo.hef
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

_VDEVICE = None


def shared_vdevice():
    """One VDevice per process, with the scheduler on, for every network that uses the chip."""
    global _VDEVICE
    if _VDEVICE is None:
        from hailo_platform import HailoSchedulingAlgorithm, VDevice
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        _VDEVICE = VDevice(params)
    return _VDEVICE


def host_features_hwc(l3_hwc):
    """[H, W, C] raw layer3 (the chip's own layout) -> [H, W, C] features: 3x3 local average with
    zero padding, divided by 9 (torch's avg_pool2d(x, 3, 1, 1)), then L2 per patch, in fp32.

    Separable: a 3-tap sum down the rows, then across the columns - the same nine values added,
    in half the passes, and no transposes. The first version (pad in CHW, nine shifted adds,
    transpose back) took 73 ms on the Pi 5 for a 48 x 48 x 1024 map; the chip itself takes ~124.
    """
    f = np.asarray(l3_hwc, dtype=np.float32)
    h, w, c = f.shape
    p = np.zeros((h + 2, w + 2, c), np.float32)
    p[1:-1, 1:-1] = f
    v = p[:-2] + p[1:-1]
    v += p[2:]                                            # [h, w+2, c] vertical 3-sums
    s = v[:, :-2] + v[:, 1:-1]
    s += v[:, 2:]                                         # [h, w, c] the 3x3 sums
    n = np.sqrt(np.einsum("hwc,hwc->hw", s, s))           # the /9 cancels in the L2 normalisation
    s /= np.maximum(n, 1e-12)[..., None]
    return s


def host_features(l3_chw):
    """[C, H, W] layout (onnxruntime's output) -> the same features as host_features_hwc."""
    return host_features_hwc(np.ascontiguousarray(np.asarray(l3_chw).transpose(1, 2, 0)))


class HailoBackbone:
    """warped BGR frame -> [48, 48, 1024] patch features, on the chip plus a few ms of numpy."""

    def __init__(self, hef_path, vdevice=None):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams)
        self.hef = HEF(hef_path)
        vdev = vdevice or shared_vdevice()
        cfg = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.ng = vdev.configure(self.hef, cfg)[0]
        self.in_params = InputVStreamParams.make(self.ng, format_type=FormatType.UINT8)
        self.out_params = OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)
        ii = self.hef.get_input_vstream_infos()[0]
        oo = self.hef.get_output_vstream_infos()[0]
        self.in_name, self.out_name = ii.name, oo.name
        self.in_shape = tuple(int(d) for d in ii.shape)          # (768, 768, 3)
        self.out_shape = tuple(int(d) for d in oo.shape)         # (48, 48, 1024)
        # no activate(): the scheduler activates the network whenever it has a frame to run
        self._pipe = InferVStreams(self.ng, self.in_params, self.out_params)
        self._pipe.__enter__()

    def close(self):
        if getattr(self, "_pipe", None) is not None:
            try:
                self._pipe.__exit__(None, None, None)
            except Exception:
                pass
            self._pipe = None

    def __del__(self):
        self.close()

    def raw(self, warped_bgr):
        """the chip's layer3 output as [H, W, C] float32 (its native layout)"""
        rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != self.in_shape[:2]:
            sys.exit(f"backbone expects a {self.in_shape[1]}x{self.in_shape[0]} frame, got "
                     f"{rgb.shape[1]}x{rgb.shape[0]} - does pi_config.json's image_size match the .hef?")
        out = self._pipe.infer({self.in_name: np.ascontiguousarray(rgb)[None]})[self.out_name]
        return np.asarray(out, dtype=np.float32).reshape(self.out_shape)

    def __call__(self, warped_bgr):
        return host_features_hwc(self.raw(warped_bgr))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hef", required=True)
    ap.add_argument("--frames", required=True, help="folder of registered 768x768 frames (.png/.jpg)")
    ap.add_argument("-n", type=int, default=4)
    ap.add_argument("--onnx", help="fp32 wrn50_l3.onnx: compare the chip's features against it")
    ap.add_argument("--detector-hef", help="also run the YOLO board detector on the same chip")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg")))[:a.n]
    if not paths:
        sys.exit(f"no frames in {a.frames}")
    frames = [cv2.imread(p) for p in paths]

    bb = HailoBackbone(a.hef)
    print(f"backbone {a.hef}: in {bb.in_shape}, out {bb.out_shape}")
    det = None
    if a.detector_hef:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from hailo_detector import HailoBoardDetector
        det = HailoBoardDetector(a.detector_hef, vdevice=shared_vdevice())
        print(f"detector {a.detector_hef} on the same VDevice (scheduler)")

    ref = None
    if a.onnx:
        import onnxruntime as ort
        ref = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)

    bb(frames[0])                                                 # warm-up
    t_chip, t_host, t_det, cos = [], [], [], []
    for p, bgr in zip(paths, frames):
        if det is not None:
            t0 = time.perf_counter()
            d = det.detect(bgr, conf=0.01)
            t_det.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        l3 = bb.raw(bgr)
        t1 = time.perf_counter()
        f = host_features_hwc(l3)
        t2 = time.perf_counter()
        t_chip.append((t1 - t0) * 1000)
        t_host.append((t2 - t1) * 1000)
        line = f"{os.path.basename(p)[-30:]:<32} chip {t_chip[-1]:6.1f} ms  host {t_host[-1]:5.1f} ms"
        if ref is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = ((rgb - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
            fr = host_features(ref.run(None, {ref.get_inputs()[0].name: x})[0][0])
            c = (f * fr).sum(-1).ravel()
            cos.append(c)
            line += f"  | cosine to fp32 median {np.median(c):.5f} min {c.min():.5f}"
        if det is not None:
            line += f"  | detector {t_det[-1]:5.1f} ms {'box' if d is not None else 'NO BOX'}"
        print(line)

    summary = f"\nmedian: chip {np.median(t_chip):.1f} ms, host post-processing {np.median(t_host):.1f} ms"
    if t_det:
        summary += f", detector {np.median(t_det):.1f} ms"
    print(summary)
    if cos:
        c = np.concatenate(cos)
        print(f"cosine to fp32 over {len(cos)} frames: median {np.median(c):.5f}, 5th pct "
              f"{np.percentile(c, 5):.5f}, min {c.min():.5f}   (DFC emulator gave 0.99893 median)")
    bb.close()
    if det is not None:
        det.close()


if __name__ == "__main__":
    main()
