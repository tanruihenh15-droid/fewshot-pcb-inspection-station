#!/usr/bin/env python3
"""Board detection on the AI HAT+ (Hailo-8), replacing the ultralytics call.

Measured on the device: `hailortcli run board_yolo.hef` gives 311.72 FPS, 3.2 ms per frame,
against 334.8 ms for ultralytics on the CPU.

The .hef was cut at the six detection-head convolutions, so the chip returns raw head tensors and
the decode happens here. Cutting later (at the Concat that joins the three flattened scales) was
tried and the allocator refused it: "concat14 errors: Agent infeasible".

    conv41 (80x80x64)  conv42 (80x80x1)   stride 8
    conv52 (40x40x64)  conv53 (40x40x1)   stride 16
    conv62 (20x20x64)  conv63 (20x20x1)   stride 32

64 channels = 4 box sides x 16 DFL bins. Only the single highest-scoring proposal is decoded,
because this pipeline wants one board, so no NMS is needed - an argmax is enough.

Standalone check, which must be run before trusting this in the pipeline:

    python3 Raspi/hailo_detector.py --hef pi_export_v3/board_yolo.hef \\
            --dir dataset/pipeline_test/eval_normal --compare pi_export_v3/board_yolo.pt
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

SIZE = 640
STRIDES = (8, 16, 32)


def letterbox(bgr, s=SIZE):
    """Scale to fit, pad to square with 114 grey - identical to what calibration saw.

    Returns the padded image plus the mapping back to source pixels.
    """
    h, w = bgr.shape[:2]
    r = min(s / h, s / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((s, s, 3), 114, np.uint8)
    top, left = (s - nh) // 2, (s - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


# A host that will run more than one network on the chip IN THIS PROCESS sets this True before
# the first detector is built - station.py --enrol does, because the in-process bank build is a
# second user. It only matters when the backbone is NOT on the Hailo (an ONNX/CPU backbone such
# as DINOv3): with a Hailo backbone inference_onnx has already made the shared VDevice and
# passes it in. Left False, every shipped path keeps the validated single-user behaviour.
SHARE_VDEVICE = False


class HailoBoardDetector:
    """One board box per frame. Keeps the network activated, so each call is just a transfer."""

    def __init__(self, hef_path, vdevice=None):
        """vdevice: a SHARED VDevice with the scheduler on (hailo_backbone.shared_vdevice), when
        another network - the patch backbone - uses the chip too. The scheduler then activates
        each network as it gets work, so this one must not be activated by hand. Without it, the
        detector owns a VDevice and stays activated, as validated on 2026-10-01 - unless
        SHARE_VDEVICE is set, which takes the process-wide scheduled one instead."""
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams,
                                    VDevice)
        self._InferVStreams = InferVStreams
        self.hef = HEF(hef_path)
        if vdevice is None and SHARE_VDEVICE:
            # a bare VDevice() is right only while this detector is the chip's only user; a
            # second one anywhere in the process fails with HAILO_OUT_OF_PHYSICAL_DEVICES (74)
            from hailo_backbone import shared_vdevice
            vdevice = shared_vdevice()
        self.vdev = vdevice if vdevice is not None else VDevice()
        cfg = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.ng = self.vdev.configure(self.hef, cfg)[0]
        self.ng_params = self.ng.create_params()
        self.in_params = InputVStreamParams.make(self.ng, format_type=FormatType.UINT8)
        # FLOAT32 out: HailoRT dequantises and converts FCR to NHWC for us, so the decode below
        # works on ordinary arrays and no scale/zero-point handling is needed here.
        self.out_params = OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)
        self.in_name = self.hef.get_input_vstream_infos()[0].name
        outs = self.hef.get_output_vstream_infos()
        self.out_names = [v.name for v in outs]
        # The head is 64 box channels (4 sides x 16 DFL bins) plus nc class channels, at each
        # of three scales. Reading nc here rather than on the first frame lets the router
        # refuse a one-class .hef before it has run anything.
        cls_ch = {tuple(v.shape)[-1] for v in outs if tuple(v.shape)[-1] != 64}
        self.nc = cls_ch.pop() if len(cls_ch) == 1 else None
        self._act = None
        if vdevice is None:
            # scheduler off: this detector owns the chip, so keep the network activated and
            # every call is just a transfer (validated 2026-10-01). Under the shared scheduled
            # VDevice above, `vdevice` is set and the scheduler activates each network itself.
            self._act = self.ng.activate(self.ng_params)
            self._act.__enter__()
        self._pipe = self._InferVStreams(self.ng, self.in_params, self.out_params)
        self._pipe.__enter__()

    def close(self):
        for ctx in ("_pipe", "_act"):
            c = getattr(self, ctx, None)
            if c is not None:
                try:
                    c.__exit__(None, None, None)
                except Exception:
                    pass
                setattr(self, ctx, None)

    def __del__(self):
        self.close()

    def _group(self, res):
        """-> [(box[H,W,64], cls[H,W,1]), ...] ordered by stride, matched on SHAPE not on name.

        The names are compiler-assigned (conv41, conv42, ...) and would change if the model were
        recompiled; the shapes are a property of the architecture.
        """
        by_side = {}
        for n in self.out_names:
            a = np.squeeze(np.asarray(res[n]), 0) if np.asarray(res[n]).ndim == 4 else np.asarray(res[n])
            by_side.setdefault(a.shape[0], {})[a.shape[-1]] = a
        out = []
        for s in STRIDES:
            side = SIZE // s
            # whatever channel count other than 64 sits at this scale is the class head, so a
            # two-class router .hef works without nc being named here. Demanding exactly 1 was
            # what stopped board2_yolo.hef loading at all.
            cand = [c for c in by_side.get(side, {}) if c != 64]
            if side not in by_side or 64 not in by_side[side] or len(cand) != 1:
                raise RuntimeError(f"stride {s}: expected a {side}x{side} pair of a 64-channel "
                                   f"box tensor and one class tensor, got "
                                   f"{[(k, list(v)) for k, v in by_side.items()]}")
            out.append((by_side[side][64], by_side[side][cand[0]]))
        return out

    def detect(self, bgr, conf=0.25):
        """-> (x1, y1, x2, y2, score) in SOURCE pixels, or None."""
        img, r, left, top = letterbox(bgr)
        res = self._pipe.infer({self.in_name: img[None]})
        levels = self._group(res)

        # the best proposal over all three scales, found on the class maps alone
        best = None
        for li, (box, cls) in enumerate(levels):
            i = int(np.argmax(cls))
            v = float(cls.flat[i])
            if best is None or v > best[0]:
                best = (v, li, i)
        score = 1.0 / (1.0 + np.exp(-best[0]))          # the sigmoid was left off the chip
        if score < conf:
            return None

        li, flat = best[1], best[2]
        box, cls = levels[li]
        side, stride = cls.shape[0], STRIDES[li]
        # cls is [side, side, nc] and flat indexes it in C order, so one argmax picks the cell
        # AND the class. At nc == 1 this is divmod(flat, side), the single-class arithmetic.
        nc = cls.shape[-1]
        gy, gx, ci = flat // (side * nc), (flat // nc) % side, flat % nc
        # every class's score at the winning cell, so a caller can see how close the runner-up
        # was. The margin matters more than the winner's absolute score when routing.
        self.last_scores = 1.0 / (1.0 + np.exp(-cls[gy, gx, :].astype(np.float64)))

        # DFL: 64 channels are 4 sides x 16 bins; the distance is the expectation over the bins
        d = _softmax(box[gy, gx].reshape(4, 16), axis=-1) @ np.arange(16, dtype=np.float32)
        ax, ay = gx + 0.5, gy + 0.5
        x1, y1 = (ax - d[0]) * stride, (ay - d[1]) * stride
        x2, y2 = (ax + d[2]) * stride, (ay + d[3]) * stride

        # undo the letterbox: remove the padding, then the scale
        x1, x2 = (x1 - left) / r, (x2 - left) / r
        y1, y2 = (y1 - top) / r, (y2 - top) / r
        h, w = bgr.shape[:2]
        # the class index is appended, so callers that read d[:4] or d[4] are unchanged
        return (max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2), score, ci)


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--compare", help="also run this ultralytics .pt and report IoU")
    ap.add_argument("-n", type=int, default=0, help="limit the number of photos")
    a = ap.parse_args()

    paths = sorted(p for p in (os.path.join(a.dir, f) for f in os.listdir(a.dir))
                   if p.lower().endswith((".jpg", ".jpeg", ".png")))
    if a.n:
        paths = paths[:a.n]
    if not paths:
        sys.exit(f"no images in {a.dir}")

    det = HailoBoardDetector(a.hef)
    ref = None
    if a.compare:
        from ultralytics import YOLO
        ref = YOLO(a.compare)

    ious, hms, rms, miss = [], [], [], 0
    for p in paths:
        bgr = cv2.imread(p)
        t0 = time.perf_counter()
        h = det.detect(bgr, a.conf)
        hms.append((time.perf_counter() - t0) * 1000)
        line = f"{os.path.basename(p)[-28:]:<30}"
        if h is None:
            miss += 1
            line += "  hailo: no board"
        else:
            line += f"  hailo {int(h[0]):>5},{int(h[1]):>5} {int(h[2] - h[0]):>5}x{int(h[3] - h[1]):<5} conf {h[4]:.3f}"
        if ref is not None:
            t0 = time.perf_counter()
            pr = ref(bgr, conf=a.conf, verbose=False)[0]
            rms.append((time.perf_counter() - t0) * 1000)
            if len(pr.boxes) and h is not None:
                bi = int(np.argmax(pr.boxes.conf.cpu().numpy()))
                r = pr.boxes.xyxy[bi].cpu().numpy()
                v = _iou(h[:4], r)
                ious.append(v)
                line += f"  | ultra conf {float(pr.boxes.conf[bi]):.3f}  IoU {v:.3f}"
            else:
                line += "  | ultra: no box" if not len(pr.boxes) else ""
        print(line)

    det.close()
    print(f"\n{len(paths)} photos | hailo median {np.median(hms):.1f} ms | missed {miss}")
    if rms:
        print(f"ultralytics median {np.median(rms):.1f} ms  -> {np.median(rms)/np.median(hms):.0f}x")
    if ious:
        print(f"IoU with ultralytics: median {np.median(ious):.3f}, min {min(ious):.3f}")
        print("The box only has to CONTAIN the board - board_quad finds the real corners inside "
              "it - so\nIoU above about 0.9 is comfortable and a low minimum matters more than "
              "the median.")


if __name__ == "__main__":
    main()
