#!/usr/bin/env python3
"""Time the front of the Pi pipeline on the Jetson Nano: photo decode, YOLO board detection and the
canonical warp (Model.canonical). Together with nano_cpu_stages.py and nano_features.py this closes the
per-board total, which so far started at the Pi's canonical frame.

Detector: the board YOLOv8n exported to ONNX on the Pi (ultralytics, imgsz 640, opset 12) and built
into a TensorRT fp16 engine on the Nano. The ultralytics ONNX output is [1, 5, 8400] = cx, cy, w, h and
the class score with the sigmoid already applied. The Pi's Hailo detector keeps only the single best
proposal (one board per photo, no NMS), and so does this one, with the same letterbox (114 grey,
centred) and the same box -> source-pixel mapping.

Framing: Raspi/inference_onnx.Model.canonical runs unchanged. The TensorRT detector is plugged in as
Model.hailo, the attribute _raw_box() already calls as .detect(bgr, conf), so board_box(), the colour
mask, the corner fit and the warp are the Pi's own code.

Check: every Nano canonical frame is compared with the Pi's <stem>_canon.png from board_dump_canon
(made with the Hailo detector), plus the corners flag from the dump manifest.

Run on the Nano from ~/nano_eval (system python3, it needs the tensorrt module):
    python3 nano_front_stages.py --dump nano_frames --raw nano_raw --config wrn.json \\
        --engine board_yolo_fp16.engine --out front_nano
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "Raspi")]
from inference_onnx import Model  # noqa: E402
from nano_features import Cuda, TrtEngine  # noqa: E402

SIZE = 640
WARMUP = 3


def letterbox(bgr, s=SIZE):
    """identical to Raspi/hailo_detector.letterbox"""
    h, w = bgr.shape[:2]
    r = min(s / h, s / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((s, s, 3), 114, np.uint8)
    top, left = (s - nh) // 2, (s - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


class TrtBoardDetector:
    """Same interface as HailoBoardDetector.detect; records its own pre / infer / post times."""

    def __init__(self, engine_path):
        self.cuda = Cuda()
        self.e = TrtEngine(engine_path, self.cuda)
        self.in_name, self.out_name = self.e.inputs[0], self.e.outputs[0]
        ishape, oshape = self.e.shape[self.in_name], self.e.shape[self.out_name]
        if tuple(ishape) != (1, 3, SIZE, SIZE):
            sys.exit("engine input %s, expected (1, 3, %d, %d)" % (ishape, SIZE, SIZE))
        if len(oshape) != 3 or oshape[1] != 5:
            sys.exit("engine output %s, expected (1, 5, N) of a one-class YOLOv8" % (oshape,))
        self.host_out = np.empty(oshape, np.float32)
        self.t = {}
        print("detector engine: in %s %s, out %s %s" % (self.in_name, ishape, self.out_name, oshape))

    def detect(self, bgr, conf=0.25):
        t0 = time.perf_counter()
        img, r, left, top = letterbox(bgr)
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / np.float32(255.0)
        t1 = time.perf_counter()
        self.cuda.to_device(self.e.buf[self.in_name], np.ascontiguousarray(x))
        self.e.run()
        self.cuda.to_host(self.host_out, self.e.buf[self.out_name])
        t2 = time.perf_counter()
        p = self.host_out[0]
        i = int(np.argmax(p[4]))
        score = float(p[4, i])
        res = None
        if score >= conf:
            cx, cy, w, h = (float(v) for v in p[:4, i])
            x1, x2 = (cx - w / 2 - left) / r, (cx + w / 2 - left) / r
            y1, y2 = (cy - h / 2 - top) / r, (cy + h / 2 - top) / r
            H, W = bgr.shape[:2]
            res = (max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2), score)
        t3 = time.perf_counter()
        self.t = {"det_pre": (t1 - t0) * 1e3, "det_gpu": (t2 - t1) * 1e3, "det_post": (t3 - t2) * 1e3,
                  "score": score}
        return res


def build(cfg, det, mask_scale=None):
    """a Model with only the state canonical() reads. mask_scale None = the config's value (1.0 = validated)"""
    m = Model.__new__(Model)
    m.cfg, m.size = cfg, int(cfg["image_size"])
    m.frame = cfg["frame"]
    m.mask_scale = float(m.frame.get("mask_scale", 1.0)) if mask_scale is None else float(mask_scale)
    m.yolo, m.hailo, m.detector = None, det, "tensorrt"
    # time the corner search (colour mask, morphology, quad) on its own; the rest of rect is the warp
    m.t_quad = 0.0
    quad = m.board_quad

    def timed_quad(img):
        t = time.perf_counter()
        try:
            return quad(img)
        finally:
            m.t_quad += (time.perf_counter() - t) * 1e3
    m.board_quad = timed_quad
    return m


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else float("nan")


def p90(v):
    v = [x for x in v if x is not None]
    return float(np.percentile(v, 90)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="folder with manifest.json and the Pi's <stem>_canon.png")
    ap.add_argument("--raw", required=True, help="folder with the original photos (<set>/<file> or anywhere below)")
    ap.add_argument("--config", required=True, help="pi_config.json of the export (only 'frame' is used)")
    ap.add_argument("--engine", required=True, help="TensorRT engine of the board YOLO")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="test,ref5_L3b")
    ap.add_argument("--save-canon", metavar="DIR", help="also save the Nano canonical frames here")
    ap.add_argument("--threads", type=int, default=4, help="cv2.setNumThreads")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mask-scale", type=float, default=None,
                    help="corner search on the crop scaled by this (e.g. 0.5, 0.25); default = config (1.0)")
    a = ap.parse_args()

    cv2.setNumThreads(a.threads)
    cfg = json.load(open(a.config))
    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    want = a.sets.split(",")
    items = [it for it in man["items"] if it.get("canon") and
             (it["set"] in want or ("test" in want and "_test_" in it["set"]))]
    if a.limit:
        items = items[:a.limit]

    # index the photos by name, so the raw tree may be laid out either way
    index = {}
    for root, _, files in os.walk(a.raw):
        for f in files:
            index.setdefault(f, os.path.join(root, f))

    det = TrtBoardDetector(a.engine)
    m = build(cfg, det, a.mask_scale)
    print("mask scale %g" % m.mask_scale)
    os.makedirs(a.out, exist_ok=True)
    rows, missing = [], []
    for k, it in enumerate(items):
        p = os.path.join(a.raw, it["set"], it["file"])
        if not os.path.exists(p):
            p = index.get(it["file"])
        if p is None:
            missing.append(it["file"])
            continue
        t0 = time.perf_counter()
        bgr = cv2.imread(p)
        t1 = time.perf_counter()
        m.t_quad = 0.0
        canon, frac, corners = m.canonical(bgr)
        t2 = time.perf_counter()
        dt = dict(det.t)
        det_ms = dt["det_pre"] + dt["det_gpu"] + dt["det_post"]
        pi = cv2.imread(os.path.join(a.dump, it["canon"]))
        if pi is not None and pi.shape == canon.shape:
            d = np.abs(pi.astype(np.int16) - canon.astype(np.int16))
            mean_d, max_d = float(d.mean()), int(d.max())
        else:
            mean_d = max_d = None
        if a.save_canon:
            o = os.path.join(a.save_canon, it["canon"])
            os.makedirs(os.path.dirname(o), exist_ok=True)
            cv2.imwrite(o, canon)
        warm = k >= WARMUP
        rows.append({
            "file": it["file"], "set": it["set"], "h": bgr.shape[0], "w": bgr.shape[1],
            "ms_read": (t1 - t0) * 1e3 if warm else None,
            "ms_det_pre": dt["det_pre"] if warm else None, "ms_det_gpu": dt["det_gpu"] if warm else None,
            "ms_det_post": dt["det_post"] if warm else None, "ms_detect": det_ms if warm else None,
            "ms_rect": (t2 - t1) * 1e3 - det_ms if warm else None,
            "ms_quad": m.t_quad if warm else None,
            "ms_warp": (t2 - t1) * 1e3 - det_ms - m.t_quad if warm else None,
            "ms_front": (t2 - t0) * 1e3 if warm else None,
            "det_score": round(dt["score"], 4), "box_frac": None if frac is None else round(float(frac), 4),
            "corners": bool(corners), "pi_corners": it.get("corners"),
            "canon_meandiff": None if mean_d is None else round(mean_d, 3), "canon_maxdiff": max_d,
        })
        if (k + 1) % 50 == 0:
            print("%d/%d  front median %.1f ms" % (k + 1, len(items), med([r["ms_front"] for r in rows])))
            sys.stdout.flush()

    with open(os.path.join(a.out, "front_stages.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    col = lambda c: [r[c] for r in rows]  # noqa: E731
    md = [r["canon_meandiff"] for r in rows if r["canon_meandiff"] is not None]
    print("photos %d (%dx%d), missing %d" % (len(rows), rows[0]["w"], rows[0]["h"], len(missing)))
    print("median ms over %d frames: read %.1f  detect %.1f (pre %.1f, gpu %.1f, post %.1f)  rect %.1f  "
          "front %.1f (p90 %.1f)" % (len([x for x in col("ms_front") if x is not None]), med(col("ms_read")),
                                     med(col("ms_detect")), med(col("ms_det_pre")), med(col("ms_det_gpu")),
                                     med(col("ms_det_post")), med(col("ms_rect")), med(col("ms_front")),
                                     p90(col("ms_front"))))
    print("rect split: corner search %.1f ms, crop + warp + resize %.1f ms" % (med(col("ms_quad")), med(col("ms_warp"))))
    print("board found %d/%d (min score %.3f), corners %d/%d, corners flag same as the Pi %d/%d" % (
        sum(1 for r in rows if r["box_frac"]), len(rows), min(col("det_score")),
        sum(col("corners")), len(rows), sum(1 for r in rows if r["corners"] == r["pi_corners"]), len(rows)))
    if md:
        print("canonical vs Pi: mean |diff| median %.3f, p90 %.3f, max %.3f; frames with mean |diff| > 2: %d; "
              "identical %d/%d" % (np.median(md), np.percentile(md, 90), max(md), sum(1 for x in md if x > 2),
                                   sum(1 for r in rows if r["canon_maxdiff"] == 0), len(md)))
    info = {"engine": a.engine, "config": a.config, "mask_scale": m.mask_scale, "frames": len(rows), "missing": missing[:20],
            "opencv": cv2.__version__, "cv2_threads": cv2.getNumThreads(), "numpy": np.__version__,
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print("written %s/front_stages.csv" % a.out)


if __name__ == "__main__":
    main()
