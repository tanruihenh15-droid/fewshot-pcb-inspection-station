#!/usr/bin/env python3
"""Which product is on the rig? One two-class YOLO decides, and the station routes it.

The station is built around ONE product: an export carries the bank, the template and the
thresholds for a single board, and its detector only has to find that board in the frame. With
two products on the same rig that is one decision short - something has to say WHICH board this
is before the right bank can be chosen.

board2_yolo does both jobs in one pass. It was trained (router/yolo_two_board_train.ipynb,
YOLOv8-nano, 640 px, 101 epochs) on the two Roboflow sets merged under a FIXED class order:

    0 = custom_board      the perfboard
    1 = d1_r32            the WeMos D1 R32 (ESP32)

so the class index it returns picks the export, and the box it returns is the same board box
the per-export detector would have produced. The station hands that box straight to the chosen
model, which is why routing costs one detector pass in total and not two.

Three backends, same decode contract:

    .hef    the Hailo-8, via hailo_detector.HailoBoardDetector (raw heads + DFL here)
    .onnx   onnxruntime on the CPU - the ultralytics export, already decoded to xywh
    .pt     ultralytics on the CPU

The .onnx path exists so the decode can be checked on a laptop with no Hailo and no torch, and
so there is a fallback that needs neither.

    python3 Raspi/router.py --config router.json --dir some_photos
    python3 Raspi/router.py --config router.json --image one.jpg
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hailo_detector import letterbox, SIZE                       # noqa: E402

# The training notebook fixed this order and the Pi relies on it. It is NOT a default to be
# edited: changing it here silently sends every board to the other product's bank.
CLASSES = ["custom_board", "d1_r32"]


def load_config(path):
    """router.json -> the checked config.

    Export folders are deliberately NOT required to exist yet: a new product's export is built
    on the day from fresh reference photos, and the station checks the folder when it actually
    loads it. What IS checked here is the part that cannot be fixed later without noticing -
    that every product key is a class the model can emit.
    """
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    weights = cfg.get("weights")
    if not weights:
        sys.exit(f"{path}: no \"weights\" - point it at board2_yolo.hef, .onnx or .pt")
    if not os.path.isabs(weights):
        weights = os.path.join(base, weights)
    if not os.path.exists(weights):
        sys.exit(f"{path}: weights {weights} not found")
    products = cfg.get("products") or {}
    if not products:
        sys.exit(f"{path}: no \"products\" - map each class to its export, e.g.\n"
                 '  "products": {"custom_board": {"label": "Custom Board_1", '
                 '"export": "pi_export_wrn_L5"}}')
    unknown = [k for k in products if k not in CLASSES]
    if unknown:
        sys.exit(f"{path}: product key(s) {unknown} are not classes of board2_yolo "
                 f"(it emits {CLASSES}). Fix the key, not router.py's CLASSES.")
    for k, v in products.items():
        if not isinstance(v, dict) or not v.get("export"):
            sys.exit(f'{path}: products.{k} needs an "export"')
        v.setdefault("label", k)
    return {"weights": weights, "conf": float(cfg.get("conf", 0.5)),
            "products": products, "base": base,
            "min_box_frac": float(cfg.get("min_box_frac", 0.0)),
            # A box that is essentially the whole photo is the detector shrugging, not a
            # located board: an empty rig scored 0.42 as custom_board with box_frac 0.996
            # (2026-12-16). Real boards sit at 0.37-0.75 of the frame.
            "max_box_frac": float(cfg.get("max_box_frac", 0.92))}


class BoardRouter:
    """-> {"key","label","export","conf","cls","box"} for the best board in the frame, or None."""

    def __init__(self, cfg, threads=0, vdevice=None):
        self.cfg = cfg if isinstance(cfg, dict) and "products" in cfg else load_config(cfg)
        self.weights = self.cfg["weights"]
        self.conf = self.cfg["conf"]
        self.kind = os.path.splitext(self.weights)[1].lower().lstrip(".")
        self.names = list(CLASSES)
        self._det = self._sess = self._yolo = None
        if self.kind == "hef":
            from hailo_detector import HailoBoardDetector
            self._det = HailoBoardDetector(self.weights, vdevice=vdevice)
            nc = getattr(self._det, "nc", 1)
            if nc != len(CLASSES):
                sys.exit(f"{self.weights} has {nc} class channel(s); the router needs "
                         f"{len(CLASSES)} ({CLASSES}). Is this the per-product board_yolo.hef?")
        elif self.kind == "onnx":
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = int(threads)
            self._sess = ort.InferenceSession(self.weights, so, providers=["CPUExecutionProvider"])
            self._in = self._sess.get_inputs()[0].name
            shape = self._sess.get_outputs()[0].shape
            # ultralytics exports (1, 4 + nc, anchors)
            nc = (int(shape[1]) - 4) if isinstance(shape[1], int) else len(CLASSES)
            if nc != len(CLASSES):
                sys.exit(f"{self.weights} predicts {nc} classes; the router needs {len(CLASSES)}")
        elif self.kind == "pt":
            from ultralytics import YOLO
            self._yolo = YOLO(self.weights)
            got = [str(v) for _, v in sorted(dict(self._yolo.names).items())]
            if got != CLASSES:
                sys.exit(f"{self.weights} has classes {got}; the router needs exactly {CLASSES} "
                         f"IN THAT ORDER - the index is what picks the export")
        else:
            sys.exit(f"{self.weights}: expected a .hef, .onnx or .pt")

    # ------------------------------------------------------------------ backends
    def _raw(self, bgr):
        """-> (x1, y1, x2, y2, score, cls) in SOURCE pixels, or None"""
        if self._det is not None:
            d = self._det.detect(bgr, conf=self.conf)
            if d is None:
                return None
            # the generalised detector appends the class; a one-class .hef would not, and the
            # constructor has already refused that case
            return tuple(d[:5]) + (int(d[5]),), getattr(self._det, "last_scores", None)
        if self._yolo is not None:
            pred = self._yolo(bgr, conf=self.conf, verbose=False)[0]
            if not len(pred.boxes):
                return None
            c = pred.boxes.conf.cpu().numpy()
            i = int(np.argmax(c))
            x1, y1, x2, y2 = pred.boxes.xyxy[i].cpu().numpy()
            # ultralytics gives only the winning class per box, so there is no runner-up here
            return (float(x1), float(y1), float(x2), float(y2), float(c[i]),
                    int(pred.boxes.cls.cpu().numpy()[i])), None
        img, r, left, top = letterbox(bgr)
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = np.asarray(self._sess.run(None, {self._in: x})[0])[0]      # (4 + nc, anchors)
        scores = out[4:4 + len(CLASSES)]
        cls = scores.argmax(0)
        best_per_anchor = scores.max(0)
        a = int(best_per_anchor.argmax())
        score = float(best_per_anchor[a])
        if score < self.conf:
            return None
        xc, yc, bw, bh = (float(v) for v in out[:4, a])
        x1, y1, x2, y2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
        x1, x2 = (x1 - left) / r, (x2 - left) / r                        # undo the letterbox
        y1, y2 = (y1 - top) / r, (y2 - top) / r
        h, w = bgr.shape[:2]
        return ((max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2),
                 score, int(cls[a])), np.asarray(scores[:, a], dtype=float))

    # ------------------------------------------------------------------ the decision
    def identify(self, bgr):
        t0 = time.perf_counter()
        got = self._raw(bgr)
        ms = (time.perf_counter() - t0) * 1000
        if got is None:
            return None
        d, scores = got
        x1, y1, x2, y2, score, ci = d
        if not (0 <= ci < len(CLASSES)):
            return None
        key = CLASSES[ci]
        frac = ((x2 - x1) * (y2 - y1)) / float(bgr.shape[0] * bgr.shape[1])
        if frac < self.cfg["min_box_frac"]:
            return None                       # a box this small is a component, not a board
        if frac > self.cfg["max_box_frac"]:
            return None                       # a box this big is the whole photo, not a board
        p = self.cfg["products"].get(key)
        # how far ahead of the runner-up this class was. None on the .pt backend, which does
        # not expose the losing classes.
        margin = None
        if scores is not None and len(scores) > 1:
            srt = np.sort(np.asarray(scores, dtype=float))
            margin = float(srt[-1] - srt[-2])
        return {"key": key, "cls": ci, "conf": float(score), "margin": margin,
                "box": (x1, y1, x2, y2),
                "box_frac": float(frac), "ms": ms,
                "label": (p or {}).get("label", key),
                "export": (p or {}).get("export"),
                "configured": p is not None}


def attach(model, cfg, threads=0):
    """Make `model` take its board box from the two-class router instead of its own detector.

    Measured 2026-12-12 on eight perfboard photos: moving the box by 8 % changes the 768x768
    canonical warp by 24-43 grey levels on average, because in quad mode the hue the board mask
    is built from is sampled inside the cropped region - a different box finds a different quad
    and warps a different image. So a bank built through one detector cannot be judged through
    another: whatever builds the bank and whatever scores the board must use the same box.

    Wrapping the bound canonical() covers every call site at once (references, presence warps,
    a new template, scoring) and leaves the detector itself untouched. Returns the router, whose
    .seen list records the class of each frame in order.
    """
    r = BoardRouter(cfg, threads=threads)
    inner, seen = model.canonical, []
    r.seen = seen

    def routed_canonical(bgr):
        d = r.identify(bgr)
        seen.append(d["key"] if d else None)
        model._box_in = tuple(float(v) for v in d["box"]) if d else None
        try:
            return inner(bgr)
        finally:
            model._box_in = None          # a stale box must never crop the next frame

    model.canonical = routed_canonical
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="router.json")
    ap.add_argument("--image", help="one photo")
    ap.add_argument("--dir", help="every photo in a folder")
    ap.add_argument("--expect", help="the class every photo in --dir should come back as, "
                                     "so the run reports an accuracy instead of a list")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if not a.image and not a.dir:
        ap.error("give --image or --dir")

    r = BoardRouter(load_config(a.config), threads=a.threads)
    print(f"router {os.path.basename(r.weights)} ({r.kind}) | conf {r.conf} | "
          f"classes {CLASSES} | products {sorted(r.cfg['products'])}\n")

    paths = [a.image] if a.image else sorted(
        os.path.join(a.dir, f) for f in os.listdir(a.dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png")))
    hit = miss = none = 0
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is None:
            print(f"{os.path.basename(p):<46} unreadable")
            continue
        d = r.identify(bgr)
        if d is None:
            none += 1
            print(f"{os.path.basename(p):<46} no board found")
            continue
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        mark = ""
        if a.expect:
            ok = d["key"] == a.expect
            hit, miss = hit + ok, miss + (not ok)
            mark = "  ok" if ok else "  WRONG (expected %s)" % a.expect
        print(f"{os.path.basename(p):<46} {d['label']:<22} conf {d['conf']:.3f}  "
              f"{x2 - x1:>4}x{y2 - y1:<4} {d['box_frac'] * 100:4.1f}%  {d['ms']:5.0f} ms"
              f"{'' if d['configured'] else '  [no export configured]'}{mark}")
    if a.expect:
        print(f"\n{hit}/{hit + miss + none} correct   {miss} wrong class   {none} no board")


if __name__ == "__main__":
    main()
