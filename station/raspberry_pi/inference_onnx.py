#!/usr/bin/env python3
"""On-device inspection for the custom perfboard.

Reads one folder exported from the notebook and nothing else. Every constant, gate and threshold comes from
`pi_config.json`, so the device cannot drift from what was validated, and a new product is a new folder.

    pi_export/
        dinov3_s16_<size>_<precision>.onnx   frozen backbone, L2-normalised patch features
        support_grids.npy                    registered reference features [k, G, G, 768] float16
        support_valid.npy                    which reference patches are real [k, G, G]
        template.png                         the anchor frame that SIFT registers onto
        board_yolo.pt                        board detector (optional, see frame.mode)
        pi_config.json

One board goes through
    photo -> YOLO board box -> board colour mask -> four corners -> upright frame
          -> SIFT onto the template -> DINOv3 -> position window against the references
          -> top-K mean distance / threshold -> NG above 1.0

frame.mode "box_only" (the WeMos D1 R32 without the lamp): the black board on the dark mat has no
outline the corner finder can trace, so the padded YOLO box itself is resized to the frame and SIFT
does all of the alignment. It needs a detector; no box = INVALID. frame.yolo_class (optional, the
ultralytics detector only) keeps boxes of that class name alone, for the two-class board YOLO.

A frame that cannot be registered is an INVALID measurement, not a defect. The line asks for another photo.

Second stage "presence" (optional, pi_config.json "presence", built by rebuild_bank.py --presence): a
missing small part exposes its bright bare pads, a change far below one backbone patch but large in the
pixels. Every component outline found in the silkscreen of the template is checked on a near-native
warp of the same registration: feature = median grey inside the outline / median grey of the board
centre; distance = how far outside the references' min-max range, in units of that range; threshold =
the worst leave-one-out distance among the references. A board is NG when either stage says so.
It is blind to the part's markings and orientation, which is what keeps it quiet on new boards.

    python3 inference_onnx.py --image board.jpg
    python3 inference_onnx.py --dir ~/boards --csv results.csv
    python3 inference_onnx.py --dir ~/normals --calibrate      # threshold from normal boards at install
    python3 inference_onnx.py --image board.jpg --bench        # per-stage milliseconds
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # backbone.kind "cnn" only; the .hef does
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)    # the same normalisation on the chip


# ---------------------------------------------------------------- presence stage helpers
PRESENCE_DEFAULTS = {"size": 2304, "hue": [85, 110], "sat_min": 30, "val_min": 90, "min_area_frac": 7.5e-5,
                     "max_side_frac": 0.217, "fill_min": 0.6, "part_p90_min": 70, "inset_frac": 0.00174,
                     "centre": [0.13, 0.87], "span_floor": 0.02}


def find_silk_rois(img, p):
    """component outlines in the silkscreen: the holes of closed cyan rectangles, [[x, y, w, h], ...]

    A hole that holds no bright metal (its 90th-percentile grey under part_p90_min) is the inside of a
    printed letter, not a footprint, and is dropped.
    """
    S = img.shape[0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, Sa, V = cv2.split(hsv)
    silk = ((H >= p["hue"][0]) & (H <= p["hue"][1]) & (Sa >= p["sat_min"]) & (V >= p["val_min"])).astype(np.uint8) * 255
    k = max(3, int(round(5 * S / 2304)) | 1)
    silk = cv2.morphologyEx(silk, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, hier = cv2.findContours(silk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        a = cv2.contourArea(c)
        if a < p["min_area_frac"] * S * S or max(w, h) > p["max_side_frac"] * S or a / (w * h) < p["fill_min"]:
            continue
        i = max(1, int(round(p["inset_frac"] * S)))        # inside the outline, the cyan edge left out
        if np.percentile(gray[y + i:y + h - i, x + i:x + w - i], 90) < p["part_p90_min"]:
            continue
        out.append([int(x), int(y), int(w), int(h)])
    return out


def presence_features(warped_gray, rois, p):
    """median grey inside each outline (inset), divided by the median grey of the board centre"""
    S = warped_gray.shape[0]
    c0, c1 = int(p["centre"][0] * S), int(p["centre"][1] * S)
    glob = float(np.median(warped_gray[c0:c1, c0:c1])) or 1.0
    i = max(1, int(round(p["inset_frac"] * S)))
    return np.array([float(np.median(warped_gray[y + i:y + h - i, x + i:x + w - i])) / glob
                     for x, y, w, h in rois], np.float32)


HEAT_VMAX = 1.25     # heat map colour scale, threshold units: >= 1.25 x the threshold is full red, 1.0 is orange


def heat_colour(h):
    """colour a heat map on a FIXED scale (threshold units), so one colour means the same score on every board
    and one very bad spot cannot wash every other one out to blue"""
    return cv2.applyColorMap(np.uint8(255 * np.clip(np.nan_to_num(h) / HEAT_VMAX, 0, 1)), cv2.COLORMAP_JET)


def smooth_map(d, sigma):
    """Gaussian blur of a patch map that ignores NaN (edge rings, unmapped patches) and keeps them NaN"""
    v = np.isfinite(d)
    k = int(2 * round(3 * sigma) + 1)
    A = cv2.GaussianBlur(np.where(v, d, 0).astype(np.float32), (k, k), sigma)
    W = cv2.GaussianBlur(v.astype(np.float32), (k, k), sigma)
    return np.where(v, A / np.maximum(W, 1e-6), np.nan)


def presence_distance(F, lo, hi, span):
    return np.maximum(F - hi, lo - F) / span


# ---------------------------------------------------------------- artefacts
def mode_radius(name):
    """"R3" -> 3. A radius of grid-1 or more covers the whole grid, which is GLOBAL matching."""
    return int(str(name)[1:])


class Model:
    def __init__(self, export_dir, threads=0, onnx=None, tile=None, matcher=None,
                 detector=None, scorer=None, gemm_tile=None, mask_scale=None):
        self.dir = export_dir
        with open(os.path.join(export_dir, "pi_config.json")) as f:
            self.cfg = json.load(f)
        c = self.cfg
        self.size = int(c["image_size"])
        self.grid = int(c["grid"])
        self.patch = int(c["patch_size"])
        # "tiles": T > 1 builds the canonical frame at T x image_size and runs the backbone on the T x T tiles
        # of it, each at its own image_size, then stitches the patch grids. Everything downstream (frame,
        # registration, patch-valid mask, window scoring) works on the stitched T x grid, so a part T times
        # smaller than a patch at 1 tile covers a whole patch. The backbone and its input size are unchanged.
        self.tiles = int(c.get("tiles", 1))
        # scoring.smooth_sigma (patches of the 1-tile grid; 0 = off): NaN-aware Gaussian on the patch-distance map
        # before the top-K mean. DINOv3's map is speckled - single noisy patches set the A3 threshold and a small
        # defect lights only 1-2 patches - so smoothing turns both into blobs. Round 2 (2026-11-30): DINOv3
        # missing capacitor 2-4/7 -> 7/7 with no extra false alarm; WRN gains nothing. The thresholds must be
        # built with the same sigma (rebuild_bank.py does, it scores through this function).
        self.smooth = float(c.get("scoring", {}).get("smooth_sigma", 0.0)) * self.tiles
        pr = c.get("presence")
        self.presence = None
        if pr and pr.get("rois"):
            self.presence = {**PRESENCE_DEFAULTS, **pr}
            for k in ("lo", "hi", "span"):
                self.presence[k] = np.asarray(pr[k], np.float32)
        self._last_src, self._last_H = None, None       # the photo crop and homography behind the last frame
        self.bsize, self.bgrid = self.size, self.grid          # one backbone call
        if self.tiles > 1:
            self.size, self.grid = self.size * self.tiles, self.grid * self.tiles
        self.frame = c["frame"]
        self.reg = c["registration"]
        self.sc = c["scoring"]
        self.modes = list(self.sc["modes"])
        self.thr = {m: float(v) for m, v in self.sc["thresholds"].items()}
        self.edge = int(self.sc.get("edge_rings", 0))
        self.topk = int(self.sc["top_k"])
        # 0 walks the whole grid at once, which streams the bank from memory once per shift. A small block
        # keeps the bank's neighbourhood in cache instead. The best value is a property of the machine, so
        # it is measured rather than assumed, and the export writes the winner into the config.
        self.tile = int(self.sc.get("tile", 0)) if tile is None else int(tile)
        # "einsum" is the validated scorer; "gemm" computes the same maps as one matrix product per block
        # (check_gemm.py proves the two agree on this machine before the config is switched)
        self.scorer = str(scorer or self.sc.get("scorer", "einsum")).lower()
        if self.scorer not in ("einsum", "gemm"):
            sys.exit(f"scorer must be einsum or gemm, got {self.scorer!r}")
        self.gemm_tile = int(self.sc.get("gemm_tile", 8)) if gemm_tile is None else int(gemm_tile)
        # 1.0 finds the board's four corners on the full-resolution crop (validated); below 1 the colour mask runs
        # on a downscaled copy and the corners are scaled back. SIFT re-registers the frame afterwards, so only the
        # final verdicts decide whether a smaller value is acceptable.
        self.mask_scale = float(self.frame.get("mask_scale", 1.0)) if mask_scale is None else float(mask_scale)

        self.threads = int(threads)                    # 0 leaves the runtime to pick, which is not always all cores
        # backbone.kind "hailo": the patch features come from a .hef on the AI HAT+ (hailo_backbone.py,
        # WRN-50-2 layer3); otherwise from the ONNX graph on the CPU, as validated for DINOv3.
        # backbone.kind "cnn": a CNN stage graph on the CPU (wrn50_l3.onnx, effb4_s16.onnx) that takes the
        # ImageNet-normalised image and returns the RAW stage output; the host post-processing is the
        # Hailo path's own (3x3 local average + L2), so CPU and chip differ only in where the convs run.
        bb = c.get("backbone", {})
        self.backbone_kind = str(bb.get("kind", "onnx")).lower()
        self.backbone, self.vdevice = None, None
        if self.backbone_kind == "hailo":
            from hailo_backbone import HailoBackbone, shared_vdevice
            hef_path = os.path.join(export_dir, bb.get("hef") or onnx or c["onnx"])
            if not os.path.exists(hef_path):
                sys.exit(f"backbone hailo needs {hef_path}")
            self.vdevice = shared_vdevice()              # the board detector joins it below
            self.backbone = HailoBackbone(hef_path, self.vdevice)
            self.sess, self.in_name, self.in_type = None, None, None
            self.precision = "hailo"
        else:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if threads:
                opts.intra_op_num_threads = self.threads
            self.sess = ort.InferenceSession(os.path.join(export_dir, onnx or c["onnx"]), opts,
                                             providers=["CPUExecutionProvider"])
            self.in_name = self.sess.get_inputs()[0].name
            # Read the precision from the GRAPH, not from a config key: --onnx can swap an fp16 model
            # in without editing pi_config.json, and the two can never disagree.
            self.in_type = np.float16 if "float16" in self.sess.get_inputs()[0].type else np.float32
            self.precision = "fp16" if self.in_type is np.float16 else "fp32"

        self.S = np.load(os.path.join(export_dir, "support_grids.npy")).astype(np.float32)
        self.SV = np.load(os.path.join(export_dir, "support_valid.npy"))
        self.template = cv2.imread(os.path.join(export_dir, "template.png"))
        assert self.template is not None, "template.png missing"

        self.yolo, self.hailo, self.detector = None, None, "none"
        w = os.path.join(export_dir, "board_yolo.pt")
        hef = os.path.join(export_dir, "board_yolo.hef")
        asked = detector is not None          # --detector, as opposed to the config's default
        want = (detector or self.frame.get("detector", "ultralytics")).lower()
        if self.frame["mode"] == "quad_only":
            if asked:
                sys.exit(f'--detector {want} conflicts with frame.mode "quad_only" in '
                         f"{export_dir}/pi_config.json, which asks for no detector at all")
        elif want == "hailo":
            if not os.path.exists(hef):
                sys.exit(f"detector hailo needs {hef}")
            from hailo_detector import HailoBoardDetector
            # with a Hailo backbone both networks must share the scheduled VDevice
            self.hailo = HailoBoardDetector(hef, vdevice=self.vdevice)
            self.detector = "hailo"
        elif want == "ultralytics":
            if os.path.exists(w):
                from ultralytics import YOLO
                self.yolo = YOLO(w)
                self.detector = "ultralytics"
            elif asked:
                # silence here used to look like "the config turned the detector off"
                sys.exit(f"detector ultralytics needs {w}")
        elif asked:
            sys.exit(f"unknown detector {want!r}")
        if self.frame["mode"] == "box_only":
            if self.detector == "none":
                sys.exit(f'frame.mode "box_only" in {export_dir}/pi_config.json crops by the detector box '
                         f"alone, so it needs a detector: put board_yolo.pt in the export and use "
                         f"--detector ultralytics (or frame.detector)")
            if self.detector == "hailo" and self.frame.get("yolo_class"):
                sys.exit("frame.yolo_class works with the ultralytics detector only: hailo_detector.py "
                         "reads one class channel. Use --detector ultralytics")
        # set by station.py while routing; see board_box()
        self._box_in = None
        self.yolo_class = None
        if self.yolo is not None and self.frame.get("yolo_class"):
            names = {str(v): int(k) for k, v in dict(self.yolo.names).items()}
            if str(self.frame["yolo_class"]) not in names:
                sys.exit(f"frame.yolo_class {self.frame['yolo_class']!r} is not a class of board_yolo.pt "
                         f"(it has {sorted(names)})")
            self.yolo_class = names[str(self.frame["yolo_class"])]

        self.sift = cv2.SIFT_create(nfeatures=int(self.reg["sift_nfeatures"]))
        self.set_matcher(matcher or self.reg.get("matcher", "bf"))
        gray = cv2.cvtColor(self.template, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        self.tkp = np.float32([p.pt for p in kp]) if kp else np.zeros((0, 2), np.float32)
        self.tdes = des
        self.anchor_feat = self.S[0]                       # the anchor is support 0 by construction

    # ---------------------------------------------------------------- frame
    def set_matcher(self, kind):
        """'bf' = exact brute force, 'flann' = approximate KD-tree (4.4x faster on the Pi).

        FLANN finds nearly the same matches, not the same ones, so switching it changes the
        homography slightly. Re-run the held-out normals and defects after changing this.
        """
        kind = str(kind).lower()
        if kind == "flann":
            self.bf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        elif kind == "bf":
            self.bf = cv2.BFMatcher(cv2.NORM_L2)
        else:
            raise ValueError(f"matcher must be 'bf' or 'flann', got {kind!r}")
        self.matcher_kind = kind

    def _raw_box(self, bgr):
        """highest-confidence board box as (x1, y1, x2, y2), or None - whichever detector is on"""
        conf = float(self.frame["yolo_conf"])
        if self.hailo is not None:
            d = self.hailo.detect(bgr, conf=conf)
            return None if d is None else np.float32(d[:4])
        pred = self.yolo(bgr, conf=conf, verbose=False)[0]
        if not len(pred.boxes):
            return None
        confs = pred.boxes.conf.cpu().numpy()
        if getattr(self, "yolo_class", None) is not None:
            confs = np.where(pred.boxes.cls.cpu().numpy().astype(int) == self.yolo_class, confs, -1.0)
            if confs.max() < 0:
                return None                            # only the other product is on the rig
        bi = int(np.argmax(confs))
        return pred.boxes.xyxy[bi].cpu().numpy()

    def board_box(self, bgr):
        """the padded detector box, or the whole photo when there is no detector or the box is implausible

        _box_in lets a caller that has already located the board pass the box in - station.py
        does when it routes two products through one two-class YOLO, so the frame is detected
        once rather than once per export. It is None on every other path, including every
        shipped export, which then takes exactly the branch it always did.
        """
        box = getattr(self, "_box_in", None)
        if box is None:
            if self.yolo is None and self.hailo is None:
                return bgr, None
            box = self._raw_box(bgr)
        if box is None:
            return bgr, 0.0
        x1, y1, x2, y2 = box
        h, w = bgr.shape[:2]
        px, py = float(self.frame["rect_pad"]) * (x2 - x1), float(self.frame["rect_pad"]) * (y2 - y1)
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        crop = bgr[y1:y2, x1:x2]
        frac = crop.size / bgr.size if crop.size else 0.0
        # a box that covers a few percent of the photo is a component, not the board
        return (crop if frac >= float(self.frame["min_box_frac"]) else bgr), frac

    def board_mask(self, bgr):
        """filled board mask. Colour, because the mat can be brighter than the shaded half of the board."""
        f = self.frame
        h, w = bgr.shape[:2]
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        if f["mask_mode"] == "color":
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            centre = hsv[h // 3:2 * h // 3, w // 3:2 * w // 3].reshape(-1, 3)
            if f.get("auto_mask_thresh", True):
                s_lo = max(15, int(np.percentile(centre[:, 1], 20) * 0.6))
                v_lo = max(25, int(np.percentile(centre[:, 2], 20) * 0.6))
            else:
                s_lo, v_lo = int(f["min_sat"]), int(f["min_val"])
            col = centre[(centre[:, 1] >= s_lo) & (centre[:, 2] >= v_lo)]
            if len(col) < 100:
                return None
            hist = np.bincount(col[:, 0], minlength=180).astype(np.float64)
            hist = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11), "valid")
            hue = int(np.argmax(hist))
            d = np.abs(hsv[..., 0].astype(int) - hue)
            d = np.minimum(d, 180 - d)
            m = ((d <= int(f["hue_tol"])) & (hsv[..., 1] >= s_lo) & (hsv[..., 2] >= v_lo)).astype(np.uint8) * 255
        elif f["mask_mode"] == "dark":
            # a black board (ESP32 DevKit) on a light mat: it has no hue to segment on, but it is
            # the darkest large thing in the frame. Bright parts inside it (the module's metal
            # shield, silkscreen) are holes that the filled outer contour below closes again.
            g = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            g = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = max(3, int(min(h, w) * 0.03) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=2)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, ker))
        if n <= 1:
            return None
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        near = cv2.dilate((lab == big).astype(np.uint8) * 255,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1)))
        cnts, _ = cv2.findContours(cv2.bitwise_and(m, near), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        solid = np.zeros_like(m)
        cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
        return solid

    def board_quad(self, bgr):
        m = self.board_mask(bgr)
        if m is None:
            return None
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 0.3 * bgr.shape[0] * bgr.shape[1]:
            return None
        pts = np.float32(cv2.boxPoints(cv2.minAreaRect(cv2.convexHull(c)))).reshape(4, 2)
        s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
        quad = np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])
        inset = float(self.frame.get("board_inset", 0.0))
        if inset:
            ctr = quad.mean(0)
            quad = (ctr + (quad - ctr) * (1.0 - inset)).astype(np.float32)
        return quad

    def canonical(self, bgr):
        """the upright board-only frame the references were built in"""
        crop, frac = self.board_box(bgr)
        if self.frame["mode"] == "box_only":
            # found = the detector gave an accepted box; board_box() returns the whole photo otherwise
            found = bool(frac) and frac >= float(self.frame["min_box_frac"])
            self._last_src = crop
            return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA), frac, found
        if 0 < self.mask_scale < 1:
            small = cv2.resize(crop, (max(1, int(crop.shape[1] * self.mask_scale)),
                                      max(1, int(crop.shape[0] * self.mask_scale))), interpolation=cv2.INTER_AREA)
            quad = self.board_quad(small)
            if quad is not None:
                quad = (quad / np.float32(self.mask_scale)).astype(np.float32)
        else:
            quad = self.board_quad(crop)
        if quad is None:
            self._last_src = crop
            return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA), frac, False
        tl, tr, br, bl = quad
        nw = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        nh = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        dst = np.float32([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]])
        native = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(quad, dst), (nw, nh),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self._last_src = native
        return cv2.resize(native, (self.size, self.size), interpolation=cv2.INTER_AREA), frac, True

    # ---------------------------------------------------------------- registration
    def plausible(self, H):
        r = self.reg
        H = H / H[2, 2]
        A = H[:2, :2]
        det = float(np.linalg.det(A))
        if det <= 0:
            return "reflection"
        s = np.linalg.svd(A, compute_uv=False)
        if s[1] < 1e-6 or s[0] / s[1] > float(r["max_aniso"]):
            return "anisotropic"
        lo, hi = r["scale_range"]
        if not (lo <= np.sqrt(det) <= hi):
            return "scale"
        if (abs(H[2, 0]) + abs(H[2, 1])) * self.size > float(r["max_persp"]):
            return "perspective"
        return "ok"

    def register(self, frame_bgr):
        """-> (warped BGR, patch-valid [G, G], stats, reason). reason != 'ok' means invalid measurement."""
        r = self.reg
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), None)
        st = {"kp": len(kp) if kp else 0}
        if des is None or self.tdes is None or len(kp) < int(r["min_good"]):
            return None, None, st, "few_keypoints"
        good = [m[0] for m in self.bf.knnMatch(des, self.tdes, k=2)
                if len(m) == 2 and m[0].distance < float(r["sift_ratio"]) * m[1].distance]
        st["good"] = len(good)
        if len(good) < int(r["min_good"]):
            return None, None, st, "few_matches"
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = self.tkp[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        # ransac_px was tuned on the image_size frame; a tiled frame is T times larger.
        # Fixed seed: RANSAC draws random samples, and on 2026-11-28 two runs of the same photo differed by
        # 2-18 inliers, enough to flip boards sitting within 0.05 of a threshold. Same photo, same verdict.
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, float(r["ransac_px"]) * self.tiles)
        if H is None or mask is None:
            return None, None, st, "ransac_failed"
        inl = mask.ravel().astype(bool)
        st["inliers"] = int(inl.sum())
        if st["inliers"] < int(r["min_inliers"]):
            return None, None, st, "few_inliers"
        why = self.plausible(H)
        if why != "ok":
            return None, None, st, why
        proj = cv2.perspectiveTransform(src[inl], H).reshape(-1, 2)
        st["resid_patches"] = float(np.median(np.linalg.norm(proj - dst[inl].reshape(-1, 2), axis=1))) / self.patch
        warped = cv2.warpPerspective(frame_bgr, H, (self.size, self.size), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)
        v = cv2.warpPerspective(np.ones((self.size, self.size), np.uint8), H, (self.size, self.size),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        pv = v.reshape(self.grid, self.patch, self.grid, self.patch).all(axis=(1, 3))
        self._last_H = H
        return warped, pv, st, "ok"

    def presence_warp(self, size=None):
        """the last registered frame again, at the presence stage's near-native size, from the photo crop

        Same homography as the backbone frame, rescaled: H_P = K H K^-1 with K = P / frame size, so the
        two stages look at exactly the same alignment and the sensor's own detail is kept.
        """
        P = int(size or self.presence["size"])
        k = P / float(self.size)
        K = np.diag([k, k, 1.0])
        Hp = K @ self._last_H @ np.linalg.inv(K)
        src = cv2.resize(self._last_src, (P, P), interpolation=cv2.INTER_AREA)
        return cv2.warpPerspective(src, Hp, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def presence_check(self):
        """-> (score = worst distance / threshold, worst component index, indices over the threshold,
        every component's distance / threshold)"""
        p = self.presence
        g = cv2.cvtColor(self.presence_warp(), cv2.COLOR_BGR2GRAY)
        d = presence_distance(presence_features(g, p["rois"], p), p["lo"], p["hi"], p["span"])
        T = max(float(p["threshold"]), 1e-9)
        return float(d.max()) / T, int(d.argmax()), [int(i) for i in np.where(d > T)[0]], d / T

    def heat_map(self, d, thr, pratio=None):
        """one map for display and defect location, in threshold units (> 1 = over): the patch distance map
        / its threshold, and when the presence stage ran, every component outline's cells raised to at least
        that component's distance / threshold. The verdict does not use it (it is already 'either stage > 1')."""
        h = np.asarray(d, np.float32) / max(float(thr), 1e-9)
        if pratio is None or not self.presence:
            return h
        G = h.shape[0]
        k = G / float(self.presence["size"])
        ys, xs = np.mgrid[0:G, 0:G].astype(np.float32) + 0.5
        for (x, y, w, hh), r in zip(self.presence["rois"], pratio):
            # a hot spot like the patch map's own: peak = the component's ratio at its centre, fading over
            # about the component's size (at least 1.5 patches), so it reads as a blob and not a hard box
            cx, cy = (x + w / 2) * k, (y + hh / 2) * k
            sx, sy = max(1.5, 0.6 * w * k), max(1.5, 0.6 * hh * k)
            bump = np.float32(r) * np.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))
            np.fmax(h, bump, out=h)
        return h

    # ---------------------------------------------------------------- features and score
    def features(self, warped_bgr):
        if self.tiles == 1:
            return self._features_one(warped_bgr)
        b, T = self.bsize, self.tiles
        rows = [np.concatenate([self._features_one(np.ascontiguousarray(warped_bgr[i * b:(i + 1) * b, j * b:(j + 1) * b]))
                                for j in range(T)], axis=1) for i in range(T)]
        return np.concatenate(rows, axis=0)

    def _features_one(self, warped_bgr):
        """[bgrid, bgrid, D] for one image_size x image_size input"""
        if self.backbone is not None:                  # the AI HAT+: [G, G, 1024], already L2-normalised
            return self.backbone(warped_bgr)
        rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.backbone_kind == "cnn":
            from hailo_backbone import host_features_hwc
            rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
            raw = self.sess.run(None, {self.in_name: rgb.transpose(2, 0, 1)[None].astype(self.in_type)})[0][0]
            return host_features_hwc(raw.transpose(1, 2, 0))          # [C, G, G] -> [G, G, C]
        x = rgb.transpose(2, 0, 1)[None].astype(self.in_type)
        f = self.sess.run(None, {self.in_name: x})[0]
        return f.reshape(self.bgrid, self.bgrid, -1).astype(np.float32)

    def textured(self, f, pv):
        """the GLOBAL counterpart of confirm(): is there anything on this frame worth comparing?

        confirm() asks whether the frame beats its own shifted copy against the anchor, which only
        means anything once the frame has been aligned onto the anchor. A global export has not
        aligned it, so that test would fail on every board and report INVALID. What still holds
        without alignment is the first half of confirm(): a patch is informative when it does not
        match its own neighbour sh cells away. The same self_sim_max decides it and the same
        minimum of 20 patches applies, so this adds no constant of its own - a blank, blurred or
        empty frame still comes back INVALID, it is only the alignment claim that is dropped.
        """
        r = self.reg
        G = self.grid
        sh = max(1, int(round(float(r["contrast_shift_frac"]) * G)))
        worst = np.full((G, G), -2.0, np.float32)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not (dx or dy):
                    continue
                y0, y1 = max(0, -dy * sh), min(G, G - dy * sh)
                x0, x1 = max(0, -dx * sh), min(G, G - dx * sh)
                if y1 <= y0 or x1 <= x0:
                    continue
                t = (f[y0:y1, x0:x1] * f[y0 + dy * sh:y1 + dy * sh, x0 + dx * sh:x1 + dx * sh]).sum(-1)
                worst[y0:y1, x0:x1] = np.maximum(worst[y0:y1, x0:x1], t)
        distinct = (worst < float(r["self_sim_max"])) & pv
        n = int(distinct.sum())
        return n / max(int(pv.sum()), 1), n >= 20

    def confirm(self, f, pv):
        """the registered image must beat the same mapping shifted, otherwise the alignment is not trusted"""
        r = self.reg
        G = self.grid
        sh = max(1, int(round(float(r["contrast_shift_frac"]) * G)))
        worst = np.full((G, G), -2.0, np.float32)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not (dx or dy):
                    continue
                y0, y1 = max(0, -dy * sh), min(G, G - dy * sh)
                x0, x1 = max(0, -dx * sh), min(G, G - dx * sh)
                if y1 <= y0 or x1 <= x0:
                    continue
                s = (f[y0:y1, x0:x1] * f[y0 + dy * sh:y1 + dy * sh, x0 + dx * sh:x1 + dx * sh]).sum(-1)
                worst[y0:y1, x0:x1] = np.maximum(worst[y0:y1, x0:x1], s)
        distinct = (worst < float(r["self_sim_max"])) & pv

        def corr(dy, dx):
            ys, xs = np.mgrid[0:G, 0:G]
            yy, xx = ys + dy, xs + dx
            ok = distinct & (yy >= 0) & (yy < G) & (xx >= 0) & (xx < G)
            if ok.sum() < 20:
                return np.nan
            a = f[ys[ok], xs[ok]]
            b = self.anchor_feat[np.clip(yy[ok], 0, G - 1), np.clip(xx[ok], 0, G - 1)]
            return float(np.median((a * b).sum(-1)))

        c0 = corr(0, 0)
        cs = [c for c in (corr(dy * sh, dx * sh) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
              if np.isfinite(c)]
        contrast = (c0 - max(cs)) if (cs and np.isfinite(c0)) else np.nan
        return contrast, bool(np.isfinite(contrast) and contrast >= float(r["min_contrast"]))

    def _best_maps(self, f, radii):
        # getattr: a Model built with __new__ (the notebooks' parity check) has no scorer set and gets einsum
        radii = sorted(set(radii))
        wide = [R for R in radii if R >= self.grid - 1]
        narrow = [R for R in radii if R < self.grid - 1]
        out = {}
        if wide:
            out.update(self._best_map_global(f, wide))
        if narrow:
            out.update(self._best_maps_gemm(f, narrow) if getattr(self, "scorer", "einsum") == "gemm"
                       else self._best_maps_einsum(f, narrow))
        return out

    def _best_map_global(self, f, radii):
        """R >= grid-1 is GLOBAL matching: every query patch against every valid reference patch.

        The window code can express it - a radius that wide reaches the whole grid - but it would do so as
        (2G-1)^2 = 9025 shifted passes over the bank, and the gemm path's gather array alone would be 83 MB
        at G=48. One flat product is the same answer (checked against the windowed path, max|diff| 1.8e-07)
        for 1/9025 of the memory traffic. Invalid reference patches are dropped rather than scored as -2,
        which is what the windowed path's max over references does once any reference is valid there.
        """
        D = self.S.shape[-1]
        keep = self.SV.reshape(-1)
        Sb = np.ascontiguousarray(self.S.reshape(-1, D)[keep])
        if not len(Sb):
            g = np.full((self.grid, self.grid), -2.0, np.float32)
        else:
            g = (f.reshape(-1, D) @ Sb.T).max(1).reshape(self.grid, self.grid).astype(np.float32)
        return {R: g.copy() for R in radii}

    def _best_maps_gemm(self, f, radii):
        """the same maps as _best_maps_einsum, computed as one matrix product per block of the query grid

        The einsum version makes 49 shifted element-wise products, which on the Pi is limited by memory traffic.
        Here each block of T x T query patches is multiplied once against every reference patch in its
        neighbourhood (T + 2R) x (T + 2R), a dense product that BLAS runs from cache on all cores. That does about
        (T + 2R)^2 / (2R + 1)^2 times more multiplications, then each query keeps only the shifts inside its own
        window. Positions outside the grid read -2, exactly as the einsum version skips them, so the maps agree
        to float rounding.
        """
        G = self.grid
        radii = sorted(set(radii))
        Rmax = radii[-1]
        T = self.gemm_tile if 0 < self.gemm_tile < G else G
        k, D = self.S.shape[0], self.S.shape[-1]
        best = {R: np.full((G, G), -2.0, np.float32) for R in radii}
        offs = np.arange(-Rmax, Rmax + 1)
        dy, dx = (a.ravel() for a in np.meshgrid(offs, offs, indexing="ij"))
        ring = np.maximum(np.abs(dy), np.abs(dx))          # the smallest window that contains each shift
        sel = {R: ring <= R for R in radii}
        for i0 in range(0, G, T):
            i1 = min(i0 + T, G)
            for j0 in range(0, G, T):
                j1 = min(j0 + T, G)
                a0, a1 = max(0, i0 - Rmax), min(G, i1 + Rmax)
                b0, b1 = max(0, j0 - Rmax), min(G, j1 + Rmax)
                h, w, H, W = i1 - i0, j1 - j0, a1 - a0, b1 - b0
                Q = np.ascontiguousarray(f[i0:i1, j0:j1]).reshape(h * w, D)
                Sb = np.ascontiguousarray(self.S[:, a0:a1, b0:b1]).reshape(k * H * W, D)
                sim = (Q @ Sb.T).reshape(h * w, k, H * W)
                sim = np.where(self.SV[:, a0:a1, b0:b1].reshape(1, k, H * W), sim, -2.0).max(1)
                sim = np.pad(sim.reshape(h * w, H, W), ((0, 0), (Rmax, Rmax), (Rmax, Rmax)), constant_values=-2.0)
                # query (y, x) sits at (y - a0 + Rmax, x - b0 + Rmax) of the padded neighbourhood
                ry = np.repeat(np.arange(i0, i1) - a0 + Rmax, w)[:, None] + dy[None, :]
                rx = np.tile(np.arange(j0, j1) - b0 + Rmax, h)[:, None] + dx[None, :]
                win = sim[np.arange(h * w)[:, None], ry, rx]                # [h*w, (2Rmax+1)^2]
                for R in radii:
                    best[R][i0:i1, j0:j1] = win[:, sel[R]].max(1).reshape(h, w)
        return best

    def _best_maps_einsum(self, f, radii):
        """the best cosine to a reference patch within +-R of the same location, for every R at once

        One pass over the largest window is enough because a smaller window is a subset of a larger one, and
        the overlap is taken as a view of the reference bank rather than as a padded copy of it. The padded
        copy is what made this stage cost seconds on the device, it moved 63 MB per shift for 1.2 GMAC of work.

        Without tiling the whole bank is streamed from memory once per shift, forty nine times, which on a Pi
        is about 2.4 GB/s of traffic for 1.2 GMAC of arithmetic. Tiling walks the query grid in blocks and
        gathers each block's neighbourhood of the bank once, so the shifts read it out of cache instead. The
        arithmetic and the result are unchanged, only the order of the memory accesses differs.
        """
        G = self.grid
        radii = sorted(set(radii))
        best = {R: np.full((G, G), -2.0, np.float32) for R in radii}
        Rmax = radii[-1]
        T = self.tile if 0 < self.tile < G else G           # one tile means no tiling
        for i0 in range(0, G, T):
            i1 = min(i0 + T, G)
            for j0 in range(0, G, T):
                j1 = min(j0 + T, G)
                a0, a1 = max(0, i0 - Rmax), min(G, i1 + Rmax)
                b0, b1 = max(0, j0 - Rmax), min(G, j1 + Rmax)
                Sb = np.ascontiguousarray(self.S[:, a0:a1, b0:b1])      # the one gather this block pays for
                Vb = np.ascontiguousarray(self.SV[:, a0:a1, b0:b1])
                Q = np.ascontiguousarray(f[i0:i1, j0:j1])
                for dy in range(-Rmax, Rmax + 1):
                    for dx in range(-Rmax, Rmax + 1):
                        # a query patch at y is compared with the reference patch at y + dy, where that exists
                        y0, y1 = max(i0, -dy), min(i1, G - dy)
                        x0, x1 = max(j0, -dx), min(j1, G - dx)
                        if y0 >= y1 or x0 >= x1:
                            continue
                        qs = Q[y0 - i0:y1 - i0, x0 - j0:x1 - j0]
                        sy, sx = slice(y0 + dy - a0, y1 + dy - a0), slice(x0 + dx - b0, x1 + dx - b0)
                        sim = np.einsum("hwd,khwd->khw", qs, Sb[:, sy, sx], optimize=True)
                        sim = np.where(Vb[:, sy, sx], sim, -2.0).max(0)
                        r = max(abs(dy), abs(dx))         # the smallest window that contains this shift
                        for R in radii:
                            if R >= r:
                                np.maximum(best[R][y0:y1, x0:x1], sim, out=best[R][y0:y1, x0:x1])
        return best

    def _reduce(self, best, pv):
        """the patch distance map and its top-K mean, edges and unmapped patches excluded"""
        d = np.where(best > -1.5, 1.0 - best, np.nan)
        d = np.where(pv, d, np.nan)
        if self.edge:
            e = self.edge
            d[:e] = np.nan; d[-e:] = np.nan; d[:, :e] = np.nan; d[:, -e:] = np.nan
        if self.smooth > 0:
            d = smooth_map(d, self.smooth)
        v = d[np.isfinite(d)]
        if v.size == 0:
            return np.nan, d
        k = min(self.topk, v.size)
        return float(np.sort(v)[-k:].mean()), d

    def window_scores(self, f, pv):
        """{mode: (raw score, distance map)} for every enabled mode, computed in one pass"""
        # int(m[1]) read ONE character, so "R47" silently meant radius 4 and no mode wider
        # than R9 could be expressed. R0..R9 are bit-identical under m[1:] (checked), and a
        # radius of grid-1 is exactly global matching - every position compared.
        best = self._best_maps(f, [mode_radius(m) for m in self.modes])
        return {m: self._reduce(best[mode_radius(m)], pv) for m in self.modes}

    def window_score(self, f, pv, R):
        """1 - best cosine to a reference patch within +-R of the same location, then the top-K mean"""
        return self._reduce(self._best_maps(f, [R])[R], pv)

    # ---------------------------------------------------------------- one board
    def inspect(self, path):
        t = {}
        t0 = time.perf_counter()
        bgr = cv2.imread(str(path))
        if bgr is None:
            return {"file": os.path.basename(str(path)), "verdict": "ERROR", "reason": "unreadable"}
        t["read"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        frame, box_frac, corners = self.canonical(bgr)
        t["frame"] = (time.perf_counter() - t0) * 1000
        if self.frame["mode"] == "box_only" and not corners:
            out = {"file": os.path.basename(str(path)), "box_frac": None if box_frac is None else round(box_frac, 3),
                   "corners_found": False, "verdict": "INVALID", "reason": "no_board_box",
                   "action": "re-capture this board"}
            t["total"] = sum(t.values())
            out["ms"] = {k: round(v, 1) for k, v in t.items()}
            return out

        t0 = time.perf_counter()
        if self.reg.get("required", True):
            warped, pv, st, why = self.register(frame)
        else:
            # A GLOBAL export compares every patch against every reference patch, so aligning the
            # frame buys nothing - and REQUIRING alignment would throw away exactly the boards that
            # export exists to handle. Default True, so every shipped export keeps the SIFT gate.
            warped, pv, st, why = frame, np.ones((self.grid, self.grid), bool), {"register": "skipped"}, "ok"
        t["register"] = (time.perf_counter() - t0) * 1000
        out = {"file": os.path.basename(str(path)), "box_frac": None if box_frac is None else round(box_frac, 3),
               "corners_found": corners, **{k: v for k, v in st.items()}}
        if why != "ok":
            out.update({"verdict": "INVALID", "reason": why, "action": "re-capture this board"})
            t["total"] = sum(t.values())
            out["ms"] = {k: round(v, 1) for k, v in t.items()}
            return out

        t0 = time.perf_counter()
        f = self.features(warped)
        t["backbone"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        contrast, ok = (self.confirm(f, pv) if self.reg.get("required", True)
                        else self.textured(f, pv))
        out["contrast"] = None if not np.isfinite(contrast) else round(contrast, 4)
        if not ok:
            t["score"] = (time.perf_counter() - t0) * 1000
            out.update({"verdict": "INVALID", "reason": "low_contrast", "action": "re-capture this board"})
            t["total"] = sum(t.values())
            out["ms"] = {k: round(v, 1) for k, v in t.items()}
            return out

        scores, maps = {}, {}
        for m, (raw, d) in self.window_scores(f, pv).items():
            scores[m] = raw / max(self.thr[m], 1e-9)
            maps[m] = d
        t["score"] = (time.perf_counter() - t0) * 1000

        s = float(np.nanmax(list(scores.values())))
        out.update({"verdict": "NG" if s > 1.0 else "OK", "score": round(s, 4),
                    "per_mode": {m: round(float(v), 4) for m, v in scores.items()},
                    "worst_mode": max(scores, key=lambda m: scores[m])})
        if self.presence:
            t0 = time.perf_counter()
            ps, wi, bad, pratio = self.presence_check()
            t["presence"] = (time.perf_counter() - t0) * 1000
            out.update({"board_score": round(s, 4), "presence_score": round(ps, 4), "presence_worst": wi,
                        "presence_over": bad})
            ng_board, ng_part = s > 1.0, ps > 1.0
            out["verdict"] = "NG" if (ng_board or ng_part) else "OK"
            out["ng_by"] = ("both" if ng_board and ng_part else "board" if ng_board
                            else "component" if ng_part else "")
            out["_presence_bad"] = bad
        wm = out["worst_mode"]
        out["_heat"] = self.heat_map(maps[wm], self.thr[wm], pratio if self.presence else None)
        t["total"] = sum(t.values())
        out["ms"] = {k: round(v, 1) for k, v in t.items()}
        out["_maps"] = maps
        return out


# ---------------------------------------------------------------- entry points
def list_images(d):
    ext = (".jpg", ".jpeg", ".png", ".bmp")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(ext))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="pi_export", help="the folder exported from the notebook")
    ap.add_argument("--image", help="inspect one photo")
    ap.add_argument("--dir", help="inspect every photo in a folder")
    ap.add_argument("--calibrate", action="store_true",
                    help="with --dir of NORMAL boards, set the threshold from them and write it into the config")
    ap.add_argument("--cal-margin", type=float, default=0.10, help="safety margin above the calibration boards")
    ap.add_argument("--cal-stat", choices=["max", "drop1", "p90"], default="drop1",
                    help="how the calibration boards become one number, drop1 ignores the single worst board")
    ap.add_argument("--csv", help="write the per-board results here")
    ap.add_argument("--bench", action="store_true",
                    help="print per-stage milliseconds for every board, the medians print either way")
    ap.add_argument("--heatmap-dir", help="save an overlay per NG board")
    ap.add_argument("--maps-out", help="also save every photo's raw distance map (worst mode) and the "
                                       "over-threshold components into this .npz, for location checks")
    ap.add_argument("--heatmap-all", action="store_true",
                    help="with --heatmap-dir: also save OK boards, to see where a high-scoring normal lights up")
    ap.add_argument("--router", help="router.json: take the board box from the two-class "
                                     "board2_yolo instead of this export's own detector. Use it "
                                     "for an export BUILT with rebuild_bank.py --router")
    ap.add_argument("--threads", type=int, default=0,
                    help="ONNX Runtime intra-op threads, 0 lets the runtime decide, 4 uses every Pi 5 core")
    ap.add_argument("--onnx", help="use this graph instead of the one named in pi_config.json")
    ap.add_argument("--tile", type=int,
                    help="score in blocks of this many patches, 0 disables it, omit to take the config's value")
    ap.add_argument("--scorer", choices=["einsum", "gemm"],
                    help="window scoring: einsum (validated) or gemm (same maps, one matrix product per block); "
                         "omit to take the config's value")
    ap.add_argument("--gemm-tile", type=int, help="block size for --scorer gemm, omit to take the config's value")
    ap.add_argument("--mask-scale", type=float,
                    help="find the board corners on a photo scaled by this factor (1 = full size, validated); "
                         "omit to take the config's value")
    ap.add_argument("--detector", choices=["ultralytics", "hailo"],
                    help="board detector: ultralytics on the CPU (~320 ms) or the compiled .hef "
                         "on the AI HAT+ (~11 ms); omit to take the config's value")
    ap.add_argument("--matcher", choices=["bf", "flann"],
                    help="descriptor matcher: bf is exact, flann is approximate and ~4x faster "
                         "on the Pi; omit to take the config's value")
    args = ap.parse_args()

    model = Model(args.export, threads=args.threads, onnx=args.onnx, tile=args.tile,
                  matcher=args.matcher, detector=args.detector, scorer=args.scorer, gemm_tile=args.gemm_tile,
                  mask_scale=args.mask_scale)
    if args.router:
        # The bank was built from board2_yolo's box, so it has to be scored from that box too.
        import router as _r
        _rt = _r.attach(model, _r.load_config(args.router), threads=args.threads)
        print(f"router {os.path.basename(_rt.weights)} ({_rt.kind}) | box from the two-class model")
    print(f"export {args.export} | {model.size}px grid {model.grid} | "
          f"threads {model.threads or 'auto'} | tile {model.tile or 'off'} | "
          f"scorer {model.scorer}{' tile ' + str(model.gemm_tile) if model.scorer == 'gemm' else ''} | "
          f"mask scale {model.mask_scale:g} | "
          f"matcher {model.matcher_kind} | {model.precision} | detector {model.detector} | "
          f"modes {model.modes} | "
          f"thresholds {[round(model.thr[m], 4) for m in model.modes]} | "
          f"references {len(model.S)}")

    paths = [args.image] if args.image else (list_images(args.dir) if args.dir else [])
    if not paths:
        ap.error("give --image or --dir")

    rows = []
    saved = {}
    for p in paths:
        r = model.inspect(p)
        maps = r.pop("_maps", None)
        pbad = r.pop("_presence_bad", [])
        heat = r.pop("_heat", None)
        rows.append(r)
        if args.maps_out and maps:
            k = os.path.basename(p)
            saved[f"map|{k}"] = np.asarray(maps[r["worst_mode"]], np.float32) / max(model.thr[r["worst_mode"]], 1e-9)
            saved[f"over|{k}"] = np.asarray(pbad, np.int32)
        line = f"{r['file'][:34]:36s} {r['verdict']:8s}"
        if "score" in r:
            line += f" score {r['score']:.3f}  " + " ".join(f"{m} {v:.3f}" for m, v in r["per_mode"].items())
        if "presence_score" in r:
            line += f"  | parts {r['presence_score']:.3f} (worst #{r['presence_worst']})" + \
                    (f" NG by {r['ng_by']}" if r["ng_by"] else "")
        if r["verdict"] == "INVALID":
            line += f"  {r['reason']}, {r['action']}"
        if args.bench and "ms" in r:
            line += "  | " + " ".join(f"{k} {v:.0f}ms" for k, v in r["ms"].items())
        print(line)

        if args.heatmap_dir and maps and (r["verdict"] == "NG" or args.heatmap_all):
            os.makedirs(args.heatmap_dir, exist_ok=True)
            d = heat                              # both stages in one map, threshold units
            hm = heat_colour(d)
            hm = cv2.resize(hm, (model.size, model.size), interpolation=cv2.INTER_NEAREST)
            frame, _, _ = model.canonical(cv2.imread(p))
            # a global export is scored on the frame itself; registering here would lay the map
            # over an image the detector never saw, and a failed registration returns None
            warped = (model.register(frame)[0] if model.reg.get("required", True) else frame)
            if warped is None:
                print("  (no heatmap: the frame could not be registered a second time)")
                continue
            ov = cv2.addWeighted(warped, 0.6, hm, 0.4, 0)
            cv2.imwrite(os.path.join(args.heatmap_dir, r["verdict"].lower() + "_" + os.path.basename(p)), ov)

    if args.maps_out:
        if model.presence:
            saved["presence_rois"] = np.asarray(model.presence["rois"], np.int32)
            saved["presence_size"] = np.int32(model.presence["size"])
        saved["frame_size"] = np.int32(model.size)
        np.savez_compressed(args.maps_out, **saved)
        print(f"written {args.maps_out} (maps are distance / threshold, >1 = over)")

    valid = [r for r in rows if "score" in r]
    inv = [r for r in rows if r["verdict"] == "INVALID"]
    print(f"\n{len(rows)} boards | OK {sum(1 for r in valid if r['verdict'] == 'OK')} | "
          f"NG {sum(1 for r in valid if r['verdict'] == 'NG')} | invalid {len(inv)}")
    timed = [r for r in rows if r.get("ms")]
    if timed:
        stages = [k for k in ("read", "frame", "register", "backbone", "score", "presence", "total")
                  if any(k in r["ms"] for r in timed)]
        med = {k: float(np.median([r["ms"][k] for r in timed if k in r["ms"]])) for k in stages}
        print("median ms  " + "  ".join(f"{k} {med[k]:.0f}" for k in stages))
        tot = [r["ms"]["total"] for r in valid if "total" in r.get("ms", {})]
        if len(tot) > 1:                       # an invalid board exits early, so it is not comparable here
            print(f"total ms   min {min(tot):.0f}  median {np.median(tot):.0f}  max {max(tot):.0f}  "
                  f"over {len(tot)} fully scored boards")

    if args.calibrate:
        if not valid:
            ap.error("no valid board to calibrate on")
        s = np.sort([r["score"] for r in valid])
        base = s[-1] if (args.cal_stat == "max" or len(s) < 3) else (s[-2] if args.cal_stat == "drop1"
                                                                    else float(np.percentile(s, 90)))
        factor = base * (1 + args.cal_margin)
        model.cfg["scoring"]["threshold_scale_device"] = float(factor)
        model.cfg["scoring"]["calibration"] = {"boards": len(s), "stat": args.cal_stat,
                                               "margin": args.cal_margin, "highest_normal": float(s[-1]),
                                               "when": time.strftime("%Y-%m-%d %H:%M")}
        for m in model.modes:
            model.cfg["scoring"]["thresholds"][m] = float(model.thr[m] * factor)
        with open(os.path.join(args.export, "pi_config.json"), "w") as f:
            json.dump(model.cfg, f, indent=2)
        print(f"\ncalibrated on {len(s)} normal boards, {args.cal_stat} {base:.3f} plus {args.cal_margin:.0%} "
              f"-> thresholds multiplied by {factor:.3f} and written into pi_config.json")
        print("the five-shot claim covers detection; a calibrated threshold uses these extra normal boards "
              "and must be reported as such")

    if args.csv:
        import csv
        flat = []
        for r in rows:
            d = {k: v for k, v in r.items() if not k.startswith("_") and k != "ms"}
            d.update({f"ms_{k}": round(v) for k, v in r.get("ms", {}).items()})
            flat.append(d)
        keys = sorted({k for d in flat for k in d})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(flat)
        print(f"written {args.csv}")


if __name__ == "__main__":
    main()
