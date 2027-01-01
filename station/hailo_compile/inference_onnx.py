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

A frame that cannot be registered is an INVALID measurement, not a defect. The line asks for another photo.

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


# ---------------------------------------------------------------- artefacts
class Model:
    def __init__(self, export_dir, threads=0, onnx=None, tile=None, matcher=None,
                 detector=None):
        self.dir = export_dir
        with open(os.path.join(export_dir, "pi_config.json")) as f:
            self.cfg = json.load(f)
        c = self.cfg
        self.size = int(c["image_size"])
        self.grid = int(c["grid"])
        self.patch = int(c["patch_size"])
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

        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.threads = int(threads)                    # 0 leaves the runtime to pick, which is not always all cores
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
            self.hailo = HailoBoardDetector(hef)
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
        bi = int(np.argmax(pred.boxes.conf.cpu().numpy()))
        return pred.boxes.xyxy[bi].cpu().numpy()

    def board_box(self, bgr):
        """the padded detector box, or the whole photo when there is no detector or the box is implausible"""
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
        quad = self.board_quad(crop)
        if quad is None:
            return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA), frac, False
        tl, tr, br, bl = quad
        nw = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        nh = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        dst = np.float32([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]])
        native = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(quad, dst), (nw, nh),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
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
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, float(r["ransac_px"]))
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
        return warped, pv, st, "ok"

    # ---------------------------------------------------------------- features and score
    def features(self, warped_bgr):
        rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = rgb.transpose(2, 0, 1)[None].astype(self.in_type)
        f = self.sess.run(None, {self.in_name: x})[0]
        return f.reshape(self.grid, self.grid, -1).astype(np.float32)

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
        v = d[np.isfinite(d)]
        if v.size == 0:
            return np.nan, d
        k = min(self.topk, v.size)
        return float(np.sort(v)[-k:].mean()), d

    def window_scores(self, f, pv):
        """{mode: (raw score, distance map)} for every enabled mode, computed in one pass"""
        best = self._best_maps(f, [int(m[1]) for m in self.modes])
        return {m: self._reduce(best[int(m[1])], pv) for m in self.modes}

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

        t0 = time.perf_counter()
        warped, pv, st, why = self.register(frame)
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
        contrast, ok = self.confirm(f, pv)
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
    ap.add_argument("--threads", type=int, default=0,
                    help="ONNX Runtime intra-op threads, 0 lets the runtime decide, 4 uses every Pi 5 core")
    ap.add_argument("--onnx", help="use this graph instead of the one named in pi_config.json")
    ap.add_argument("--tile", type=int,
                    help="score in blocks of this many patches, 0 disables it, omit to take the config's value")
    ap.add_argument("--detector", choices=["ultralytics", "hailo"],
                    help="board detector: ultralytics on the CPU (~320 ms) or the compiled .hef "
                         "on the AI HAT+ (~11 ms); omit to take the config's value")
    ap.add_argument("--matcher", choices=["bf", "flann"],
                    help="descriptor matcher: bf is exact, flann is approximate and ~4x faster "
                         "on the Pi; omit to take the config's value")
    args = ap.parse_args()

    model = Model(args.export, threads=args.threads, onnx=args.onnx, tile=args.tile,
                  matcher=args.matcher, detector=args.detector)
    print(f"export {args.export} | {model.size}px grid {model.grid} | "
          f"threads {model.threads or 'auto'} | tile {model.tile or 'off'} | "
          f"matcher {model.matcher_kind} | {model.precision} | detector {model.detector} | "
          f"modes {model.modes} | "
          f"thresholds {[round(model.thr[m], 4) for m in model.modes]} | "
          f"references {len(model.S)}")

    paths = [args.image] if args.image else (list_images(args.dir) if args.dir else [])
    if not paths:
        ap.error("give --image or --dir")

    rows = []
    for p in paths:
        r = model.inspect(p)
        maps = r.pop("_maps", None)
        rows.append(r)
        line = f"{r['file'][:34]:36s} {r['verdict']:8s}"
        if "score" in r:
            line += f" score {r['score']:.3f}  " + " ".join(f"{m} {v:.3f}" for m, v in r["per_mode"].items())
        if r["verdict"] == "INVALID":
            line += f"  {r['reason']}, {r['action']}"
        if args.bench and "ms" in r:
            line += "  | " + " ".join(f"{k} {v:.0f}ms" for k, v in r["ms"].items())
        print(line)

        if args.heatmap_dir and maps and r["verdict"] == "NG":
            os.makedirs(args.heatmap_dir, exist_ok=True)
            d = maps[r["worst_mode"]]
            hm = cv2.applyColorMap(np.uint8(255 * np.nan_to_num(d) / max(np.nanmax(d), 1e-6)), cv2.COLORMAP_JET)
            hm = cv2.resize(hm, (model.size, model.size), interpolation=cv2.INTER_NEAREST)
            frame, _, _ = model.canonical(cv2.imread(p))
            warped, _, _, _ = model.register(frame)
            cv2.imwrite(os.path.join(args.heatmap_dir, "ng_" + os.path.basename(p)),
                        cv2.addWeighted(warped, 0.6, hm, 0.4, 0))

    valid = [r for r in rows if "score" in r]
    inv = [r for r in rows if r["verdict"] == "INVALID"]
    print(f"\n{len(rows)} boards | OK {sum(1 for r in valid if r['verdict'] == 'OK')} | "
          f"NG {sum(1 for r in valid if r['verdict'] == 'NG')} | invalid {len(inv)}")
    timed = [r for r in rows if r.get("ms")]
    if timed:
        stages = [k for k in ("read", "frame", "register", "backbone", "score", "total")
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
