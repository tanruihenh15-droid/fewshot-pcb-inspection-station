#!/usr/bin/env python3
"""Sub-step timing for the CPU stages, plus A/B of two candidate speed-ups.

    python3 Raspi/profile_cpu.py --export pi_export_v3 --dir dataset/pipeline_test/eval_normal -n 6

`inspect` already reports frame / register / backbone / score. This splits those into the
individual OpenCV calls, using the Model's OWN sift, matcher and template, so what is measured
is the deployed path and not a re-implementation of it.

The two A/B tests answer the questions that would otherwise be guesses:
  matcher  FLANN against the current brute force - time AND inliers, because a matcher that is
           faster but loses inliers is not a speed-up, it is a recall cut (a lesson from cutting
           sift_nfeatures without first measuring the inlier headroom).
  mask     board_mask on a downscaled photo - time AND how far the four corners move, because
           the device score already shifts when a corner lands one pixel off.
"""
import argparse
import os
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inference_onnx as inf  # noqa: E402


def ms(fn, reps=3):
    fn()                                     # warm up
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(out)


def bar(v, total, width=28):
    n = int(round(width * v / total)) if total > 0 else 0
    return "#" * n + "." * (width - n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="pi_export_v3")
    ap.add_argument("--dir", required=True, help="folder of board photos")
    ap.add_argument("-n", type=int, default=6, help="how many photos")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    m = inf.Model(a.export, threads=a.threads)
    paths = inf.list_images(a.dir)[:a.n]
    if not paths:
        sys.exit(f"no images in {a.dir}")
    print(f"{len(paths)} photos | size {m.size} | grid {m.grid} | export {a.export}\n")

    acc = {}
    def add(k, v):
        acc.setdefault(k, []).append(v)

    ab_match, ab_mask = [], []
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue

        # ---------------- frame ----------------
        add("read", ms(lambda: cv2.imread(str(p)), a.reps))
        add("frame.yolo_box", ms(lambda: m.board_box(bgr), a.reps))
        crop, _ = m.board_box(bgr)
        add("frame.board_mask", ms(lambda: m.board_mask(crop), a.reps))
        msk = m.board_mask(crop)

        def quad_rest():
            cnts, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cnts, key=cv2.contourArea)
            cv2.boxPoints(cv2.minAreaRect(cv2.convexHull(c)))
        if msk is not None:
            add("frame.contour_rect", ms(quad_rest, a.reps))

        quad = m.board_quad(crop)
        if quad is not None:
            tl, tr, br, bl = quad
            nw = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
            nh = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
            dst = np.float32([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]])
            M = cv2.getPerspectiveTransform(quad, dst)
            add("frame.warp_native", ms(lambda: cv2.warpPerspective(
                crop, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), a.reps))
            native = cv2.warpPerspective(crop, M, (nw, nh), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
            add("frame.resize", ms(lambda: cv2.resize(
                native, (m.size, m.size), interpolation=cv2.INTER_AREA), a.reps))

            # A/B: find the board on a half-size photo, then scale the quad back
            small = cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2),
                               interpolation=cv2.INTER_AREA)
            t_small = ms(lambda: m.board_quad(small), a.reps)
            q2 = m.board_quad(small)
            shift = (float(np.abs(q2 * 2.0 - quad).max()) if q2 is not None else float("nan"))
            ab_mask.append((acc["frame.board_mask"][-1] + acc.get("frame.contour_rect", [0])[-1],
                            t_small, shift))

        frame, _, _ = m.canonical(bgr)

        # ---------------- register ----------------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        add("reg.sift_detect", ms(lambda: m.sift.detectAndCompute(gray, None), a.reps))
        kp, des = m.sift.detectAndCompute(gray, None)
        if des is None:
            continue
        add("reg.bf_match", ms(lambda: m.bf.knnMatch(des, m.tdes, k=2), a.reps))

        ratio = float(m.reg["sift_ratio"])
        good = [x[0] for x in m.bf.knnMatch(des, m.tdes, k=2)
                if len(x) == 2 and x[0].distance < ratio * x[1].distance]
        if len(good) < int(m.reg["min_good"]):
            continue
        src = np.float32([kp[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
        dst2 = m.tkp[[x.trainIdx for x in good]].reshape(-1, 1, 2)
        add("reg.ransac", ms(lambda: cv2.findHomography(
            src, dst2, cv2.RANSAC, float(m.reg["ransac_px"])), a.reps))
        H, mask = cv2.findHomography(src, dst2, cv2.RANSAC, float(m.reg["ransac_px"]))
        n_bf = int(mask.sum()) if mask is not None else 0
        if H is not None:
            add("reg.warp", ms(lambda: cv2.warpPerspective(
                frame, H, (m.size, m.size), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT), a.reps))
            add("reg.valid_mask", ms(lambda: cv2.warpPerspective(
                np.ones((m.size, m.size), np.uint8), H, (m.size, m.size),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0), a.reps))

        # A/B: FLANN instead of brute force, same descriptors, same ratio test
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
        t_flann = ms(lambda: flann.knnMatch(des, m.tdes, k=2), a.reps)
        g2 = [x[0] for x in flann.knnMatch(des, m.tdes, k=2)
              if len(x) == 2 and x[0].distance < ratio * x[1].distance]
        n_fl = 0
        if len(g2) >= int(m.reg["min_good"]):
            s2 = np.float32([kp[x.queryIdx].pt for x in g2]).reshape(-1, 1, 2)
            d2 = m.tkp[[x.trainIdx for x in g2]].reshape(-1, 1, 2)
            _, mk2 = cv2.findHomography(s2, d2, cv2.RANSAC, float(m.reg["ransac_px"]))
            n_fl = int(mk2.sum()) if mk2 is not None else 0
        ab_match.append((acc["reg.bf_match"][-1], t_flann, len(kp), n_bf, n_fl))

        # ---------------- backbone and score ----------------
        warped, pv, st, why = m.register(frame)
        if why != "ok":
            print(f"  {os.path.basename(str(p))}: register -> {why}, score stages skipped")
            continue
        add("backbone", ms(lambda: m.features(warped), a.reps))
        f = m.features(warped)
        add("score.confirm", ms(lambda: m.confirm(f, pv), a.reps))
        add("score.windows", ms(lambda: m.window_scores(f, pv), a.reps))

    # ---------------- report ----------------
    med = {k: statistics.median(v) for k, v in acc.items()}
    total = sum(med.values())
    print(f"{'stage':<20}{'ms':>8}  {'%':>5}")
    print("-" * 64)
    for k, v in sorted(med.items(), key=lambda kv: -kv[1]):
        print(f"{k:<20}{v:8.1f}  {100*v/total:4.1f}%  {bar(v, max(med.values()))}")
    print("-" * 64)
    print(f"{'TOTAL':<20}{total:8.1f}\n")

    if ab_match:
        bf_t = statistics.median(x[0] for x in ab_match)
        fl_t = statistics.median(x[1] for x in ab_match)
        print("A/B  matcher (the ratio test and RANSAC are identical, only the matcher changes)")
        print(f"  brute force {bf_t:7.1f} ms   inliers median "
              f"{int(statistics.median(x[3] for x in ab_match))}")
        print(f"  FLANN       {fl_t:7.1f} ms   inliers median "
              f"{int(statistics.median(x[4] for x in ab_match))}   "
              f"({bf_t/max(fl_t,1e-9):.1f}x)")
        print(f"  keypoints median {int(statistics.median(x[2] for x in ab_match))}, "
              f"min_inliers gate {m.reg['min_inliers']}")
        print("  -> take FLANN only if its inlier median keeps clear headroom over the gate.\n")

    if ab_mask:
        full = statistics.median(x[0] for x in ab_mask)
        half = statistics.median(x[1] for x in ab_mask)
        sh = [x[2] for x in ab_mask if np.isfinite(x[2])]
        print("A/B  board search on a half-size photo")
        print(f"  full size {full:7.1f} ms")
        print(f"  half size {half:7.1f} ms   ({full/max(half,1e-9):.1f}x)")
        print(f"  corner shift max {max(sh):.1f} px, median {statistics.median(sh):.1f} px"
              if sh else "  corner shift: not measurable")
        print("  -> the device score already moves when a corner lands one pixel off, so judge\n"
              "     this on the corner shift, not on the time.")


if __name__ == "__main__":
    main()
