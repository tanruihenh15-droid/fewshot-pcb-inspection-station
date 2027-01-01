#!/usr/bin/env python3
"""How far has the light drifted from the reference capture?

capture_profile.json records the condition the reference photos were taken under
(2026-09-19: Lux 40.2). Every threshold and all five support grids are tied to that
condition, so "has anything changed" is the first question to ask before trusting a verdict,
and the only question worth asking before and after rebuilding the rig.

Two ways to ask it:

    live     measure the scene NOW, under the profile's own locked controls
    --dir    read a set that was already captured, from the sidecar .json beside each photo

Both print the same five quantities, computed the way calibrate() computed them, so the
numbers are comparable:

    Lux             read back from the sensor under the LOCK (AE reports ~2% higher)
    mean_gray       mean of the preview, greyscale
    clipped_high    fraction >= 250
    clipped_low     fraction <= 5
    sharpness       Laplacian variance over the board, normalised by mean intensity

--dir is the more useful of the two, because the sets it reads already PASSED (eval_normal
0/28 false positives, defect 15/15). The spread inside a passing set is therefore drift that
was demonstrably tolerated: an empirical allowance, rather than a number someone picked.

    python3 Raspi/check_conditions.py                             # now vs the profile
    python3 Raspi/check_conditions.py --dir dataset/pipeline_test/eval_normal
    python3 Raspi/check_conditions.py --log conditions.csv        # append, to track a change

Run it from ~/yolo_project, like station.py, so capture_profile.json resolves.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

import capture_dataset as cd

FIELDS = ("lux", "mean_gray", "clipped_high", "clipped_low", "sharpness")


def board_span(main, preview):
    """-> (w, h) of the board in FULL-RES pixels, or None when the quad was not found.

    Two separate things ride on this.

    Whether it was found at all decides whether `sharpness` means anything: sharpness_on()
    falls back to the whole frame when find_board_quad returns None, and the whole frame
    (floor, curtain, the rig itself) has completely different edge energy. find_board_quad
    segments on HUE, so a dim scene can lose the board even though it is physically there.

    The size is the resolution budget. canonical() warps the quad to IMAGE_SIZE x IMAGE_SIZE,
    so a board covering fewer sensor pixels means that 768x768 array is upsampled from less
    real detail. The 2026-10-02 sweep put the cliff just below 48x48 patches, and a -16% cut
    was already enough to fail, so this number must not shrink when the rig changes.
    """
    if cd.find_board_quad is None:
        return "unavailable"
    quad = cd.find_board_quad(preview)
    if quad is None:
        return None
    scale = main.shape[1] / preview.shape[1]
    _, _, w, h = cv2.boundingRect((np.asarray(quad) * scale).astype(np.int32))
    return int(w), int(h)


def profile_reference(profile):
    d = profile.get("diagnostics", {})
    return {"lux": d.get("lux_locked"), "mean_gray": d.get("mean_gray"),
            "clipped_high": d.get("clipped_highlights_frac"),
            "clipped_low": d.get("clipped_shadows_frac"), "sharpness": d.get("focus_score")}


def stats_from_image(bgr, lux=None, sharp=None):
    """The calibrate() formulas, applied to a saved photo.

    calibrate() measured mean_gray and the clipping fractions on the 800x600 lores preview,
    so the full-res photo is resized to that size first. Area resize preserves the mean; the
    clipping fractions are only approximately preserved, since averaging pulls isolated
    extreme pixels back inside the bounds, so they read slightly LOW here, never high.
    """
    preview = cv2.resize(bgr, cd.PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    return {"lux": lux,
            "mean_gray": float(gray.mean()),
            "clipped_high": float((gray >= 250).mean()),
            "clipped_low": float((gray <= 5).mean()),
            "sharpness": sharp if sharp is not None else float(cd.sharpness_on(bgr, preview)),
            "board": board_span(bgr, preview)}


def measure_live(profile):
    """Apply the profile's locked controls and measure the scene as it is right now."""
    locked = profile["controls"]
    picam, lores_fmt = cd.build_camera()
    picam.start()
    cd.apply_controls(picam, cd.locked_controls(picam, locked, profile.get("isp", cd.NEUTRAL_ISP)))
    time.sleep(cd.settle_time(locked))
    try:
        lux = cd.read_settled_controls(picam)["Lux"]
        preview = cd.grab_preview(picam, lores_fmt)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        main = picam.capture_array("main")[:, :, :3]
        return {"lux": float(lux),
                "mean_gray": float(gray.mean()),
                "clipped_high": float((gray >= 250).mean()),
                "clipped_low": float((gray <= 5).mean()),
                "sharpness": float(cd.sharpness_on(main, preview)),
                "board": board_span(main, preview)}
    finally:
        picam.stop()
        picam.close()


def measure_dir(folder):
    """-> (per-image stats, how many had a sidecar). Shots the capture rejected are skipped."""
    rows, with_sidecar = [], 0
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg"))
                   + glob.glob(os.path.join(folder, "*.png")))
    for p in paths:
        side = os.path.splitext(p)[0] + ".json"
        lux, sharp = None, None
        if os.path.exists(side):
            try:
                meta = json.load(open(side, encoding="utf-8"))
            except (ValueError, OSError):
                meta = {}
            if meta.get("rejected"):
                continue
            lux = (meta.get("actual") or {}).get("Lux")
            sharp = meta.get("sharpness")
            if lux is not None or sharp is not None:
                with_sidecar += 1
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        s = stats_from_image(bgr, lux if (lux or 0) > 0 else None, sharp)
        s["file"] = os.path.basename(p)
        rows.append(s)
    return rows, with_sidecar


def fmt(k, v):
    if v is None:
        return "--"
    return f"{v:.4f}" if k.startswith("clipped") else f"{v:.1f}"


def drift_line(k, ref, now):
    if ref is None or now is None:
        return "--"
    if k.startswith("clipped"):                      # a fraction: report the difference
        return f"{now - ref:+.4f}"
    if abs(ref) < 1e-9:
        return "--"
    return f"{(now - ref) / ref * 100:+.1f}%"


def verdict(k, ref, now):
    """Only two of the five have a guard the pipeline actually enforces."""
    if ref is None or now is None:
        return ""
    if k == "lux":
        off = abs(now - ref) / ref
        return (f"PASS  (guard +-{cd.LUX_TOLERANCE:.0%})" if off <= cd.LUX_TOLERANCE
                else f"FAIL  every shot becomes INVALID (off by {off:.1%})")
    if k == "sharpness":
        return ("PASS" if now >= cd.SHARP_REJECT * ref
                else f"FAIL  below {cd.SHARP_REJECT:.0%} of reference -> rejected as blurred")
    return ""


def report(ref, now, title):
    print(f"\n{'quantity':<14}{'reference':>11}{title:>11}{'drift':>10}   guard")
    print("-" * 76)
    for k in FIELDS:
        print(f"{k:<14}{fmt(k, ref[k]):>11}{fmt(k, now[k]):>11}{drift_line(k, ref[k], now[k]):>10}"
              f"   {verdict(k, ref[k], now[k])}")


def report_board(spans, n_total):
    """Found-rate and size, the two things `sharpness` and the resolution budget depend on."""
    if any(s == "unavailable" for s in spans):
        # capture_dataset swallows this import in a bare `except ImportError`, so without
        # saying it out loud the result is indistinguishable from "no board in the picture",
        # and the blame lands on the lighting instead of on a missing file.
        print("\nboard located : BOARD FINDER UNAVAILABLE")
        print("  capture_dataset could not import find_board_quad from shared.py, so it set it")
        print("  to None and every lookup returns nothing. This also silently disables the")
        print("  board-region sharpness in capture_dataset itself. Get the real error with:")
        print("    python3 -c \"import sys; sys.path.insert(0,'Raspi'); "
              "from shared import SIZE_A, find_board_quad, quad_size\"")
        return
    found = [s for s in spans if s is not None]
    print(f"\nboard located : {len(found)}/{n_total}")
    if not found:
        print("  The finder ran but matched nothing in any frame. find_board_quad segments on")
        print("  HUE, so a dim or colour-shifted scene loses the board even when it is in")
        print("  place. sharpness above was therefore measured on the WHOLE frame and is not")
        print("  comparable.")
        return
    w = sorted(s[0] for s in found)
    h = sorted(s[1] for s in found)
    mid = len(found) // 2
    print(f"  span (full-res px)  median {w[mid]} x {h[mid]}   min {w[0]} x {h[0]}")
    print("  This is the resolution budget: canonical() upsamples this region to 768x768.")
    print("  It must not shrink when the rig changes - the 10-02 sweep failed at -16%.")
    if len(found) < n_total:
        print(f"  {n_total - len(found)} frame(s) lost the board; their sharpness used the whole "
              f"frame and is not comparable.")


def spread_table(rows, med):
    print(f"\n{'quantity':<14}{'min':>11}{'median':>11}{'max':>11}{'spread':>11}")
    print("-" * 76)
    for k in FIELDS:
        vals = [r[k] for r in rows if r[k] is not None]
        if not vals:
            print(f"{k:<14}{'--':>11}")
            continue
        lo, hi = min(vals), max(vals)
        if k.startswith("clipped") or not med[k] or abs(med[k]) < 1e-9:
            sp = f"{hi - lo:.4f}"
        else:
            sp = f"{(hi - lo) / abs(med[k]) * 100:.1f}%"
        print(f"{k:<14}{fmt(k, lo):>11}{fmt(k, med[k]):>11}{fmt(k, hi):>11}{sp:>11}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=cd.PROFILE_PATH)
    ap.add_argument("--dir", help="read an already-captured set instead of using the camera")
    ap.add_argument("--log", help="append the measurement to this CSV, to track a change")
    a = ap.parse_args()

    if not os.path.exists(a.profile):
        sys.exit(f"{a.profile} not found. Run this from ~/yolo_project, where "
                 f"capture_profile.json lives, or pass --profile.")
    profile = json.load(open(a.profile, encoding="utf-8"))
    ref = profile_reference(profile)
    print(f"reference: {a.profile} captured {profile.get('created', '?')}")

    if a.dir:
        rows, n_side = measure_dir(a.dir)
        if not rows:
            sys.exit(f"no usable photos in {a.dir}")
        med = {k: (float(np.median([r[k] for r in rows if r[k] is not None]))
                   if any(r[k] is not None for r in rows) else None) for k in FIELDS}
        report(ref, med, "median")
        print(f"\n{len(rows)} photos ({n_side} with a sidecar)")
        report_board([r["board"] for r in rows], len(rows))
        spread_table(rows, med)
        print("\nThis set already passed, so its spread is drift the system demonstrably")
        print("tolerated. Compare a live measurement against THAT band, not against the")
        print("single reference value.")
        now = med
    else:
        now = measure_live(profile)
        report(ref, now, "now")
        report_board([now["board"]], 1)
        print("\nLux and sharpness are enforced per shot; the other three are diagnostic only.")
        print("To turn a FAIL into a decision, compare the drift with the spread inside a set")
        print("that passed:")
        print("  python3 Raspi/check_conditions.py --dir dataset/pipeline_test/eval_normal")

    if a.log:
        new = not os.path.exists(a.log)
        with open(a.log, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["when", "source", *FIELDS])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), a.dir or "live",
                        *[("" if now[k] is None else round(now[k], 4)) for k in FIELDS]])
        print(f"\nappended to {a.log}")


if __name__ == "__main__":
    main()
