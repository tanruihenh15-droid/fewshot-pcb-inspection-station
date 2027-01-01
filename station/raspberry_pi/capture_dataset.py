#!/usr/bin/env python3
"""
capture_dataset.py — reference / test board capture for the Arduino inspection rig.

WHY THIS IS NOT THE OLD SCRIPT
------------------------------
The old version ran with AeEnable=True (auto exposure) and auto white balance.
That was fine when we only needed pictures. It is actively harmful now: the
target-domain detector separates missingcom from the normal ceiling by about
+0.002, and frame-to-frame exposure drift moves the feature statistics by more
than that. Reference boards and test boards MUST be captured under identical
sensor settings or the margin is noise.

THREE MODES
-----------
    python3 capture_dataset.py --preview
        Live view for setting up the camera: board outline with its size in
        sensor pixels, a focus score, and the live exposure. Nothing is saved.
        Use it to set camera height and focus BEFORE calibrating.

    python3 capture_dataset.py --calibrate
        Runs auto exposure/AWB, lets it settle, prints the converged values and
        writes them to capture_profile.json. Do this ONCE per lighting setup /
        per fixture, with a normal board in the jig.

    python3 capture_dataset.py --session support_5shot
        Loads capture_profile.json, LOCKS those exact values, and captures.
        Every image gets a sidecar .json recording the settings actually used,
        so you can prove afterwards that the set is consistent.

Re-run --calibrate whenever you move the lights, the camera, or the jig.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from picamera2 import Picamera2

try:
    from shared import SIZE_A, find_board_quad, quad_size
except ImportError:          # shared.py not copied over: capture still works
    find_board_quad = None

# ====================================================
# Config
# ====================================================
FULL_SIZE = (3280, 2464)          # sensor stills; 1024 pipeline has plenty of headroom
PREVIEW_SIZE = (800, 600)         # on-screen only, never saved
PROFILE_NAME = "capture_profile.json"
PROFILE_PATH = PROFILE_NAME       # the shared one, in the working directory
DATASET_ROOT = "dataset"

# Neutral ISP. Sharpness>1 manufactures edge energy that DINOv3 reads as real
# structure and it amplifies sensor noise into patch-level features. Keep 1.0
# unless you have a measured reason to change it, and if you do change it,
# re-capture the reference set with the same value.
NEUTRAL_ISP = {
    "Sharpness": 1.0,
    "Contrast": 1.0,
    "Saturation": 1.0,
    "NoiseReductionMode": 1,      # 1 = fast/minimal; avoid aggressive NR
}

# AE convergence is detected, not timed. A fixed wait was the overexposure bug.
AE_TIMEOUT_SECONDS = 20.0         # give up after this and refuse to write a profile
AE_MIN_SECONDS = 2.0              # never accept convergence sooner than this
AE_STABLE_FRAMES = 6              # consecutive frames that must agree
AE_TOLERANCE = 0.02               # 2% spread across those frames = settled
AF_MANUAL, AF_AUTO, AF_CONTINUOUS = 0, 1, 2   # libcamera AfMode values
FOCUS_EVERY = 5                   # preview frames between (slow) full-res focus scores
FOCUS_DROP_WARN = 0.6             # session focus below 60% of calibration = lens was bumped
BRIGHTNESS_TOLERANCE = 0.10       # locked-vs-calibrated mean gray drift that warrants a warning
MAX_GAIN_DEFAULT = 2.0            # above this, trade gain for exposure time (static scene)
MAX_EXPOSURE_US = 500_000         # longer than this and any vibration blurs the shot
FLICKER_PERIOD_US = 10_000        # 50 Hz mains -> room lights flicker at 100 Hz
CAPTURE_SETTLE_S = 0.6            # wait after SPACE so the keypress shake dies out
# Per-shot guards. Tuned on Custom Board_1, where one lamp state gave Lux
# 29.4-31.1 across board poses; hands/shadows dropped it to 21-28 and a lamp
# being switched on raised it to 36-39.
MIN_SHOT_INTERVAL_S = 1.5         # holding SPACE auto-repeats; one shot per press
# Lux is libcamera's estimate from the IMAGE, not a light meter, so a paler board reads
# brighter under the same lamp. Under the 2026-10-07 lamp board A read ~135 and board B ~141
# (+5%) while the light itself was steady, so +-5% rejected a whole board. Widened to +-10%:
# still catches a lamp switched on (+20-30% on Custom Board_1) and most hands and shadows.
LUX_TOLERANCE = 0.10              # shot Lux vs reference beyond this -> rejected
SHARP_REJECT = 0.6                # board sharpness below 60% of calibration -> rejected


NO_CAMERA_HELP = """
[NO CAMERA] libcamera detected 0 cameras.
  This is a cable/config problem, not a Python problem. Check, in order:

    1) rpicam-hello --list-cameras
       Does libcamera itself see it? If this says "No cameras available",
       nothing in Python can help.

    2) Power the Pi OFF, then reseat the CSI ribbon at BOTH ends. Contacts
       must face the right way, the cable pushed fully home, latch pressed
       down. This is the single most common cause.

    3) The Pi 5 has two camera ports. Try CAM0 and CAM1.

    4) grep -iE "camera|dtoverlay" /boot/firmware/config.txt
       Needs camera_auto_detect=1, or an explicit overlay for older modules
       (e.g. dtoverlay=ov5647). Reboot after editing.

    5) dmesg | grep -iE "imx|ov5647|csi|cfe"
       Shows driver bind errors when the sensor is seen but fails to probe.
"""

# ====================================================
# Camera helpers
# ====================================================
class CalibrationError(Exception):
    """The scene cannot be calibrated: say why rather than pin a half-converged exposure."""


def profile_path(export=None):
    """Where this product's camera profile lives.

    An export that carries its own profile uses it; everything else keeps using the shared
    file in the working directory. That is what lets two products with different lighting
    share one Pi: each bank was built under its own exposure, and each is scored under it.
    """
    if export:
        own = os.path.join(export, PROFILE_NAME)
        if os.path.exists(own):
            return own
    return PROFILE_PATH


def load_profile(export=None):
    """(profile, path) for this export, or (None, path) when there is nothing to read."""
    path = profile_path(export)
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh), path
    except Exception:
        return None, path


def build_camera():
    """Full-res main stream for saving + small lores stream for a smooth preview.

    Capturing 3280x2464 every loop iteration just to draw a preview is what made
    the old script lag. The lores stream is produced by the ISP in parallel and
    costs almost nothing.
    """
    if not Picamera2.global_camera_info():
        sys.exit(NO_CAMERA_HELP)

    picam = Picamera2()

    # picamera2 format names are the fourcc codes and read backwards from what
    # you expect: "RGB888" puts BLUE in the first byte, i.e. the numpy array is
    # already OpenCV-native BGR. Ask for it explicitly and then do NO colour
    # conversion anywhere. Relying on the default format and "fixing" it with
    # cvtColor is what swapped red and blue.
    for lores_fmt in ("RGB888", "YUV420"):
        try:
            picam.configure(picam.create_still_configuration(
                main={"size": FULL_SIZE, "format": "RGB888"},
                lores={"size": PREVIEW_SIZE, "format": lores_fmt},
                display="lores",
            ))
            return picam, lores_fmt
        except Exception as exc:
            print(f"[warn] lores format {lores_fmt} rejected ({exc})")

    # Some sensor/driver combinations refuse any lores stream alongside a
    # full-res still. Fall back to main-only and downscale for preview.
    print("[warn] no lores stream; preview will use the full-res stream (slower)")
    picam.configure(picam.create_still_configuration(
        main={"size": FULL_SIZE, "format": "RGB888"}))
    return picam, None


def apply_controls(picam, controls):
    """set_controls is all-or-nothing: one unsupported key raises and none of
    the others get applied. The exposure/AWB locks are the whole point of this
    script, so fall back to applying them individually and say exactly which
    one the sensor rejected rather than dying with everything unset.
    """
    try:
        picam.set_controls(controls)
        return controls
    except Exception as exc:
        print(f"[warn] batch set_controls failed ({exc}); applying one by one")

    applied = {}
    for key, value in controls.items():
        try:
            picam.set_controls({key: value})
            applied[key] = value
        except Exception as exc:
            print(f"  [!] sensor rejected {key}={value}: {exc}")
    for key in ("AeEnable", "AwbEnable", "ExposureTime", "AnalogueGain",
                "AfMode", "LensPosition"):
        if key in controls and key not in applied:
            sys.exit(f"could not apply {key} - without it the capture is not "
                     f"reproducible, which defeats the purpose. Fix this first.")
    return applied


def grab_preview(picam, lores_fmt):
    """Return a BGR preview frame (already BGR - no conversion)."""
    if lores_fmt is None:
        return cv2.resize(picam.capture_array("main"), PREVIEW_SIZE,
                          interpolation=cv2.INTER_AREA)

    arr = picam.capture_array("lores")
    if lores_fmt == "RGB888":
        return arr[:, :, :3]                      # already B, G, R
    return cv2.cvtColor(arr, cv2.COLOR_YUV420p2BGR)


def annotate_framing(preview):
    """Outline the board and report its size in SENSOR pixels.

    The network input is 1024x1024. If the board covers fewer sensor pixels
    than that, the image is upsampled and the extra resolution 1024 was chosen
    for (bentpin, burn) does not exist. Red = too small, move the camera
    closer; yellow = just enough; green = headroom.
    """
    if find_board_quad is None:
        return preview
    preview = np.ascontiguousarray(preview)
    quad = find_board_quad(preview)
    if quad is None:
        cv2.putText(preview, "board not found", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return preview

    scale = FULL_SIZE[0] / preview.shape[1]
    w, h = quad_size(quad)
    short = int(min(w, h) * scale)
    if short < SIZE_A:
        colour, verdict = (0, 0, 255), "TOO SMALL - move closer"
    elif short < 1.5 * SIZE_A:
        colour, verdict = (0, 255, 255), "ok, little headroom"
    else:
        colour, verdict = (0, 255, 0), "good"
    cv2.polylines(preview, [quad.astype(np.int32)], True, colour, 2)
    cv2.putText(preview, f"board ~{int(w*scale)}x{int(h*scale)}px  {verdict}",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    return preview


def read_settled_controls(picam):
    """Read back what AE/AWB actually converged to."""
    md = picam.capture_metadata()
    gains = md.get("ColourGains")
    return {
        "ExposureTime": int(md["ExposureTime"]),
        "AnalogueGain": float(md["AnalogueGain"]),
        # libcamera's total gain is Analogue x Digital. AE freely uses digital
        # gain, but disabling AE resets it to 1.0 - so if we only pin the
        # analogue half, brightness jumps the moment we lock. Record both.
        "DigitalGain": float(md.get("DigitalGain", 1.0)),
        "ColourGains": [float(gains[0]), float(gains[1])] if gains else None,
        "Lux": float(md.get("Lux", -1.0)),
        # Only autofocus cameras report this. A lens that hunts between shots
        # changes the image as much as drifting exposure does.
        "LensPosition": float(md["LensPosition"]) if "LensPosition" in md else None,
    }


def wait_for_ae(picam, lores_fmt, window_title, show=True):
    """Wait until AE/AWB actually stop moving, not for a fixed number of seconds.

    This is the bug that produced blown-out captures: a still configuration at
    full resolution starts with a long exposure and AE converges DOWNWARDS. A
    flat 4-second wait read the metadata mid-convergence and pinned an exposure
    far longer than the scene needs, so --calibrate looked fine on screen while
    --session came out white.
    """
    history, start = [], time.time()
    while time.time() - start < AE_TIMEOUT_SECONDS:
        if show:                       # no display inside the station; the wait is the same
            cv2.imshow(window_title, annotate_framing(grab_preview(picam, lores_fmt)))
            cv2.waitKey(1)
        else:
            grab_preview(picam, lores_fmt)    # keep pulling frames so AE keeps converging

        md = picam.capture_metadata()
        history.append((float(md["ExposureTime"]), float(md["AnalogueGain"])))
        history = history[-AE_STABLE_FRAMES:]

        if len(history) < AE_STABLE_FRAMES or time.time() - start < AE_MIN_SECONDS:
            continue

        exps = [h[0] for h in history]
        gains = [h[1] for h in history]
        exp_spread = (max(exps) - min(exps)) / max(max(exps), 1.0)
        gain_spread = (max(gains) - min(gains)) / max(max(gains), 1e-6)
        if exp_spread < AE_TOLERANCE and gain_spread < AE_TOLERANCE:
            return True, time.time() - start

    return False, time.time() - start


def warn_if_no_shared():
    if find_board_quad is None:
        print("[warn] shared.py not found next to this script - no board outline "
              "or size check. Copy shared.py into the same folder.")


def has_af(picam):
    return "AfMode" in picam.camera_controls


def run_autofocus(picam):
    """One AF sweep; the lens stays where it lands and calibrate reads it back."""
    try:
        ok = picam.autofocus_cycle()
    except Exception as exc:
        print(f"  [warn] autofocus failed ({exc})")
        return False
    print(f"  autofocus {'converged' if ok else 'did NOT converge - check the focus score'}")
    return ok


def focus_score(picam, preview):
    """Variance of the Laplacian over the board, measured at FULL resolution.

    Only meaningful relative to itself: turn the focus ring until it peaks.
    The preview is too downscaled to show fine focus, hence the full-res grab.
    """
    return sharpness_on(picam.capture_array("main")[:, :, :3], preview)


def sharpness_on(main, preview):
    """Laplacian variance of the board region of a full-res frame; the board is
    located on the (small) preview. Same metric for calibration and shots."""
    region = main
    if find_board_quad is not None:
        quad = find_board_quad(preview)
        if quad is not None:
            scale = main.shape[1] / preview.shape[1]
            x, y, w, h = cv2.boundingRect((quad * scale).astype(np.int32))
            region = main[max(0, y):y + h, max(0, x):x + w]
    if region.size == 0:
        region = main
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    # Normalised by mean intensity: Laplacian variance scales with contrast SQUARED, so an
    # unnormalised score falls when the room gets darker and reads as "out of focus". On this
    # rig it did exactly that - 70 -> 49 was a 14% drop in brightness, not a lens that moved.
    return float(cv2.Laplacian(gray, cv2.CV_64F).var() / max(gray.mean(), 1e-6) ** 2 * 1e4)


def preview_mode():
    print("=" * 60)
    print("预览模式 — 调相机高度和对焦，什么都不保存")
    print("  1. 放一块正常板进治具")
    print("  2. 调相机高度，直到板子的框变【绿色】")
    print("  3. 调对焦，让 focus 数字到最高（peak）")
    print("  r = 重置 peak（移动相机后按）  |  ESC = 退出")
    print("=" * 60)
    warn_if_no_shared()

    picam, lores_fmt = build_camera()
    picam.start()
    ctrl = {"AeEnable": True, "AwbEnable": True, **NEUTRAL_ISP}
    af = has_af(picam)
    if af:
        ctrl["AfMode"] = AF_CONTINUOUS
        print("  这个相机有自动对焦：预览时持续对焦，--calibrate 时会锁定镜头位置。")
    else:
        print("  定焦/手动对焦镜头：转镜头看 focus 数字，找到最高点。")
    apply_controls(picam, ctrl)

    title = "Preview - set height and focus, ESC to quit"
    score = peak = 0.0
    exp = gain = lens = None
    n = 0
    try:
        while True:
            raw = grab_preview(picam, lores_fmt)
            if n % FOCUS_EVERY == 0:
                score = focus_score(picam, raw)
                peak = max(peak, score)
                md = picam.capture_metadata()
                exp, gain = md.get("ExposureTime"), md.get("AnalogueGain")
                lens = md.get("LensPosition")
            n += 1

            shown = annotate_framing(raw.copy())
            cv2.putText(shown, "PREVIEW - nothing is saved", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            near_peak = peak > 0 and score >= 0.95 * peak
            cv2.putText(shown, f"focus {score:.0f}  (peak {peak:.0f})", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if near_peak else (0, 255, 255), 2)
            if exp is not None:
                info = f"exp {exp}us  gain {gain:.2f}"
                if lens is not None:
                    info += f"  lens {lens:.2f}"
                cv2.putText(shown, info, (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(title, shown)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord("r"):
                peak = 0.0
    finally:
        picam.stop()
        picam.close()
        cv2.destroyAllWindows()

    print(f"\n最后 focus {score:.0f} / peak {peak:.0f}")
    print("框是绿色、focus 在峰值附近之后，跑：  python3 capture_dataset.py --calibrate")


def rebalance_exposure(settled, max_gain):
    """Same brightness, less gain: move it onto a longer exposure instead.

    The Pi's AE stops lengthening the shutter at ~66.7 ms (its 'normal'
    exposure profile) and then turns the gain up. For a board sitting still in
    a jig that is the wrong trade: gain amplifies sensor noise straight into
    the patch features, while a longer exposure collects more light. Output
    brightness ~ exposure x total gain, so keep that product and shift it.
    """
    total = settled["AnalogueGain"] * settled.get("DigitalGain", 1.0)
    if total <= max_gain:
        return settled, False
    product = settled["ExposureTime"] * total
    exp = min(product / max_gain, MAX_EXPOSURE_US)
    # A whole number of flicker periods, so mains-powered room lights cannot
    # make one frame brighter than the next.
    exp = max(FLICKER_PERIOD_US, round(exp / FLICKER_PERIOD_US) * FLICKER_PERIOD_US)
    out = dict(settled)
    out["ae_original"] = {k: settled[k] for k in
                          ("ExposureTime", "AnalogueGain", "DigitalGain")}
    out["ExposureTime"] = int(exp)
    out["AnalogueGain"] = round(product / exp, 3)   # exact product after rounding
    out["DigitalGain"] = 1.0
    return out, True


def locked_controls(picam, locked, isp):
    """Everything automatic off, every value pinned.

    Used by BOTH calibrate and capture, so the calibration diagnostics are
    measured under exactly the settings the capture session will run with.
    """
    exp = int(locked["ExposureTime"])
    controls = {
        "AeEnable": False,
        "AwbEnable": False,
        "ExposureTime": exp,
        # Disabling AE resets DigitalGain to 1.0, so fold what AE was applying
        # digitally into the analogue value we pin.
        "AnalogueGain": locked["AnalogueGain"] * locked.get("DigitalGain", 1.0),
        # Frames must be allowed to last longer than the exposure.
        "FrameDurationLimits": (100, exp + 20000),
        **isp,
    }
    if locked.get("ColourGains"):
        controls["ColourGains"] = tuple(locked["ColourGains"])
    if locked.get("LensPosition") is not None and has_af(picam):
        controls["AfMode"] = AF_MANUAL
        controls["LensPosition"] = locked["LensPosition"]
    return controls


def settle_time(locked):
    """Pinned values take several frames to reach the sensor."""
    return max(1.5, 8 * locked["ExposureTime"] / 1e6)


# ====================================================
# Calibrate
# ====================================================
def calibrate_on(picam, lores_fmt, max_gain=MAX_GAIN_DEFAULT, say=print, show=False):
    """Measure a camera profile on a camera that is ALREADY open and running.

    Leaves the camera on the locked settings it chose - the caller decides whether to keep
    them (enrolling a product) or put its own back (the station returning to inspection).
    Writes nothing: the profile is returned so the caller can file it with the right export.
    """
    apply_controls(picam, {"AeEnable": True, "AwbEnable": True, **NEUTRAL_ISP})
    say("waiting for AE/AWB to stop moving (up to %.0fs)..." % AE_TIMEOUT_SECONDS)
    converged, elapsed = wait_for_ae(picam, lores_fmt, "calibrating", show=show)
    if has_af(picam):
        run_autofocus(picam)
    settled = read_settled_controls(picam)
    if not converged:
        raise CalibrationError(
            "the exposure was still moving after %.1fs (now %sus / gain %.2f). Nothing was "
            "saved: pinning a half-converged exposure is exactly what produces blown-out "
            "captures. Usually the light is flickering or changing, something in the frame "
            "is moving, or the scene is too dark for AE to settle."
            % (elapsed, settled["ExposureTime"], settled["AnalogueGain"]))
    say("  AE converged in %.1fs (exp %sus, gain %.2f)"
        % (elapsed, settled["ExposureTime"], settled["AnalogueGain"] * settled["DigitalGain"]))

    settled, rebalanced = rebalance_exposure(settled, max_gain)
    if rebalanced:
        o = settled["ae_original"]
        say("  gain was too high - traded for a longer exposure at the same brightness: "
            "%sus x %.2f -> %sus x %.2f"
            % (o["ExposureTime"], o["AnalogueGain"] * o["DigitalGain"],
               settled["ExposureTime"], settled["AnalogueGain"]))

    # Measure everything below under the LOCKED settings - what inspection will actually see -
    # not under AE, which was using different values.
    apply_controls(picam, locked_controls(picam, settled, NEUTRAL_ISP))
    time.sleep(settle_time(settled))
    lux_locked = read_settled_controls(picam)["Lux"]
    gray = cv2.cvtColor(grab_preview(picam, lores_fmt), cv2.COLOR_BGR2GRAY)
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "full_size": list(FULL_SIZE),
        "controls": settled,
        "isp": NEUTRAL_ISP,
        "diagnostics": {
            "mean_gray": round(float(gray.mean()), 2),
            "clipped_highlights_frac": round(float((gray >= 250).mean()), 4),
            "clipped_shadows_frac": round(float((gray <= 5).mean()), 4),
            "focus_score": round(focus_score(picam, grab_preview(picam, lores_fmt)), 1),
            "lux_locked": round(lux_locked, 2),
        },
    }


def profile_warnings(profile):
    """Everything worth saying about a profile, in one place, so the command line and the
    enrolment page cannot drift apart on what counts as a bad calibration."""
    c, d = profile["controls"], profile["diagnostics"]
    out = []
    if d["clipped_highlights_frac"] > 0.01:
        out.append("%.1f%% of the frame is near white - highlight detail is lost; dim the "
                   "light or shorten the exposure" % (d["clipped_highlights_frac"] * 100))
    if d["clipped_shadows_frac"] > 0.05:
        out.append("%.1f%% of the frame is near black - shadow detail is lost; add light"
                   % (d["clipped_shadows_frac"] * 100))
    if c["DigitalGain"] > 1.05:
        out.append("AE used %.2fx digital gain; it is folded into the locked analogue gain, "
                   "but adjusting the light until it returns to 1.0 is cleaner"
                   % c["DigitalGain"])
    if c["AnalogueGain"] > 4.0:
        out.append("gain %.1f is high - noise reaches the patch features; add light rather "
                   "than gain" % c["AnalogueGain"])
    if c["ExposureTime"] > 100_000:
        out.append("exposure is %.0f ms - nothing may touch the rig while a photo is taken"
                   % (c["ExposureTime"] / 1000))
    return out


def calibrate(max_gain=MAX_GAIN_DEFAULT):
    print("=" * 60)
    print("校准模式 — 让 AE/AWB 自动收敛，"
          "然后把结果锁下来")
    print("请把一块【正常板】放进治具，"
          "光照调到最终状态，然后不要再动。")
    print("=" * 60)
    warn_if_no_shared()

    picam, lores_fmt = build_camera()
    picam.start()
    try:
        profile = calibrate_on(picam, lores_fmt, max_gain, show=True)
    except CalibrationError as exc:
        picam.stop(); picam.close(); cv2.destroyAllWindows()
        sys.exit("\n[未收敛] %s" % exc)
    finally:
        try:
            picam.stop(); picam.close(); cv2.destroyAllWindows()
        except Exception:
            pass

    with open(PROFILE_PATH, "w", encoding="utf-8") as fh:
        json.dump(profile, fh, indent=2)

    settled, d = profile["controls"], profile["diagnostics"]
    print("\n锁定值（--session 会用这一组）：")
    print(f"  ExposureTime : {settled['ExposureTime']} us")
    print(f"  AnalogueGain : {settled['AnalogueGain']:.3f}")
    print(f"  DigitalGain  : {settled['DigitalGain']:.3f}")
    print(f"  ColourGains  : {settled['ColourGains']}")
    print(f"  Lux          : {settled['Lux']:.1f}")
    print(f"  mean gray    : {d['mean_gray']:.1f}")
    print(f"  focus score  : {d['focus_score']:.0f}")
    print(f"  Lux (locked) : {d['lux_locked']:.1f}  (each shot must stay within "
          f"±{LUX_TOLERANCE:.0%})")
    if settled.get("LensPosition") is not None:
        print(f"  LensPosition : {settled['LensPosition']:.3f}  (will be locked)")

    for w in profile_warnings(profile):
        print("  [!] " + w)
    if settled["AnalogueGain"] > max_gain + 0.01:
        print(f"  [!] 曝光已拉到上限 {MAX_EXPOSURE_US // 1000} ms，"
              f"增益仍然是 {settled['AnalogueGain']:.2f} —— "
              f"光实在太少，必须加灯。")

    print(f"\n已写入 {PROFILE_PATH}")
    print("接下来按这四个名字采集（notebook §1 "
          "直接认这些目录，不用改名）：")
    for name, n in (("support_5shot", "正好 5 张"), ("calib_normal", "约 16 张"),
                    ("eval_normal", "约 16 张"), ("defect", "9 张以上")):
        print(f"    python3 capture_dataset.py --session {name:<14} # {n}")


def capture(session):
    warn_if_no_shared()
    if not os.path.exists(PROFILE_PATH):
        sys.exit(f"找不到 {PROFILE_PATH} — 先跑 python3 capture_dataset.py --calibrate")

    with open(PROFILE_PATH, encoding="utf-8") as fh:
        profile = json.load(fh)
    locked = profile["controls"]

    save_dir = os.path.join(DATASET_ROOT, session)
    os.makedirs(save_dir, exist_ok=True)

    picam, lores_fmt = build_camera()
    picam.start()

    # THE POINT OF THIS SCRIPT: everything auto is off, values are pinned.
    apply_controls(picam, locked_controls(picam, locked, profile.get("isp", NEUTRAL_ISP)))
    time.sleep(settle_time(locked))

    # Verify the lock actually reproduces the calibration frame. This is the
    # check that would have caught the blown-out captures immediately instead
    # of after a whole reference set had been shot.
    ref_gray = profile.get("diagnostics", {}).get("mean_gray")
    now_gray = float(cv2.cvtColor(grab_preview(picam, lores_fmt),
                                  cv2.COLOR_BGR2GRAY).mean())
    if ref_gray:
        drift = abs(now_gray - ref_gray) / max(ref_gray, 1.0)
        if drift > BRIGHTNESS_TOLERANCE:
            print(f"[!] 亮度对不上：校准时 mean gray {ref_gray:.1f}，现在 {now_gray:.1f} "
                  f"（差 {drift*100:.0f}%）。")
            print("    光照变了，或者 profile 是在不同条件下校准的。重跑 --calibrate，"
                  "不要用这个 profile 采集参考集。")
        else:
            print(f"  亮度校验通过 (mean gray {now_gray:.1f} vs 校准 {ref_gray:.1f})")

    ref_focus = profile.get("diagnostics", {}).get("focus_score")
    if ref_focus:
        now_focus = focus_score(picam, grab_preview(picam, lores_fmt))
        if now_focus < FOCUS_DROP_WARN * ref_focus:
            print(f"[!] 对焦变差了：校准时 {ref_focus:.0f}，现在 {now_focus:.0f}。"
                  f"镜头可能被碰过。用 --preview 重新对焦，然后重跑 --calibrate。")
        else:
            print(f"  对焦校验通过 (focus {now_focus:.0f} vs 校准 {ref_focus:.0f})")

    print("=" * 60)
    print(f"采集模式 | session = {session}")
    print(f"  锁定曝光 : {locked['ExposureTime']} us")
    print(f"  锁定增益 : {locked['AnalogueGain']:.3f}")
    print(f"  锁定 AWB : {locked['ColourGains']}")
    print(f"  保存到   : {save_dir}/")
    print("  SPACE = 拍一张全分辨率原图   |   ESC = 退出")
    print("=" * 60)

    rej_dir = os.path.join(save_dir, "_rejected")
    good = len([f for f in os.listdir(save_dir) if f.endswith(".jpg")])
    counter = good + (len([f for f in os.listdir(rej_dir) if f.endswith(".jpg")])
                      if os.path.isdir(rej_dir) else 0)
    drift_warned = False
    # Measured under the lock by --calibrate; older profiles lack it, in which
    # case the first shot of the session becomes the reference.
    ref_lux = profile.get("diagnostics", {}).get("lux_locked") or None
    last_shot = 0.0
    print(f"  每张都会检查：光线 (Lux ±{LUX_TOLERANCE:.0%})、清晰度、连拍。"
          f"不合格的放进 {rej_dir}/")

    try:
        while True:
            preview = annotate_framing(grab_preview(picam, lores_fmt))
            cv2.putText(preview, f"{session} | saved: {good}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(preview, "LOCKED AE/AWB", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Capture - SPACE to save, ESC to quit", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key != 32:
                continue
            if time.time() - last_shot < MIN_SHOT_INTERVAL_S:
                continue          # key auto-repeat from a held SPACE, not a new press

            # Let the shake from pressing SPACE die out, then skip the frame
            # that was already exposing while the desk was still moving.
            time.sleep(CAPTURE_SETTLE_S)
            picam.capture_metadata()
            frame_bgr = picam.capture_array("main")[:, :, :3]
            actual = read_settled_controls(picam)

            # Verify the sensor really is where we pinned it. Silent drift here
            # is exactly the failure mode this script exists to prevent.
            exp_drift = abs(actual["ExposureTime"] - locked["ExposureTime"])
            target_gain = locked["AnalogueGain"] * locked.get("DigitalGain", 1.0)
            gain_drift = abs(actual["AnalogueGain"] - target_gain)
            if (exp_drift > 0.01 * locked["ExposureTime"] or gain_drift > 0.05) and not drift_warned:
                print(f"  [!] 传感器设置漂移: exp {actual['ExposureTime']} vs "
                      f"{locked['ExposureTime']}, gain {actual['AnalogueGain']:.3f} vs "
                      f"{target_gain:.3f} — 这批图不要混进参考集")
                drift_warned = True

            reasons = []
            lux = actual.get("Lux", -1.0)
            if ref_lux is None and lux > 0:
                ref_lux = lux
            if ref_lux and lux > 0 and abs(lux - ref_lux) / ref_lux > LUX_TOLERANCE:
                reasons.append(f"light changed: Lux {lux:.1f} vs {ref_lux:.1f} "
                               f"(hand/shadow in frame, or a lamp changed)")
            sharp = sharpness_on(frame_bgr, cv2.resize(frame_bgr, PREVIEW_SIZE,
                                                       interpolation=cv2.INTER_AREA))
            if ref_focus and sharp < SHARP_REJECT * ref_focus:
                reasons.append(f"blurred: sharpness {sharp:.0f} vs calibration "
                               f"{ref_focus:.0f} (board moved during exposure?)")

            stamp = time.strftime("%Y%m%d_%H%M%S")
            base = f"{session}_{stamp}_{counter:04d}"
            out_dir = rej_dir if reasons else save_dir
            os.makedirs(out_dir, exist_ok=True)
            img_path = os.path.join(out_dir, base + ".jpg")

            # JPEG quality 95: the pipeline resizes to 1024 anyway, but heavy
            # JPEG artefacts do survive downsampling and show up as patch noise.
            cv2.imwrite(img_path, frame_bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            with open(os.path.join(out_dir, base + ".json"), "w", encoding="utf-8") as fh:
                json.dump({"file": base + ".jpg", "session": session,
                           "timestamp": stamp, "locked": locked, "actual": actual,
                           "sharpness": round(sharp, 1), "rejected": reasons},
                          fh, indent=2)

            counter += 1
            last_shot = time.time()
            if reasons:
                print(f"  [REJECTED] {base}.jpg -> _rejected/")
                for r in reasons:
                    print(f"      {r}")
            else:
                good += 1
                print(f"  saved {base}.jpg  (Lux {lux:.1f}, sharpness {sharp:.0f})")

    finally:
        picam.stop()
        picam.close()
        cv2.destroyAllWindows()
        print(f"\n结束。{session} 合格 {good} 张，位于 {save_dir}/"
              f"（被拒 {counter - good} 张在 _rejected/）")
        if good < 25:
            print(f"[!] 只有 {good} 张。当前 margin 很薄（missingcom 仅 +0.002），"
                  f"参考集建议 >= 25 张正常板。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preview", action="store_true",
                   help="live view to set camera height and focus; saves nothing")
    g.add_argument("--calibrate", action="store_true",
                   help="run AE/AWB once, print and save the converged settings")
    g.add_argument("--session", type=str,
                   help="capture with locked settings into dataset/<session>/")
    ap.add_argument("--max-gain", type=float, default=MAX_GAIN_DEFAULT,
                    help="with --calibrate: cap the locked gain, lengthening the "
                         "exposure instead (default %(default)s)")
    args = ap.parse_args()

    if args.preview:
        preview_mode()
    elif args.calibrate:
        calibrate(args.max_gain)
    else:
        capture(args.session)
