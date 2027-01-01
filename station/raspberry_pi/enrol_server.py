#!/usr/bin/env python3
"""Enrol a NEW product from a handful of photos over HTTP, then test it - the web face of
rebuild_bank.py.

    cd ~/yolo_project
    python3 Raspi/enrol_server.py --export pi_export_wrn_L5 --web web

Run it with station.py STOPPED: one camera, one process (the same rule the station already
lives by). It serves the dashboard itself, so the Enrol page and this API are same-origin and
no CORS or second port is involved.

The five reference photos come from either source, mixed freely:
  - the station camera, through capture_profile.json's LOCKED exposure/gain, which is the
    same path capture_dataset.py and station.py use, saved at the same JPEG quality
  - an upload, for photos already taken on this rig

It then shells out to the two tools that already do the work, and reimplements none of it:

    rebuild_bank.py --relist --new-template --gate
        builds the bank and the new template, sets the A3 thresholds, and runs the 2026-09-17
        rule over the five photos: all of them register onto the template and onto each other
        -> positional matching; any of that fails -> global matching, and the export records
        which it chose and on what evidence.
    inference_onnx.py --image --csv
        scores the test photo against the new export.

This process never loads a backbone of its own, so the only backbone running at any moment is
the subprocess it started. That matters on the Hailo build, where the device takes one user at
a time, and it is why build and test are subprocesses rather than an in-process Model.

WHAT THIS CANNOT DO, and must not be sold as doing. The method is positional: every photo is
SIFT-registered onto a pinned template and compared patch-for-patch at the same location. Five
photos of a board held at different angles, or under a different light, do not describe one
product - they describe five. rebuild_bank's own guards catch the worst of it (too few SIFT
keypoints in the new template, a board that will not separate from the mat) and an unregisterable
test photo comes back INVALID rather than OK/NG, so the failure is visible rather than silent.
But a bank built from casual photos is a demonstration, not a validated detector: five samples
give five leave-one-out points to set A3 from, and the shipped numbers come from the controlled
captures, not from here.
"""
import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http import server
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# capture_dataset imports picamera2 at module scope, so importing it here would make the whole
# server refuse to start wherever there is no camera stack - including the case this feature
# most needs to survive, an operator who only wants to UPLOAD photos. Import it on the first
# capture instead, and let that one request carry the error.
_CD = None


def _cd():
    global _CD
    if _CD is None:
        try:
            import capture_dataset
        except Exception as e:
            raise RuntimeError(
                "the camera stack is not available here (%s: %s). Uploading reference photos "
                "still works; only live capture needs it." % (type(e).__name__, e))
        _CD = capture_dataset
    return _CD

JPEG_QUALITY = 95                                  # what capture_dataset.py and station.py write
THUMB_PX = 420
MAX_UPLOAD = 40 * 1024 * 1024                      # a 3280x2464 JPEG is ~3 MB; 40 is generous


# ======================================================================
#  the camera, opened only when a capture is actually asked for
# ======================================================================
class Camera:
    """The station's capture path, minus the station. Locked controls, full-res main stream."""

    def __init__(self):
        self.lock = threading.Lock()
        self.picam = None
        self.lores_fmt = None
        self.locked = {}
        self.ref_lux = None
        self.tol = 0.10                            # replaced by capture_dataset's on open()

    def open(self):
        if self.picam is not None:
            return
        cd = _cd()
        self.tol = cd.LUX_TOLERANCE
        if not os.path.exists(cd.PROFILE_PATH):
            raise RuntimeError(
                f"{cd.PROFILE_PATH} not found. The references have to be taken with the same "
                f"locked exposure the detector was calibrated at - run capture_dataset.py "
                f"--calibrate first, or upload photos instead.")
        profile = json.load(open(cd.PROFILE_PATH, encoding="utf-8"))
        self.locked = profile.get("controls", {})
        self.ref_lux = profile.get("lux_locked") or profile.get("lux")
        picam, lores_fmt = cd.build_camera()
        picam.start()
        cd.apply_controls(picam, cd.locked_controls(picam, self.locked,
                                                    profile.get("isp", cd.NEUTRAL_ISP)))
        self.picam, self.lores_fmt = picam, lores_fmt
        time.sleep(1.0)                            # let the locked controls take effect

    def close(self):
        with self.lock:
            if self.picam is not None:
                try:
                    self.picam.stop()
                    self.picam.close()
                except Exception:
                    pass
                self.picam = None

    def preview(self):
        with self.lock:
            self.open()
            return _cd().grab_preview(self.picam, self.lores_fmt)

    def shoot(self, path):
        """One full-resolution photo at the locked settings, saved exactly as the station saves."""
        with self.lock:
            self.open()
            time.sleep(_cd().CAPTURE_SETTLE_S)     # let shake from placing the board die out
            md = self.picam.capture_metadata()
            frame = self.picam.capture_array("main")[:, :, :3]
        cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        lux = md.get("Lux")
        warn = None
        if self.ref_lux and lux and abs(lux - self.ref_lux) / self.ref_lux > self.tol:
            warn = (f"Lux {lux:.1f} is more than {self.tol * 100:.0f}% off the calibrated "
                    f"{self.ref_lux:.1f}. The light has moved since the profile was made.")
        return {"lux": lux, "exposure_us": md.get("ExposureTime"),
                "gain": md.get("AnalogueGain"), "warn": warn}


class Shutter:
    """A physical push-button that takes one reference photo, so the operator's hands stay on the
    board instead of on a mouse.

    There is deliberately NO default pin. On this build BCM 17/27/22 drive the PLC (station.py),
    5/6/13 the traffic light and 19 the buzzer (indicator.py DEFAULTS), and 2/3 are the OLED's
    I2C - a guessed default would fight one of them the first time it is used. Run `pinout` on the
    Pi and pass a free pin; if indicator.py's pins were changed in the config, check there too.

    The button is wired to ground and the internal pull-up holds the line high, so a press is a
    falling edge and no external resistor is needed. Presses while a photo is still being taken,
    or once five are in, are ignored rather than queued: a bounce must not cost a reference.
    """

    # free on this build; `pinout` is the truth. SPI0 (7-11), UART (14, 15) and I2C (2, 3) are
    # left out even though they are free when the interface is off, because turning one on later
    # would take the button away with no warning.
    TAKEN_BCM = {17: "PLC OK", 27: "PLC NG", 22: "PLC trigger", 5: "light green", 6: "light yellow",
                 13: "light red", 19: "buzzer", 2: "OLED SDA", 3: "OLED SCL"}
    FREE_BCM = (4, 12, 16, 20, 21, 23, 24, 25, 26)

    def __init__(self, pin, sess, cam, limit):
        self.pin, self.sess, self.cam, self.limit = int(pin), sess, cam, limit
        self.busy = threading.Lock()
        self.last = 0.0
        from gpiozero import Button                       # only imported when a pin was asked for
        self.button = Button(self.pin, pull_up=True, bounce_time=0.08)
        self.button.when_pressed = self._pressed

    def _pressed(self):
        now = time.time()
        if now - self.last < 0.6 or not self.busy.acquire(blocking=False):
            return                                        # still working on the previous press
        self.last = now
        try:
            if self.sess.stage != "collect":
                self.sess.say("[shutter] ignored - the bank is already building or built")
                return
            if len(self.sess.ref_files()) >= self.limit:
                self.sess.say("[shutter] ignored - %d reference photos is the set" % self.limit)
                return
            base, meta = self.sess.add_capture(self.cam)
            self.sess.say("[shutter] captured %s%s" % (base, (" - " + meta["warn"])
                                                       if meta.get("warn") else ""))
        except Exception as e:
            self.sess.say("[shutter] capture failed: %s: %s" % (type(e).__name__, e))
        finally:
            self.busy.release()

    def close(self):
        try:
            self.button.close()
        except Exception:
            pass


# ======================================================================
#  one enrolment session
# ======================================================================
class Session:
    """collect -> building -> ready -> tested. One at a time; a reset throws the work away."""

    def __init__(self, work, base_export, out_prefix, threads, router=None):
        self.work = work
        self.base_export = base_export
        self.out_prefix = out_prefix
        self.threads = threads
        # When the station is routing, the bank must be BUILT from the same detector box the
        # station injects at inference, and the test photo scored from it too - a different box
        # crops a different board, worth 24-43 grey levels of warp (see router.attach).
        self.router = router
        self.lock = threading.Lock()
        self.reset()

    # -------------------------------------------------- state
    def reset(self):
        with self.lock:
            self.stage = "collect"
            self.log = []
            self.export = None
            self.gate = None
            self.build_ms = None
            self.result = None
            self.profile = None                 # a calibration for THIS product, if one was made
            self.results = []                   # every photo of the last batch, in order
            self.sel = 0                        # which of them the page is showing
            self.error = None
            self.product = ""
            if os.path.isdir(self.work):
                shutil.rmtree(self.work, ignore_errors=True)
            os.makedirs(self.refs_dir, exist_ok=True)
            os.makedirs(self.test_dir, exist_ok=True)
            os.makedirs(self.test_in, exist_ok=True)

    @property
    def refs_dir(self):
        return os.path.join(self.work, "refs")

    @property
    def test_dir(self):
        return os.path.join(self.work, "test")

    @property
    def test_in(self):
        """Test photos only, so --dir sees them and not result.csv or heat/."""
        return os.path.join(self.test_dir, "in")

    def test_files(self):
        if not os.path.isdir(self.test_in):
            return []
        return [os.path.join(self.test_in, f) for f in sorted(os.listdir(self.test_in))
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    def test_slot(self, name):
        """A path for the next test photo. The NNN prefix keeps the order they were picked in:
        list_images sorts, so without it the operator's order would be lost."""
        os.makedirs(self.test_in, exist_ok=True)
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in os.path.basename(name))
        stem = os.path.splitext(safe)[0][:40] or "photo"
        return os.path.join(self.test_in, "%03d_%s.jpg" % (len(self.test_files()), stem))

    def clear_tests(self):
        shutil.rmtree(self.test_in, ignore_errors=True)
        os.makedirs(self.test_in, exist_ok=True)
        with self.lock:
            self.results, self.sel, self.result = [], 0, None

    def ref_files(self):
        """Sorted, because rebuild_bank takes the FIRST by name as the new template."""
        if not os.path.isdir(self.refs_dir):
            return []
        return sorted(f for f in os.listdir(self.refs_dir) if f.lower().endswith((".jpg", ".png")))

    def say(self, line):
        with self.lock:
            self.log.append(line.rstrip())
            if len(self.log) > 400:
                del self.log[:-400]

    def snapshot(self):
        refs = self.ref_files()
        with self.lock:
            return {"stage": self.stage, "product": self.product, "n": len(refs),
                    "refs": [{"i": i, "file": f, "meta": self._meta(f)} for i, f in enumerate(refs)],
                    "log": list(self.log), "export": self.export,
                    "gate": self.gate, "build_ms": self.build_ms,
                    "result": self.result, "error": self.error,
                    # the page draws a table from this and asks for one photo's detail with
                    # /test/select, so the heavy per-patch rows never cross the wire N times
                    "results": [{"i": i, "file": r.get("file") or "",
                                 "verdict": r.get("verdict"), "score": r.get("score"),
                                 "worst_mode": r.get("worst_mode") or "",
                                 "reason": r.get("reason") or ""}
                                for i, r in enumerate(self.results)],
                    "sel": self.sel, "n_test": len(self.test_files()),
                    "profile": None if self.profile is None else {
                        "created": self.profile.get("created"),
                        "exposure_us": self.profile["controls"].get("ExposureTime"),
                        "gain": self.profile["controls"].get("AnalogueGain"),
                        "lux": self.profile["diagnostics"].get("lux_locked"),
                        "mean_gray": self.profile["diagnostics"].get("mean_gray"),
                        "focus": self.profile["diagnostics"].get("focus_score"),
                        "warnings": _profile_warnings(self.profile)},
                    "base_export": self.base_export}

    def _meta(self, fn):
        p = os.path.join(self.refs_dir, os.path.splitext(fn)[0] + ".json")
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            return {}

    # -------------------------------------------------- adding references
    def _next_name(self, suffix):
        # zero-padded so the sort order is the order they were added, and so the FIRST one
        # really is the anchor the user added first
        return "ref_%02d%s" % (len(self.ref_files()), suffix)

    def add_bytes(self, data, filename):
        if self.stage != "collect":
            raise RuntimeError("the bank is already built - reset to start a new enrolment")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"{filename} is not an image this build of OpenCV can read")
        base = self._next_name(".jpg")
        cv2.imwrite(os.path.join(self.refs_dir, base),
                    img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        self._write_meta(base, {"source": "upload", "original": filename,
                                "size": [img.shape[1], img.shape[0]]})
        return base

    def add_capture(self, cam):
        if self.stage != "collect":
            raise RuntimeError("the bank is already built - reset to start a new enrolment")
        base = self._next_name(".jpg")
        meta = cam.shoot(os.path.join(self.refs_dir, base))
        meta["source"] = "camera"
        self._write_meta(base, meta)
        return base, meta

    def _write_meta(self, base, meta):
        with open(os.path.join(self.refs_dir, os.path.splitext(base)[0] + ".json"),
                  "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)

    def remove(self, i):
        if self.stage != "collect":
            raise RuntimeError("the bank is already built - reset to start a new enrolment")
        files = self.ref_files()
        if not 0 <= i < len(files):
            raise RuntimeError("no reference %d" % i)
        stem = os.path.splitext(files[i])[0]
        for ext in (".jpg", ".png", ".json"):
            p = os.path.join(self.refs_dir, stem + ext)
            if os.path.exists(p):
                os.remove(p)
        # renumber, so the first file by name stays the first one added
        for n, f in enumerate(self.ref_files()):
            old, new = os.path.splitext(f)[0], "ref_%02d" % n
            if old != new:
                for ext in (".jpg", ".png", ".json"):
                    a = os.path.join(self.refs_dir, old + ext)
                    if os.path.exists(a):
                        os.rename(a, os.path.join(self.refs_dir, new + ext))


# ======================================================================
#  the two subprocesses
# ======================================================================
def _run(cmd, cwd, on_line):
    on_line("$ " + " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, errors="replace")
    for line in p.stdout:
        on_line(line)
    return p.wait()


def subprocess_runner(cwd):
    """The default: each tool in its own interpreter, so only one backbone exists at a time.

    Correct when enrol_server owns the machine. Inside station.py it is wrong - the station
    already holds the Hailo VDevice, and a second process cannot have it - so station.py
    passes a runner that calls the tools in this process instead, where shared_vdevice()
    hands both of them the same chip.
    """
    def run(script, argv, say):
        return _run([sys.executable, os.path.join("Raspi", script)] + argv, cwd, say)
    return run


def calib_worker(sess, host):
    """Measure a camera profile for the product being enrolled.

    Nothing is written here. The profile is held on the session until a build names an export
    to put it in: a profile that describes no bank is worse than none at all.
    """
    try:
        prof = host.calibrate(sess.say)
    except Exception as e:
        import capture_dataset as cd
        with sess.lock:
            sess.stage = "collect"
            sess.error = (str(e) if isinstance(e, (cd.CalibrationError, RuntimeError))
                          else "calibration failed: %s: %s" % (type(e).__name__, e))
        return
    c, d = prof["controls"], prof["diagnostics"]
    sess.say("locked: %s us, gain %.2f, Lux %.1f, mean gray %.1f, focus %.0f"
             % (c["ExposureTime"], c["AnalogueGain"], d["lux_locked"],
                d["mean_gray"], d["focus_score"]))
    import capture_dataset as cd
    for w in cd.profile_warnings(prof):
        sess.say("[!] " + w)
    with sess.lock:
        sess.profile, sess.stage, sess.error = prof, "collect", None


def build_worker(sess, cwd, runner=None):
    refs = sess.ref_files()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = "%s_%s" % (sess.out_prefix, stamp)
    argv = ["--export", sess.base_export, "--refs", sess.refs_dir,
            "--relist", "--new-template", "--n-refs", str(len(refs)), "--out", out,
            # An unknown product is exactly the case the position-vs-global rule exists for: the
            # shipped export's modes were chosen for the board it was built from, not for this one.
            "--gate"]
    if sess.router:
        argv += ["--router", sess.router]
    if sess.threads:
        argv += ["--threads", str(sess.threads)]
    run = runner or subprocess_runner(cwd)
    t0 = time.perf_counter()
    try:
        rc = run("rebuild_bank.py", argv, sess.say)
    except Exception as e:
        with sess.lock:
            sess.stage, sess.error = "collect", "could not start rebuild_bank.py: %s" % e
        return
    wall = (time.perf_counter() - t0) * 1000
    gate = None
    # Only when the build actually produced an export. A failed build writes no config, and
    # reading it anyway appended a FileNotFoundError note under the real error message, which
    # is the line the operator needs to read.
    try:
        if rc != 0:
            raise StopIteration
        with open(os.path.join(cwd, out, "pi_config.json"), encoding="utf-8") as fh:
            built = json.load(fh)
        gate = built.get("gate")
        if gate is not None:
            gate = dict(gate)
            # the subprocess measured its own phases; the wall clock is what the operator waited,
            # and the difference is model load, the photos being decoded and writing the export
            gate["wall_ms"] = round(wall, 1)
            gate["modes"] = list((built.get("scoring") or {}).get("modes") or [])
            gate["thresholds"] = (built.get("scoring") or {}).get("thresholds") or {}
    except StopIteration:
        pass                                     # the build failed; its own message says why
    except Exception as e:                       # a missing or unreadable config is not fatal here
        sess.say("[note] could not read the gate decision back: %s: %s" % (type(e).__name__, e))
    # The light this bank was built under belongs WITH the bank: station.py reads
    # <export>/capture_profile.json before the shared one, so the product already deployed
    # keeps its own exposure whatever was done here. Outside the lock below - say() takes
    # that same lock, and it is not reentrant.
    if rc == 0 and sess.profile is not None and os.path.isdir(os.path.join(cwd, out)):
        try:
            import capture_dataset as cd
            with open(os.path.join(cwd, out, cd.PROFILE_NAME), "w", encoding="utf-8") as fh:
                json.dump(sess.profile, fh, indent=2)
            sess.say("camera profile written to %s/%s" % (out, cd.PROFILE_NAME))
        except Exception as e:
            sess.say("[!] the bank was built but its camera profile could not be saved "
                     "(%s: %s) - it will fall back to the shared profile"
                     % (type(e).__name__, e))

    with sess.lock:
        sess.build_ms = round(wall, 1)
        sess.gate = gate
        if rc == 0 and os.path.isdir(os.path.join(cwd, out)):
            sess.stage, sess.export, sess.error = "ready", out, None
        else:
            # rebuild_bank refuses references it cannot register; that is the guard working,
            # so hand the operator its own words rather than a generic failure
            sess.stage = "collect"
            sess.error = ("rebuild_bank.py exited %d - the references were not accepted. "
                          "Its output is in the log below." % rc)


def test_worker(sess, cwd, images, runner=None):
    """Score one photo, or a whole batch in a single run.

    A batch goes through --dir so the backbone is loaded ONCE for the set instead of once per
    photo; on the CPU DINOv3 export that load is most of the wait. One photo keeps --image,
    the path this has always taken, so nothing changes for the single-photo button.
    """
    images = [images] if isinstance(images, str) else list(images)
    out_csv = os.path.join(sess.test_dir, "result.csv")
    heat_dir = os.path.join(sess.test_dir, "heat")
    shutil.rmtree(heat_dir, ignore_errors=True)
    os.makedirs(heat_dir, exist_ok=True)
    argv = ["--export", sess.export]
    argv += (["--image", images[0]] if len(images) == 1
             else ["--dir", os.path.dirname(images[0])])
    argv += ["--csv", out_csv, "--heatmap-dir", heat_dir, "--heatmap-all"]
    if sess.router:
        argv += ["--router", sess.router]
    if sess.threads:
        argv += ["--threads", str(sess.threads)]
    run = runner or subprocess_runner(cwd)
    try:
        rc = run("inference_onnx.py", argv, sess.say)
    except Exception as e:
        with sess.lock:
            sess.stage, sess.error = "ready", "could not start inference_onnx.py: %s" % e
        return
    rows = _read_rows(out_csv)
    with sess.lock:
        if rc != 0 or not rows:
            sess.stage = "ready"
            sess.error = "inference_onnx.py exited %d with no result row" % rc
            return
        by_name = {os.path.basename(q): q for q in images}
        sess.results = [_result_of(r, by_name, heat_dir) for r in rows]
        sess.sel, sess.result = 0, sess.results[0]
        sess.stage, sess.error = "tested", None


def _literal_dict(v):
    """{'R1': 1.4472, ...} as written by csv.DictWriter from inspect()'s per_mode dict."""
    import ast
    if not v:
        return {}
    try:
        d = ast.literal_eval(v)
        return {str(k): float(x) for k, x in d.items()} if isinstance(d, dict) else {}
    except (ValueError, SyntaxError, TypeError):
        return {}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _profile_warnings(prof):
    """capture_dataset owns what counts as a bad calibration; off the Pi there is none."""
    try:
        import capture_dataset as cd
        return cd.profile_warnings(prof)
    except Exception:
        return []


def _read_rows(path):
    """Every row of the result CSV, in the order inference_onnx.py wrote them."""
    import csv
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def _result_of(row, by_name, heat_dir):
    """One CSV row as the dict the page renders.

    inference_onnx.py names its overlay "<verdict>_<photo file name>" and writes one only for
    a photo it could measure, so an INVALID board simply has no heatmap and the page hides it.
    """
    name = row.get("file") or ""
    verdict = row.get("verdict") or ""
    heat = os.path.join(heat_dir, verdict.lower() + "_" + name)
    return {"verdict": verdict, "score": _num(row.get("score")),
            # inspect() puts per_mode in the row as a dict, so the CSV holds its repr, not
            # one column per mode. Read it back as a literal; never eval it.
            "per_mode": _literal_dict(row.get("per_mode")),
            "worst_mode": row.get("worst_mode") or "",
            "reason": row.get("reason") or "", "inliers": _num(row.get("inliers")),
            "file": name, "image": by_name.get(name),
            "heat": heat if os.path.exists(heat) else None, "row": row}


def _read_one_row(path):
    import csv
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                return row
    except Exception:
        return None
    return None


# ======================================================================
#  HTTP
# ======================================================================
def _jpeg(img, longest=THUMB_PX, quality=86):
    h, w = img.shape[:2]
    if max(h, w) > longest:
        s = longest / float(max(h, w))
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


class _Handler(server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fyp-enrol"
    sess = None                                    # injected below
    cam = None
    webroot = None
    cwd = None
    host = None
    # host, when set, is the inspection station sharing this process. It must provide:
    #   enrol_on()                  -> bool, is the station held for enrolment right now
    #   set_enrol(on)               -> bool, enter or leave; the state actually reached
    #   status()                    -> dict shown to the operator
    #   runner(script, argv, say)   -> int, run a tool inside this process
    # Left None (enrol_server standalone) there is no station to hold, so the mode endpoints
    # say so and the build runs as a subprocess exactly as before.

    def log_message(self, *a):
        pass

    # -------------------------------------------------- helpers
    def _send(self, code, body=b"", ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _fail(self, msg, code=400):
        self._json({"ok": False, "error": str(msg)}, code)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise RuntimeError("upload is larger than %d MB" % (MAX_UPLOAD // (1024 * 1024)))
        return self.rfile.read(n) if n else b""

    # -------------------------------------------------- routing
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/enrol/state":
                st = self.sess.snapshot()
                st["station"] = None if self.host is None else self.host.status()
                return self._json(st)
            if u.path == "/api/enrol/preview.jpg":
                return self._image(self.cam.preview())
            if u.path == "/api/enrol/ref.jpg":
                i = int((q.get("i") or ["0"])[0])
                files = self.sess.ref_files()
                if not 0 <= i < len(files):
                    return self._fail("no reference %d" % i, 404)
                return self._image(cv2.imread(os.path.join(self.sess.refs_dir, files[i])))
            if u.path == "/api/enrol/test.jpg":
                r = self.sess.result or {}
                which = (q.get("which") or ["heat"])[0]
                p = r.get("heat") if which == "heat" else r.get("image")
                if not p or not os.path.exists(p):
                    return self._fail("no %s image yet" % which, 404)
                return self._image(cv2.imread(p), longest=768)
            return self._static(u.path)
        except Exception as e:
            return self._fail(e, 500)

    def _start_test(self, s, paths):
        """Hand a batch to the worker. The page polls /state for the result."""
        with s.lock:
            s.stage, s.log, s.error = "testing", [], None
            s.result, s.results, s.sel = None, [], 0
        threading.Thread(target=test_worker, daemon=True,
                         args=(s, self.cwd, paths),
                         kwargs={"runner": None if self.host is None
                                          else self.host.runner}).start()
        return self._json({"ok": True, "state": s.snapshot()})

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/enrol/mode":
                self._body()
                if self.host is None:
                    return self._fail("no inspection station in this process - nothing to hold. "
                                      "This is enrol_server.py on its own.", 409)
                want = (q.get("on") or ["1"])[0].lower() not in ("0", "false", "no", "off")
                on = self.host.set_enrol(want)
                return self._json({"ok": True, "enrol": on, "station": self.host.status(),
                                   "state": self.sess.snapshot()})

            if u.path == "/api/enrol/reset":
                self._body()
                self.sess.reset()
                return self._json({"ok": True, "state": self.sess.snapshot()})

            if u.path == "/api/enrol/upload":
                data = self._body()
                name = (q.get("name") or ["upload.jpg"])[0]
                base = self.sess.add_bytes(data, os.path.basename(name))
                return self._json({"ok": True, "file": base, "state": self.sess.snapshot()})

            if u.path == "/api/enrol/capture":
                self._body()
                base, meta = self.sess.add_capture(self.cam)
                return self._json({"ok": True, "file": base, "meta": meta,
                                   "state": self.sess.snapshot()})

            if u.path == "/api/enrol/delete":
                self._body()
                self.sess.remove(int((q.get("i") or ["-1"])[0]))
                return self._json({"ok": True, "state": self.sess.snapshot()})

            if u.path == "/api/enrol/calibrate":
                s = self.sess
                self._body()
                if self.host is None:
                    return self._fail("calibrating needs the station's camera: start it with "
                                      "--enrol, or calibrate on the command line with "
                                      "capture_dataset.py --calibrate", 409)
                if not self.host.enrol_on():
                    return self._fail("the station is still inspecting. Switch it to enrolment "
                                      "mode first - calibrating changes the exposure it is "
                                      "running at.", 409)
                if s.stage not in ("collect", "ready", "tested"):
                    return self._fail("wait for the current step to finish")
                with s.lock:
                    s.stage, s.log, s.error = "calibrating", [], None
                threading.Thread(target=calib_worker, daemon=True,
                                 args=(s, self.host)).start()
                return self._json({"ok": True, "state": s.snapshot()})

            if u.path == "/api/enrol/build":
                self._body()
                s = self.sess
                if s.stage != "collect":
                    return self._fail("already built - reset first")
                if len(s.ref_files()) < 2:
                    return self._fail("a bank needs at least 2 references to have a "
                                      "leave-one-out threshold at all")
                # Never while boards are still being judged. A build takes the camera and the
                # backbone for ~30 s, during which the PLC would get no verdicts at all - that
                # has to be something the operator chose, not something a stray click did.
                if self.host is not None and not self.host.enrol_on():
                    return self._fail("the station is still inspecting. Switch it to enrolment "
                                      "mode first - building stops verdicts reaching the PLC.", 409)
                with s.lock:
                    s.stage, s.log, s.error = "building", [], None
                    s.product = (q.get("name") or [""])[0][:60]
                threading.Thread(target=build_worker, daemon=True,
                                 args=(s, self.cwd),
                                 kwargs={"runner": None if self.host is None
                                                  else self.host.runner}).start()
                return self._json({"ok": True, "state": s.snapshot()})

            if u.path in ("/api/enrol/test/upload", "/api/enrol/test/capture",
                          "/api/enrol/test/add", "/api/enrol/test/run",
                          "/api/enrol/test/select"):
                s = self.sess
                if s.stage not in ("ready", "tested"):
                    return self._fail("build a bank first")

                if u.path.endswith("/select"):
                    self._body()                    # a table row was clicked: nothing is rescored
                    i = int((q.get("i") or ["0"])[0])
                    with s.lock:
                        if not 0 <= i < len(s.results):
                            return self._fail("there is no result %d" % i)
                        s.sel, s.result = i, s.results[i]
                    return self._json({"ok": True, "state": s.snapshot()})

                if u.path.endswith("/run"):
                    self._body()
                    paths = s.test_files()
                    if not paths:
                        return self._fail("no test photos were uploaded")
                    return self._start_test(s, paths)

                # "add" keeps the photos already collected - that is what makes a batch;
                # the first photo of a new batch passes fresh=1 to start from an empty set.
                # "upload" and "capture" are the one-photo buttons, so they always replace it.
                if not u.path.endswith("/add") or (q.get("fresh") or ["0"])[0] == "1":
                    s.clear_tests()
                if u.path.endswith("/capture"):
                    self._body()
                    path = s.test_slot("capture.jpg")
                    self.cam.shoot(path)
                else:
                    data = self._body()
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        return self._fail("not an image this build of OpenCV can read")
                    path = s.test_slot((q.get("name") or ["test.jpg"])[0])
                    cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if u.path.endswith("/add"):
                    return self._json({"ok": True, "file": os.path.basename(path),
                                       "state": s.snapshot()})
                return self._start_test(s, [path])

            return self._fail("no such endpoint: " + u.path, 404)
        except Exception as e:
            return self._fail(e, 400)

    # -------------------------------------------------- static dashboard
    def _image(self, img, longest=THUMB_PX):
        if img is None:
            return self._fail("no image", 404)
        body = _jpeg(img, longest)
        if body is None:
            return self._fail("could not encode", 500)
        return self._send(200, body, "image/jpeg")

    def _static(self, path):
        if path in ("", "/"):
            path = "/dashboard_v2.html"
        # the web root is the only thing served; a path cannot climb out of it
        rel = os.path.normpath(path.lstrip("/")).replace("\\", "/")
        if rel.startswith("..") or os.path.isabs(rel):
            return self._fail("no", 403)
        full = os.path.join(self.webroot, rel)
        if not os.path.isfile(full):
            return self._fail("not found: " + path, 404)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        with open(full, "rb") as fh:
            body = fh.read()
        return self._send(200, body, ctype)


def mount(sess, cam, webroot, cwd, host=None):
    """Point the request handler at one session, camera and web folder.

    The handler keeps these on the class because BaseHTTPRequestHandler is instantiated per
    request; there is one enrolment at a time either way, standalone or inside the station.
    """
    _Handler.sess, _Handler.cam = sess, cam
    _Handler.webroot, _Handler.cwd, _Handler.host = os.path.abspath(webroot), cwd, host
    return _Handler


class _Server(ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True,
                    help="an existing export, read for the model, the graph and the scoring "
                         "settings the new product inherits (its bank and template are replaced)")
    ap.add_argument("--web", default="web", help="folder holding dashboard_v2.html and lib/")
    ap.add_argument("--work", default="enrol_work", help="where the uploaded photos live")
    ap.add_argument("--out-prefix", default="pi_export_web",
                    help="new exports are named <prefix>_<timestamp>")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--threads", type=int, default=0, help="passed to both subprocesses")
    ap.add_argument("--router", help="router.json: build AND test with the two-class router's "
                                     "board box, which is what a routed station injects at "
                                     "inference. Required if the new export will run under "
                                     "station.py --router - a bank built from one detector's "
                                     "box is a bank of a differently cropped board.")
    ap.add_argument("--shutter-pin", type=int,
                    help="BCM pin of a push-button to ground that takes one reference photo. No "
                         "default on purpose: 17/27/22 are the PLC, 5/6/13 the traffic light and "
                         "2/3 the OLED. Run `pinout` on the Pi and pick a free one, e.g. "
                         + ", ".join(str(x) for x in Shutter.FREE_BCM) + ".")
    ap.add_argument("--n-refs", type=int, default=5,
                    help="how many reference photos the shutter button will take before it stops")
    a = ap.parse_args()
    if a.shutter_pin is not None and a.shutter_pin in Shutter.TAKEN_BCM:
        sys.exit("BCM %d is the %s on this build. Run `pinout` and pick a free pin, e.g. %s."
                 % (a.shutter_pin, Shutter.TAKEN_BCM[a.shutter_pin],
                    ", ".join(str(x) for x in Shutter.FREE_BCM)))

    cwd = os.getcwd()
    if not os.path.isdir(a.export):
        sys.exit(f"--export {a.export} not found. Run this from the project folder "
                 f"(~/yolo_project), the same place you run station.py from.")
    if not os.path.isfile(os.path.join(a.web, "dashboard_v2.html")):
        sys.exit(f"{a.web}/dashboard_v2.html not found - point --web at the folder holding it.")

    mount(Session(os.path.join(cwd, a.work), a.export, a.out_prefix, a.threads, router=a.router),
          Camera(), a.web, cwd, host=None)

    shutter = None
    if a.shutter_pin is not None:
        try:
            shutter = Shutter(a.shutter_pin, _Handler.sess, _Handler.cam, a.n_refs)
            print(f"[enrol] shutter button on BCM {a.shutter_pin} (press to ground) "
                  f"- one photo per press, up to {a.n_refs}")
        except Exception as e:
            sys.exit(f"could not claim BCM {a.shutter_pin} for the shutter button "
                     f"({type(e).__name__}: {e}). Is station.py still running?")

    srv = _Server(("", a.port), _Handler)
    print(f"[enrol] serving {a.web}/ and the enrolment API on http://0.0.0.0:{a.port}")
    print(f"[enrol] new product inherits the model and scoring of {a.export}")
    print("[enrol] station.py must be STOPPED - one camera, one process")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[enrol] stopping")
    finally:
        if shutter is not None:
            shutter.close()
        _Handler.cam.close()
        srv.server_close()


if __name__ == "__main__":
    main()
