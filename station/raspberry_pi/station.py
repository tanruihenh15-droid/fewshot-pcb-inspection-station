#!/usr/bin/env python3
"""station.py - the live inspection station around inference_onnx.Model.

inference_onnx.py is the validated detector and is imported UNCHANGED. Every threshold,
gate and score comes from it and from pi_config.json. This file only adds what a
station needs around the detector:

    camera, locked capture settings --> still saved as JPEG q95 --> Model.inspect()
      |                                                                   |
      +--> live view on :8090 with the YOLO box       dashboard  <-- MQTT-+
                                                      PLC        <-- GPIO-+

Why every still goes through a JPEG file: each reference and each validation image was
captured by capture_dataset.py, written as JPEG quality 95 and read back with
cv2.imread. Inspecting the same kind of file keeps the live input identical to what was
validated, instead of a raw array the detector has never been measured on, and it
archives every board for free.

    python3 station.py                  live; ENTER inspects, q quits (works over SSH)
    python3 station.py --gpio           live; the trigger input on BCM 22 inspects
    python3 station.py --dir FOLDER     replay saved photos through the same path, no camera
    python3 station.py --image FILE
    add --indicator to any of these for the traffic light + OLED (indicator.py)
    add --plc-out to drive the OK/NG relays without the BCM 22 trigger (ENTER / --auto / --dir)

Optional block in pi_config.json (every key has a default):

    "dashboard": {"broker_host": "localhost", "topic_prefix": "inspection",
                  "snapshot_px": 768, "snapshot_quality": 90, "live_quality": 85,
                  "severity_bands": [0.15, 0.35],
                  "live_port": 8090, "live_fps": 10, "live_label": "Custom Board_1"}
"""
import argparse
import json
import os
import select
import sys
import threading
import time
import warnings

import cv2
import numpy as np
from urllib.parse import urlparse

try:
    from inference_onnx import Model
except ImportError as e:
    sys.exit(f"cannot import inference_onnx.Model ({e}). station.py must sit next to the "
             f"2026-09-21 inference_onnx.py.")
if not hasattr(Model, "window_scores"):
    sys.exit("the inference_onnx.py in this folder is an OLD version (no position windows). "
             "Copy the 2026-09-21 one here, named exactly inference_onnx.py.")

try:
    import mqtt_publisher as mqttpub
except Exception:
    mqttpub = None
try:
    import mjpeg_server as mjpeg
except Exception:
    mjpeg = None
try:
    from indicator import Indicator
except Exception:
    Indicator = None


class _NoIndicator:
    """Stands in when --indicator is off, so the call sites need no if."""
    def boot(self): pass
    def ready(self): pass
    def busy(self): pass
    def enrol(self, label=None): pass
    def result(self, res): pass
    def close(self): pass


IND = _NoIndicator()                          # traffic light + OLED, set in main() by --indicator

PIN_OK, PIN_NG, PIN_TRIGGER = 17, 27, 22      # BCM numbering, unchanged from the first station
NG_PULSE_S = 0.25                             # pneumatic reject dwell
DIR_HOLD_S = 2.0                              # --dir replay: keep each verdict on the relays this long
JPEG_QUALITY = 95                             # what capture_dataset.py writes


# ---------------------------------------------------------------- the detector, observed
class StationModel(Model):
    """inference_onnx.Model with the pictures it makes along the way kept.

    Nothing is recomputed and no value is altered: each override calls the original and
    stores what it returned, so the dashboard can show the frame that was actually judged
    at no extra cost. (inference_onnx's own --heatmap-dir re-runs framing and registration
    to get that frame back, about 1.6 s per board on the Pi.)
    """
    last_frame = None
    last_warped = None

    def canonical(self, bgr):
        out = super().canonical(bgr)
        self.last_frame = out[0]
        # On a global export inspect() scores the frame as it is and never calls register(), so
        # the override below never fires and last_warped would stay None - no heatmap on the
        # dashboard. The frame IS the judged image there, so seed it here.
        self.last_warped = None if self.reg.get("required", True) else out[0]
        return out

    def register(self, frame_bgr):
        out = super().register(frame_bgr)
        self.last_warped = out[0]
        return out


def render_heatmap(size, warped, d):
    """The same overlay inference_onnx --heatmap-dir writes, so the two never disagree."""
    if warped is None or d is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows are expected
        peak = np.nanmax(d) if np.isfinite(d).any() else np.nan
    if not np.isfinite(peak):
        return None
    from inference_onnx import heat_colour
    hm = heat_colour(d)                                  # fixed scale, threshold units
    hm = cv2.resize(hm, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(warped, 0.6, hm, 0.4, 0)


def result_line(r, bench=False):
    """Same columns as inference_onnx.py prints, so the two outputs can be diffed."""
    line = f"{r['file'][:34]:36s} {r['verdict']:8s}"
    if r.get("product"):
        line += f" [{r['product']} {r.get('product_conf', 0):.2f}]"
    if "score" in r:
        line += f" score {r['score']:.3f}  " + " ".join(f"{m} {v:.3f}" for m, v in r["per_mode"].items())
    if r["verdict"] == "INVALID":
        line += f"  {r['reason']}, {r['action']}"
    if bench and "ms" in r:
        line += "  | " + " ".join(f"{k} {v:.0f}ms" for k, v in r["ms"].items())
    return line


# ---------------------------------------------------------------- PLC
class Gpio:
    """OK and NG outputs, and the trigger input. INVALID drives neither output: it is a
    request for another photo, and passing or rejecting an unmeasured board would both be
    a guess."""

    def __init__(self, enabled, trigger=True):
        """enabled drives the OK/NG outputs; trigger also waits on BCM 22. --plc-out is
        outputs without the trigger, so ENTER or --auto can inspect with the relays live."""
        self.ok = self.ng = self.trigger = None
        if not enabled:
            return
        try:
            from gpiozero import DigitalOutputDevice, Button     # lgpio backend; RPi.GPIO fails on a Pi 5
            self.ok = DigitalOutputDevice(PIN_OK, initial_value=False)
            self.ng = DigitalOutputDevice(PIN_NG, initial_value=False)
            if trigger:
                self.trigger = Button(PIN_TRIGGER)
        except Exception as e:
            print(f"[gpio] unavailable ({e}) - no PLC output")
            self.ok = self.ng = self.trigger = None

    def signal(self, verdict):
        if self.ok is None:
            return
        if verdict == "OK":
            self.ok.on(); self.ng.off()
        elif verdict == "NG":
            self.ok.off(); self.ng.on()
            time.sleep(NG_PULSE_S)
            self.ng.off()
        else:
            self.ok.off(); self.ng.off()

    def clear(self):
        """Drop both outputs when a new inspection starts, so the PLC never reads the
        previous board's OK as this board's result."""
        if self.ok is None:
            return
        self.ok.off(); self.ng.off()

    def close(self):
        for p in (self.ok, self.ng):
            try:
                p.off()
            except Exception:
                pass


# ---------------------------------------------------------------- two products
class Fleet:
    """One two-class YOLO says WHICH product is on the rig; that product's own model judges it.

    A single export answers "is this board good?" for one board. It cannot answer "which board
    is this?", so with two products on the same rig something has to decide first. board2_yolo
    returns the class AND the box in one pass (see router.py), so routing costs one detector
    run in total - the chosen model is handed the box through Model._box_in instead of
    detecting the same photo a second time.

    Every configured product is loaded at startup. Loading the second one on demand would stall
    the line for seconds on the first board of that type, while a backbone and a bank come off
    the disk, and that stall would land in the middle of a demo.

    Attributes Fleet does not define fall through to the FIRST product's model, so everything
    the station already does with one model - the dashboard config, the MQTT config and
    reference publishes, the warm-up - keeps working untouched.
    """

    def __init__(self, cfg_path, threads=0, tile=0, matcher=None, detector=None):
        from router import BoardRouter, load_config
        cfg = load_config(cfg_path)
        self.router = BoardRouter(cfg, threads=threads)
        self.models, self.order, self.pending = {}, [], []
        for key, p in cfg["products"].items():
            d = p["export"] if os.path.isabs(p["export"]) else os.path.join(cfg["base"], p["export"])
            if not os.path.isdir(d):
                # NOT fatal, deliberately. An export is enrolled from the web Enrol tab, and the
                # Enrol tab only builds with the router's boxes when the station it is running
                # inside was started with --router. Refusing to start without the export would
                # make the first enrolment impossible - a product cannot exist before it is
                # built. A board of a pending product is reported INVALID / unknown_product,
                # the same as a class with no export configured at all.
                print(f"[router] {p['label']:<26} -- export {d} not built yet; boards of this "
                      f"product will be INVALID until it is")
                self.pending.append(key)
                continue
            print(f"[router] {p['label']:<26} <- {d}")
            self.models[key] = StationModel(d, threads=threads, tile=tile,
                                            matcher=matcher, detector=detector)
            self.order.append(key)
        if not self.order:
            sys.exit(f"{cfg_path}: not one product has an export yet, so there is nothing to "
                     f"inspect with. Build the first one with rebuild_bank.py --router, put its "
                     f"folder in the config, and start again.")
        self.primary = self.models[self.order[0]]

    def __getattr__(self, name):
        p = self.__dict__.get("primary")
        if p is None:
            raise AttributeError(name)         # still constructing; do not mask the real error
        return getattr(p, name)

    def preview(self, frame):
        """Which product the camera is looking at, for the live overlay.

        The preview used to go through __getattr__ to the FIRST product's detector, so it drew
        the perfboard's box around a D1 R32 and labelled it Custom Board_1. Routing here costs
        one extra YOLO pass every live_yolo_period_s (1.5 s by default) and is what makes the
        rig name the board before anything is triggered.

        -> (the model whose frame settings describe this board, the router's decision or None)
        """
        d = self.router.identify(frame)
        if d is None:
            return self.primary, None
        return self.models.get(d["key"], self.primary), d

    def pick(self, path):
        """-> (the model that should judge this photo, the router's decision) or (None, why)"""
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None, None
        d = self.router.identify(bgr)
        if d is None:
            return None, None
        m = self.models.get(d["key"]) if d.get("export") else None
        if m is None:
            return None, d                     # a class with no export configured
        m._box_in = tuple(float(v) for v in d["box"])
        return m, d


# ---------------------------------------------------------------- one board
def inspect_and_report(model, path, gpio, publish, capture=None, bench=False):
    routed = None
    if isinstance(model, Fleet):
        model, routed = model.pick(path)
        if model is None:
            # Not a defect: nothing was measured, because there is nothing to measure it
            # against. The same three-verdict rule the detector uses.
            why = "unknown_product" if routed else "no_board_box"
            return not_measured(path, why, None, publish, gpio, capture)
    model.last_frame = model.last_warped = None    # an unreadable photo must not show the previous board
    try:
        res = model.inspect(path)
    finally:
        model._box_in = None                   # a stale box must never judge the next board
    if routed is not None:
        res["product"] = routed["label"]
        res["product_key"] = routed["key"]
        res["product_conf"] = round(routed["conf"], 3)
        ms = res.setdefault("ms", {})
        ms["router"] = round(routed["ms"], 1)
        if "total" in ms:
            ms["total"] = round(ms["total"] + routed["ms"], 1)
    maps = res.pop("_maps", None) or {}
    res.pop("_presence_bad", None)                 # the list is also in res["presence_over"]
    d = res.pop("_heat", None)                     # both stages in one map, threshold units
    if d is None:
        d = maps.get(res.get("worst_mode"))
    warped = model.last_warped
    shown = warped if warped is not None else model.last_frame
    heat = render_heatmap(model.size, warped, d) if res.get("verdict") in ("OK", "NG") else None
    gpio.signal(res.get("verdict"))                # the PLC first; the dashboard can wait
    IND.result(res)                                # only enqueues; drawn on its own thread
    if publish:
        mqttpub.publish_inspection(res, shown, heat, d, capture)
    print(result_line(res, bench))
    return res


def not_measured(path, reason, frame=None, publish=False, gpio=None, capture=None):
    """A shot rejected before the detector runs, reported in the detector's own format."""
    # "re-capture" is the right instruction for a bad photo, but not for a board this station
    # was never taught - no number of photos would make that one measurable.
    action = {"unknown_product": "this board is not a product this station knows",
              "no_board_box": "put a board on the rig"}.get(reason, "re-capture this board")
    res = {"file": os.path.basename(path), "verdict": "INVALID", "reason": reason,
           "action": action, "ms": {}}
    if gpio:
        gpio.signal("INVALID")
    IND.result(res)
    if publish:
        mqttpub.publish_inspection(res, frame, None, None, capture)
    print(result_line(res))
    return res


# ---------------------------------------------------------------- live view
def lan_address():
    """The address other machines reach this Pi on. gethostbyname(hostname) returns the
    127.0.1.1 alias from /etc/hosts on Debian, which is useless to a browser elsewhere."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))        # nothing is sent; this only picks the outgoing interface
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        s.close()


def locate_board(model, frame, box_in=None):
    """Where the pipeline would cut this frame: the detector box, then the four corners
    found inside it, both in frame coordinates.

    It mirrors the two steps of Model.canonical() and reads the same config keys, rather
    than asking `model.yolo` - that attribute is None whenever the detector is Hailo, so
    asking it reported "no detector" on a machine where the detector was running fine.
    """
    box, crop, ox, oy = None, frame, 0, 0
    if box_in is not None or getattr(model, "detector", "none") != "none":
        # box_in: the router already located the board, so its box is used and this model's
        # own detector is not run a second time
        raw = np.float32(box_in) if box_in is not None else model._raw_box(frame)
        if raw is not None:
            x1, y1, x2, y2 = raw
            h, w = frame.shape[:2]
            px = float(model.frame["rect_pad"]) * (x2 - x1)
            py = float(model.frame["rect_pad"]) * (y2 - y1)
            X1, Y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            X2, Y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
            box = (X1, Y1, X2, Y2)
            c = frame[Y1:Y2, X1:X2]
            # board_box() keeps the whole photo when the box is only a few percent of it
            if c.size and c.size / frame.size >= float(model.frame["min_box_frac"]):
                crop, ox, oy = c, X1, Y1
            else:
                # ...and it calls that box "a component, not the board". Reporting it anyway
                # let the automatic trigger treat a stray low-confidence hit on the empty mat
                # as a detected board: board_present() only asks whether there IS a box, then
                # board_quad() traced the bare mat and the trigger shot a photo of nothing.
                # The box the trigger sees is now the box the pipeline actually accepted.
                box = None
    if model.frame["mode"] == "box_only":
        # canonical() takes the accepted box itself as the board, so the box is the "corners"
        if crop is frame:
            return box, None
        X1, Y1, X2, Y2 = box
        return box, np.int32([[X1, Y1], [X2, Y1], [X2, Y2], [X1, Y2]])
    quad = model.board_quad(crop)                 # the colour mask, on what will be cropped
    if quad is not None:
        quad = np.int32(quad + np.float32([ox, oy]))
    return box, quad


def auto_state(st, quad, stable_n):
    """A short word for what the trigger is waiting for, so a loop that never fires says why."""
    first = not st.get("ever_armed", False)
    if quad is None:
        return ("no board" if st.get("armed", True) else
                "clearing - the stage has to be seen empty first" if first else
                "waiting for the board to be taken away")
    if not st.get("armed", True):
        return ("take the board away: the stage has to be seen empty before the first one"
                if first else
                "already inspected - take the board away to arm the next one")
    return f"settling {st.get('still', 0)}/{stable_n}"


def board_present(model, frame_shape, box, quad, max_area=0.92):
    """Is there really a board here?

    board_quad() is a corner finder, not a detector: the pipeline only ever calls it on an
    image that already has a board in it. Shown an empty mat, the colour mask locks onto the
    mat itself and returns a quad covering the whole frame, which looked to the trigger like a
    board placed perfectly still. Two things have to agree before a photo is worth taking:

      - the detector found a board, when one is configured (board_box() falls back to the whole
        photo when it does not, which is right for inspecting but wrong for triggering)
      - the corners do not span almost the entire frame, which is the mat being traced
    """
    if quad is None:
        return False
    if getattr(model, "detector", "none") != "none" and box is None:
        return False
    try:
        h, w = frame_shape[:2]
        if cv2.contourArea(np.int32(quad).reshape(-1, 1, 2)) >= max_area * h * w:
            return False
    except Exception:
        pass
    return True


def auto_step(st, quad, now, stable_n=3, move_px=12.0, clear_n=2, cooldown_s=3.0,
              swap_px=None):
    """One poll of the automatic trigger. True means "inspect this board now".

    A board is inspected when its corners have been found AND have stopped moving: stillness
    is what says the hand that placed it has been withdrawn, and the corners are what the
    pipeline actually warps through. The trigger then locks until the board leaves, so a board
    left under the camera is inspected once instead of every few seconds forever.

    `st` is a plain dict the caller keeps between polls; an empty one starts armed.
    """
    if quad is None:
        # keep "last": the board may be back next poll, and comparing against where it used to
        # be is what tells a swapped-in board (re-arm) from the same one lifted and replaced
        st["still"], st["fresh"] = 0, True      # whatever comes back must settle from scratch
        st["gone"] = st.get("gone", 0) + 1
        if st["gone"] >= clear_n:
            # the board left - or, at start-up, the stage was empty to begin with
            st["armed"], st["ever_armed"] = True, True
        return False
    st["gone"] = 0
    prev, cur = st.get("last"), np.asarray(quad, np.float32)
    st["last"] = cur
    # "fresh" is consumed the moment the board is seen again, whichever branch below runs, so
    # a board that went out of sight costs exactly one settling poll however it comes back
    fresh = bool(st.pop("fresh", False))
    if prev is None or prev.shape != cur.shape:
        st["still"] = 0                             # first sighting, nothing to compare with
        return False
    moved = float(np.abs(cur - prev).max())
    if moved > move_px:
        st["still"] = 0                             # still being placed, or a hand crossing it
        # A board swapped in place may never give a clear frame, so a displacement far larger
        # than placement jitter also counts as "a different board": it re-arms, and the new one
        # still has to settle before it is inspected.
        if moved > (4.0 * move_px if swap_px is None else float(swap_px)):
            st["armed"], st["ever_armed"] = True, True
        return False
    if fresh:
        st["still"] = 0                             # back in sight: prove stillness from zero
        return False
    st["still"] = st.get("still", 0) + 1
    if not st.get("armed", True) or st["still"] < stable_n or now < st.get("until", 0.0):
        return False
    st["armed"], st["until"], st["still"] = False, now + cooldown_s, 0
    return True


def stdin_line_now():
    """A typed line if one is already waiting, else None, so the automatic loop can keep
    watching the scene while ENTER still forces an inspection and q still quits."""
    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.readline()
    except Exception:
        pass
    return None


def start_stream(model, picam, lores_fmt, cam_lock, busy, dash, scene=None):
    if mjpeg is None or not dash.get("live_stream", True):
        return None
    import capture_dataset as cd

    label = str(dash.get("live_label", "Custom Board_1"))
    every = float(dash.get("live_yolo_period_s", 1.5))
    show_overlay = bool(dash.get("live_overlay", dash.get("live_yolo", True)))
    lores_ok = [lores_fmt is not None]
    seen = [0]
    cache = {"t": 0.0, "box": None, "quad": None, "label": None, "det": None}

    def overlay(frame):
        # Re-run at most every `every` seconds and reuse the result in between: the board does
        # not move between frames, and locating on every streamed frame would compete with the
        # inspection for the same four cores. It pauses while one is running.
        if not show_overlay:
            return frame
        now = time.time()
        if scene is not None and scene.get("owner") == "auto":
            # the automatic trigger already locates every board; locating again here would
            # double the work and, with a Hailo, contend for the same device
            cache["box"], cache["quad"] = scene.get("box"), scene.get("quad")
        elif not busy.is_set() and now - cache["t"] >= every:
            cache["t"] = now
            try:
                if isinstance(model, Fleet):
                    # the quad is traced with the settings of the product actually in view -
                    # the perfboard is a quad export and the D1 R32 a box_only one
                    sub, info = model.preview(frame)
                    cache["box"], cache["quad"] = locate_board(
                        sub, frame, info["box"] if info else None)
                    cache["label"] = info["label"] if info else None
                    cache["det"] = "router %.2f" % info["conf"] if info else "router"
                else:
                    cache["box"], cache["quad"] = locate_board(model, frame)
            except Exception:
                cache["box"], cache["quad"], cache["label"] = None, None, None
        h, w = frame.shape[:2]
        box, quad = cache["box"], cache["quad"]
        # on a routed station the product is whatever the router just decided; the config's
        # live_label is one board's name and would be a lie half the time
        name = cache.get("label") or ("looking..." if isinstance(model, Fleet) else label)

        if box is not None:                            # what the detector proposed, thin
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (200, 160, 0), 1)

        # The four corners are the real signal: canonical() warps through them, and without
        # them it falls back to a plain resize, which registration then almost always rejects.
        if quad is not None and board_present(model, frame.shape, box, quad):
            cv2.polylines(frame, [quad.reshape(-1, 1, 2)], True, (0, 190, 0), 2)
            for px_, py_ in quad:
                cv2.circle(frame, (int(px_), int(py_)), 4, (0, 190, 0), -1)
            col, text = (0, 190, 0), f"{name}  READY"
        elif quad is not None:
            # the corners traced something, but it is not a board the trigger will act on
            cv2.polylines(frame, [quad.reshape(-1, 1, 2)], True, (0, 165, 255), 1)
            col, text = (0, 165, 255), f"{name}  no board detected"
        else:
            cv2.rectangle(frame, (1, 1), (w - 2, h - 2), (0, 0, 220), 3)
            col, text = (0, 0, 220), f"{name}  corners not found"
        det = cache.get("det") or getattr(model, "detector", "none")
        text += f"   [{det}{'' if box is not None or det == 'none' else ': no box'}]"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        tx, ty = 8, th + 12
        cv2.rectangle(frame, (tx - 4, ty - th - 6), (tx + tw + 4, ty + 6), (0, 0, 0), -1)
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2)
        return frame

    def grab():
        # The ISP fills the lores stream in parallel for free, but on some headless still
        # configurations it stays blank; fall back to the main stream if it does.
        frame = None
        with cam_lock:
            if lores_ok[0]:
                frame = cd.grab_preview(picam, lores_fmt)
                if seen[0] < 3:
                    seen[0] += 1
                    if seen[0] == 3 and (frame is None or float(frame.mean()) < 1.0):
                        lores_ok[0] = False
                        frame = None
                        print("[stream] lores stream is blank - using the main stream instead")
            if frame is None:
                frame = cv2.resize(picam.capture_array("main")[:, :, :3], cd.PREVIEW_SIZE,
                                   interpolation=cv2.INTER_AREA)
            else:
                frame = frame.copy()        # a view into the camera buffer must not be drawn on
        return overlay(frame)

    s = mjpeg.MJPEGServer(grab, port=dash.get("live_port", 8090), fps=dash.get("live_fps", 10),
                          quality=dash.get("live_quality", 85))
    if not s.start():
        return None
    ip = lan_address()
    if ip:
        print(f"[stream] reachable at http://{ip}:{s.port}/stream.mjpg")
    return s


# ---------------------------------------------------------------- enrolment in this process
class _LineWriter:
    """A stdout stand-in that forwards the build thread's finished lines to the enrolment log.

    Swapping sys.stdout is process-wide, so every other thread - the MQTT status loop, the live
    stream, the inspection loop - would have its output swallowed into the operator's build log
    and lost from the terminal. Only the thread that started the tool is captured; everyone
    else is passed straight through to the real stdout.
    """

    def __init__(self, say, passthrough):
        self.say, self.buf = say, ""
        self.owner, self.passthrough = threading.get_ident(), passthrough

    def write(self, text):
        if threading.get_ident() != self.owner:
            return self.passthrough.write(text)
        self.buf += text
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.say(line)
        return len(text)

    def flush(self):
        if threading.get_ident() != self.owner:
            return self.passthrough.flush()
        if self.buf:
            self.say(self.buf)
            self.buf = ""

    def isatty(self):
        return False


class StationCamera:
    """enrol_server's Camera interface, backed by the station's own camera.

    One process, one camera: enrolment never opens a second one, it borrows this one under the
    very lock the inspection loop and the live stream already share. That is the whole reason
    enrolment can live inside the station instead of replacing it.
    """

    def __init__(self, picam, lores_fmt, lock, locked, ref_lux, tol, isp=None):
        self.picam, self.lores_fmt, self.lock = picam, lores_fmt, lock
        self.locked, self.ref_lux, self.tol = locked, ref_lux, tol
        self.station = (locked, ref_lux, isp)   # what INSPECTION runs on; never overwritten
        self.profile = None                     # a calibration made for the product being enrolled

    def calibrate(self, say=print):
        """Measure a fresh camera profile for the product being enrolled.

        This leaves the camera on the NEW settings: the references have to be shot under the
        light the new bank will be scored under. Inspection's own settings are kept in
        self.station and restore() puts them back when enrolment ends, so calibrating here
        can never move the deployed product's operating point.

        Nothing is written. The profile is filed inside the new export once the build has
        named it - a profile belongs with the bank it describes.
        """
        import capture_dataset as cd
        with self.lock:
            prof = cd.calibrate_on(self.picam, self.lores_fmt, say=say, show=False)
        self.profile = prof
        self.locked = prof["controls"]
        # the per-shot light check must follow the new lock, or every reference would be
        # rejected for sitting far from the previous product's lux
        self.ref_lux = prof.get("diagnostics", {}).get("lux_locked")
        return prof

    def restore(self):
        """Put inspection's own locked settings back. True if there was anything to undo."""
        import capture_dataset as cd
        if self.profile is None:
            return False
        self.locked, self.ref_lux, isp = self.station
        with self.lock:
            cd.apply_controls(self.picam, cd.locked_controls(self.picam, self.locked,
                                                             isp or cd.NEUTRAL_ISP))
            time.sleep(cd.settle_time(self.locked))
        self.profile = None
        return True

    def preview(self):
        import capture_dataset as cd
        with self.lock:
            view = None if self.lores_fmt is None else cd.grab_preview(self.picam, self.lores_fmt)
            if view is None:
                view = cv2.resize(self.picam.capture_array("main")[:, :, :3], cd.PREVIEW_SIZE,
                                  interpolation=cv2.INTER_AREA)
            return view

    def shoot(self, path):
        """One full-resolution photo at the locked settings, saved the way the station saves."""
        import capture_dataset as cd
        with self.lock:
            time.sleep(cd.CAPTURE_SETTLE_S)        # let shake from placing the board die out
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

    def close(self):
        pass                                       # the station opened it; the station closes it


class EnrolHost:
    """The station as the enrolment API sees it: a hold switch, a status, and a tool runner."""

    def __init__(self, gpio, label, cam=None):
        self._on = threading.Event()
        self._tool_lock = threading.Lock()
        self.gpio, self.label, self.cam = gpio, label, cam
        self.since = None

    def calibrate(self, say=print):
        """Calibrate for the product being enrolled. Only while the station is held: it leaves
        the camera on settings that are not the ones inspection was validated at."""
        if self.cam is None:
            raise RuntimeError("this station has no camera to calibrate")
        if not self._on.is_set():
            raise RuntimeError("switch the station to enrolment mode first - calibrating "
                               "changes the exposure inspection is running at")
        with self._tool_lock:
            return self.cam.calibrate(say)

    def pending_profile(self):
        return None if self.cam is None else self.cam.profile

    def enrol_on(self):
        return self._on.is_set()

    def set_enrol(self, on):
        if on and not self._on.is_set():
            # a verdict left on the PLC outputs must not sit there being read as this board's
            self.gpio.clear()
            self._on.set()
            self.since = time.time()
            IND.enrol(self.label)
            print("[enrol] station HELD - not inspecting, PLC outputs cleared", flush=True)
        elif not on and self._on.is_set():
            # a calibration made for the new product must not be left on the camera that is
            # about to start judging the deployed one
            if self.cam is not None and self.cam.restore():
                print("[enrol] inspection's own camera settings restored", flush=True)
            self._on.clear()
            self.since = None
            IND.ready()
            print("[enrol] station released - inspecting again", flush=True)
        return self._on.is_set()

    def status(self):
        return {"enrol": self._on.is_set(), "label": self.label,
                "inspecting": not self._on.is_set(),
                "held_s": None if self.since is None else round(time.time() - self.since, 1)}

    def runner(self, script, argv, say):
        """Run one of the build tools inside this process.

        A subprocess would want its own Hailo VDevice, and the station already holds the chip.
        In here, shared_vdevice() hands the tool the same one. sys.stdout is swapped so the
        tool's prints reach the operator's log - that swap is process-wide, but the station is
        held while a tool runs, so the only other writers are the odd MQTT status line.
        """
        say("$ (in this process) %s %s" % (script, " ".join(argv)))
        with self._tool_lock:
            old_argv, old_out = sys.argv, sys.stdout
            out = _LineWriter(say, old_out)
            sys.argv = [script] + list(argv)
            sys.stdout = out
            try:
                if script == "rebuild_bank.py":
                    import rebuild_bank
                    rebuild_bank.run(list(argv))
                elif script == "inference_onnx.py":
                    import inference_onnx
                    inference_onnx.main()
                else:
                    raise ValueError("no in-process runner for " + script)
                return 0
            except SystemExit as e:
                # inference_onnx refuses a bad config with sys.exit(). In a worker thread that
                # would end the thread silently, so report it as any other failure.
                code = e.code
                if code in (0, None):
                    return 0
                out.write(str(code) + "\n")
                return code if isinstance(code, int) else 1
            except Exception as e:
                import traceback
                import rebuild_bank
                # a refused reference is the guard working: give the operator its sentence,
                # not a traceback it cannot act on
                out.write((str(e) if isinstance(e, rebuild_bank.BuildError)
                           else traceback.format_exc()) + "\n")
                return 1
            finally:
                out.flush()
                sys.argv, sys.stdout = old_argv, old_out


def start_web(args, export, threads, cam, gpio, label):
    """Serve web/ from this process, and the enrolment API too when --enrol is on.

    Returns (server, host). host is None without --enrol, which is what tells the handler
    there is nothing to hold and no in-process runner to use.
    """
    if args.no_web:
        return None, None
    try:
        import enrol_server as es
    except Exception as e:
        print(f"[web] enrol_server.py could not be imported ({type(e).__name__}: {e}) - no web server")
        return None, None
    if not os.path.isfile(os.path.join(args.web, "dashboard_v2.html")):
        print(f"[web] {args.web}/dashboard_v2.html not found - no web server")
        return None, None

    host = None
    if args.enrol:
        host = EnrolHost(gpio, label, cam)
        handler = es.mount(es.Session(os.path.join(os.getcwd(), args.enrol_work), export,
                                      args.out_prefix, threads, router=args.router),
                           cam, args.web, os.getcwd(), host=host)
    else:
        base = es.mount(None, None, args.web, os.getcwd(), host=None)

        class _StaticOnly(base):
            """The dashboard without the enrolment API: started without --enrol."""

            def do_POST(self):
                return self._fail("this station was started without --enrol", 404)

            def do_GET(self):
                path = urlparse(self.path).path
                if path.startswith("/api/"):
                    return self._fail("this station was started without --enrol", 404)
                return self._static(path)

        handler = _StaticOnly

    try:
        srv = es._Server(("", args.web_port), handler)
    except OSError as e:
        print(f"[web] port {args.web_port} is taken ({e}). Something else is serving it - "
              f"stop it, or pass --web-port.")
        return None, None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ip = lan_address()
    where = f"http://{ip}:{args.web_port}/" if ip else f"http://0.0.0.0:{args.web_port}/"
    print(f"[web] dashboard on {where}dashboard_v2.html"
          + ("  | enrolment API on the same port" if args.enrol else "  | static only (no --enrol)"))
    return srv, host


# ---------------------------------------------------------------- modes
def run_files(model, paths, gpio, publish, bench):
    rows = []
    for p in paths:
        gpio.clear()
        IND.busy()
        rows.append(inspect_and_report(model, p, gpio, publish, bench=bench))
        if gpio.ok is not None and not bench:
            time.sleep(DIR_HOLD_S)                  # otherwise the next clear() drops OK within ms
    scored = [r for r in rows if "score" in r]
    inv = [r for r in rows if r["verdict"] == "INVALID"]
    print(f"\n{len(rows)} boards | OK {sum(r['verdict'] == 'OK' for r in scored)} | "
          f"NG {sum(r['verdict'] == 'NG' for r in scored)} | invalid {len(inv)}")
    tot = [r["ms"]["total"] for r in scored if "total" in r.get("ms", {})]
    if tot:
        print(f"total ms   median {np.median(tot):.0f}  over {len(tot)} fully scored boards")


def run_live(model, args, dash, gpio, publish):
    import capture_dataset as cd

    # an export enrolled on this station carries the light it was taught under; everything
    # else falls back to the shared profile in the working directory
    prof_path = cd.profile_path(args.export)
    if not os.path.exists(prof_path):
        sys.exit(f"{prof_path} not found. Run capture_dataset.py --calibrate first: live "
                 f"inspection must use the SAME locked camera settings as the reference photos.")
    profile = json.load(open(prof_path, encoding="utf-8"))
    print(f"camera profile: {prof_path}"
          + ("" if prof_path == cd.PROFILE_PATH else "   (this export's own)"))
    locked = profile["controls"]
    ref_lux = None if args.no_lux_check else profile.get("diagnostics", {}).get("lux_locked")
    tol = float(dash.get("lux_tolerance", cd.LUX_TOLERANCE))   # same guard the references passed

    picam, lores_fmt = cd.build_camera()
    picam.start()
    cd.apply_controls(picam, cd.locked_controls(picam, locked, profile.get("isp", cd.NEUTRAL_ISP)))
    time.sleep(cd.settle_time(locked))

    cam_lock, busy = threading.Lock(), threading.Event()
    # the enrolment API borrows this camera under this lock, so it must exist before start_web
    web_cam = StationCamera(picam, lores_fmt, cam_lock, locked, ref_lux,
                            float(dash.get("lux_tolerance", cd.LUX_TOLERANCE)),
                            profile.get("isp", cd.NEUTRAL_ISP))
    # On a routed station the base export for a web enrolment is the first product's, and the
    # live label names the fleet rather than one board.
    base_export = model.primary.dir if isinstance(model, Fleet) else args.export
    label = dash.get("live_label") or (
        " / ".join(model.router.cfg["products"][k]["label"] for k in model.order)
        if isinstance(model, Fleet) else os.path.basename(os.path.normpath(args.export)))
    websrv, host = start_web(args, base_export, args.threads, web_cam, gpio, label)
    use_gpio = gpio.trigger is not None
    auto = bool(args.auto) and not use_gpio
    scene = {"owner": "auto" if auto else None, "box": None, "quad": None}
    stream = (None if args.no_stream else
              start_stream(model, picam, lores_fmt, cam_lock, busy, dash, scene))
    exp = locked.get("ExposureTime")
    if stream and exp and 1e6 / float(exp) < 10:
        print(f"[stream] exposure is {exp / 1000:.0f} ms, so the sensor cannot exceed "
              f"~{1e6 / float(exp):.1f} fps. Brighter light is the only fix.")

    save_root = os.path.abspath(args.save_dir)
    a_poll = float(dash.get("auto_interval_s", 0.4))
    a_stable = int(dash.get("auto_stable", 3))
    a_move = float(dash.get("auto_move_px", 12))
    a_clear = int(dash.get("auto_clear", 2))
    a_cool = float(dash.get("auto_cooldown_s", 3.0))
    a_swap = float(dash.get("auto_swap_px", 4.0 * a_move))
    a_area = float(dash.get("auto_max_area", 0.92))
    print(("lighting check against Lux %.1f +-%d%%" % (ref_lux, tol * 100)) if ref_lux else
          "lighting check OFF (no lux_locked in capture_profile.json, or --no-lux-check)")
    print("ready | " + ("waiting for the GPIO trigger (Ctrl+C quits)" if use_gpio else
                        "AUTO: a board is inspected once it is found and stops moving | "
                        "ENTER forces one, q + ENTER quits" if auto else
                        "ENTER inspects, q + ENTER quits"))
    if auto:
        print(f"     settles after {a_stable} polls under {a_move:.0f} px apart "
              f"(~{a_stable * a_poll:.1f} s); re-arms when the board leaves or moves "
              f"more than {a_swap:.0f} px")

    IND.ready()
    n = 0
    # disarmed until the stage has been seen empty once: an empty dict would start ARMED
    # and the first thing board_quad() traced on bare mat would be inspected (2026-12-11)
    st, said = {"armed": False}, [None]
    try:
        while True:
            if host is not None and host.enrol_on():
                # held for enrolment: arm nothing, read nothing, judge nothing. The live view
                # keeps running - the operator needs it to place the board for its photo.
                time.sleep(0.2)
                continue
            if use_gpio:
                gpio.trigger.wait_for_press()
                if host is not None and host.enrol_on():
                    continue                     # the hold came on while armed - drop this press
            elif auto:
                line = stdin_line_now()
                if line == "":                       # stdin closed
                    break
                if line is not None and line.strip().lower() in ("q", "quit", "exit"):
                    break
                if line is None or line.strip() != "":        # a bare ENTER forces one now
                    with cam_lock:
                        view = None if lores_fmt is None else cd.grab_preview(picam, lores_fmt)
                        view = (cv2.resize(picam.capture_array("main")[:, :, :3], cd.PREVIEW_SIZE,
                                           interpolation=cv2.INTER_AREA)
                                if view is None else view.copy())
                        lux_now = picam.capture_metadata().get("Lux") if ref_lux else None
                    # The light the references were taught under is part of what the bank
                    # measures, so outside the band every photo comes back INVALID "lighting"
                    # anyway. Worse, the detector fed a scene it was never calibrated for puts
                    # board-sized boxes on bare mat, and the trigger shot the empty rig over
                    # and over (2026-12-16). Hold BEFORE the trigger instead, and say why.
                    # Automatic mode only: a GPIO press or ENTER is a person asking for this
                    # board, and they get their photo and the INVALID that explains it.
                    if ref_lux and lux_now and abs(lux_now - ref_lux) / ref_lux > tol:
                        st["still"], st["gone"] = 0, 0       # nothing settled under bad light
                        if said[0] != "_light":
                            said[0] = "_light"
                            print("[auto] light is %.1f Lux, needs %.1f +-%d%% - HOLDING, "
                                  "nothing will be inspected until it is back in range"
                                  % (lux_now, ref_lux, tol * 100), flush=True)
                            IND.hold("light %.0f vs %.0f" % (lux_now, ref_lux))
                            if publish:
                                mqttpub.publish_auto("idle", None, a_stable)
                        time.sleep(a_poll)
                        continue
                    if said[0] == "_light":
                        said[0] = None                       # back in range: let it report again
                        IND.ready()
                    try:
                        scene["box"], scene["quad"] = locate_board(model, view)
                    except Exception:
                        scene["box"], scene["quad"] = None, None
                    scene["ready"] = board_present(model, view.shape, scene["box"],
                                                   scene["quad"], a_area)
                    here = scene["quad"] if scene["ready"] else None
                    fired = auto_step(st, here, time.time(), a_stable, a_move,
                                      a_clear, a_cool, a_swap)
                    if publish:
                        # the operator cannot see the trigger's internal state, so send the
                        # countdown out: "it will shoot in 2" beats watching and guessing
                        mqttpub.publish_auto(
                            "capturing" if fired else
                            "locked" if here is not None and not st.get("armed", True) else
                            "settling" if here is not None else "idle",
                            max(0, a_stable - int(st.get("still", 0))) if here is not None else None,
                            a_stable)
                    if not fired:
                        # read the state AFTER the step, but only when it did not fire: the
                        # step itself sets "already inspected", which read as a refusal
                        now_state = auto_state(st, here, a_stable)
                        if now_state != said[0]:
                            said[0] = now_state
                            print(f"[auto] {now_state}"
                                  + ("" if scene["quad"] is not None else
                                     f"   (detector box: {'yes' if scene['box'] else 'no'})"),
                                  flush=True)
                        time.sleep(a_poll)
                        continue
                    said[0] = None
                    print("[auto] board settled - inspecting", flush=True)
            else:
                try:
                    line = sys.stdin.readline()
                except KeyboardInterrupt:
                    break
                if line == "" or line.strip().lower() in ("q", "quit", "exit"):
                    break
                if host is not None and host.enrol_on():
                    continue                     # the hold came on while waiting on stdin

            gpio.clear()                             # stale OK must not read as this board's
            IND.busy()
            time.sleep(cd.CAPTURE_SETTLE_S)          # let the trigger / keypress shake die out
            with cam_lock:
                md = picam.capture_metadata()        # also skips the frame exposed while it shook
                frame = picam.capture_array("main")[:, :, :3]

            day = time.strftime("%Y%m%d")
            os.makedirs(os.path.join(save_root, day), exist_ok=True)
            base = f"live_{time.strftime('%Y%m%d_%H%M%S')}_{n:04d}"
            path = os.path.join(save_root, day, base + ".jpg")
            cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            capture = {"lux": md.get("Lux"), "exposure_us": md.get("ExposureTime"),
                       "gain": md.get("AnalogueGain")}
            with open(os.path.join(save_root, day, base + ".json"), "w", encoding="utf-8") as fh:
                json.dump({"file": base + ".jpg", "actual": capture, "locked": locked}, fh, indent=2)
            n += 1

            lux = md.get("Lux")
            if ref_lux and lux and abs(lux - ref_lux) / ref_lux > tol:
                # a different light is not a measurement the references can judge
                small = cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4), interpolation=cv2.INTER_AREA)
                not_measured(path, "lighting", small, publish, gpio, capture)
                continue

            busy.set()
            try:
                inspect_and_report(model, path, gpio, publish, capture, args.bench)
            finally:
                busy.clear()
    finally:
        if websrv is not None:
            websrv.shutdown()
            websrv.server_close()
        if stream:
            stream.stop()
            print(f"[stream] served {stream.frames} frames, {stream.errors} errors")
        picam.stop()
        picam.close()
        print(f"\n{n} boards captured -> {save_root}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="pi_export", help="the folder exported from the notebook")
    ap.add_argument("--refs-dir", action="append", default=None,
                    help="where to look for the reference photos the dashboard shows; "
                         "repeatable. <export>/references/ is always tried first "
                         "(default: dataset)")
    ap.add_argument("--router", help="router.json: run a two-class YOLO first and send each "
                                     "board to its own product export (see router.py). "
                                     "Replaces --export, which then names nothing")
    ap.add_argument("--image", help="replay one photo")
    ap.add_argument("--dir", help="replay every photo in a folder")
    ap.add_argument("--gpio", action="store_true", help="live, trigger on BCM 22, OK/NG out on 17/27")
    ap.add_argument("--plc-out", action="store_true",
                    help="drive the OK/NG outputs on 17/27 without the BCM 22 trigger: "
                         "works with ENTER, --auto, --dir and --image")
    ap.add_argument("--threads", type=int, default=4,
                    help="ONNX Runtime threads; 4 is the shipped, validated setting")
    ap.add_argument("--tile", type=int, help="score block size; omit to take the config's value")
    ap.add_argument("--broker", help="MQTT broker host (default localhost)")
    ap.add_argument("--save-dir", default="captures", help="where live stills are archived")
    ap.add_argument("--no-dashboard", action="store_true", help="do not publish to MQTT")
    ap.add_argument("--no-stream", action="store_true", help="no live view on :8090")
    ap.add_argument("--web", default="web", help="folder holding dashboard_v2.html and lib/")
    ap.add_argument("--web-port", type=int, default=8080,
                    help="serve the dashboard from this process, so no separate http.server "
                         "is needed and the page survives restarting enrolment")
    ap.add_argument("--no-web", action="store_true", help="do not serve the dashboard at all")
    ap.add_argument("--enrol", action="store_true",
                    help="also serve the enrolment API on --web-port, sharing this process's "
                         "camera and Hailo device. Building is refused unless the station has "
                         "been switched to enrolment mode first, because it stops verdicts "
                         "reaching the PLC for the length of the build.")
    ap.add_argument("--enrol-work", default="enrol_work",
                    help="with --enrol: where the uploaded and captured photos live")
    ap.add_argument("--out-prefix", default="pi_export_web",
                    help="with --enrol: new exports are named <prefix>_<timestamp>")
    ap.add_argument("--no-lux-check", action="store_true", help="inspect even if the light changed")
    ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up forward pass")
    ap.add_argument("--auto", action="store_true",
                    help="inspect by itself once a board is found and stops moving, no keypress")
    ap.add_argument("--detector", choices=["ultralytics", "hailo"],
                    help="board detector: ultralytics on the CPU (~320 ms) or the compiled .hef "
                         "on the AI HAT+ (~11 ms); omit to take the config's value")
    ap.add_argument("--matcher", choices=["bf", "flann"],
                    help="SIFT matcher; omit to take the config's value")
    ap.add_argument("--bench", action="store_true", help="per-stage milliseconds on every line")
    ap.add_argument("--indicator", action="store_true",
                    help="traffic light on BCM 5/6/13 + SH1106 OLED on I2C (see indicator.py); "
                         "off by default so the validated station is unchanged")
    ap.add_argument("--no-buzzer", action="store_true",
                    help="with --indicator: lights and OLED only, the NG buzzer stays silent")
    args = ap.parse_args()
    if args.auto and args.gpio:
        ap.error("--auto and --gpio are two different triggers, pick one")

    if args.enrol or args.router:
        # Before the first Model: the in-process bank build is a second user of the Hailo, and
        # so is routing - the router network plus one backbone per product. Likewise, and
        # the board detector would otherwise take a VDevice of its own on any export whose
        # backbone is not on the chip (DINOv3). Measured on the Pi 2026-12-09 as
        # HAILO_OUT_OF_PHYSICAL_DEVICES. Only --enrol pays the scheduler for it.
        try:
            import hailo_detector
            hailo_detector.SHARE_VDEVICE = True
        except Exception:
            pass                               # no Hailo on this machine: nothing to share

    if args.router:
        model = Fleet(args.router, threads=args.threads, tile=args.tile,
                      matcher=args.matcher, detector=args.detector)
    else:
        model = StationModel(args.export, threads=args.threads, tile=args.tile,
                             matcher=args.matcher, detector=args.detector)
    dash = dict(model.cfg.get("dashboard", {}))
    dash.setdefault("top_k", model.topk)
    if args.broker:
        dash["broker_host"] = args.broker
    if args.router:
        print(f"router {os.path.basename(model.router.weights)} ({model.router.kind}) | "
              f"conf {model.router.conf} | products " +
              ", ".join(f"{model.router.cfg['products'][k]['label']} "
                        f"({len(model.models[k].S)} refs, modes {model.models[k].modes})"
                        for k in model.order)
              + (" | not built yet: " + ", ".join(model.router.cfg["products"][k]["label"]
                                                  for k in model.pending) if model.pending else ""))
    print(f"export {args.export if not args.router else model.primary.dir} | "
          f"{model.size}px grid {model.grid} | threads {model.threads or 'auto'} | "
          f"tile {model.tile or 'off'} | modes {model.modes} | references {len(model.S)} | "
          f"matcher {model.matcher_kind} | detector {model.detector} | pass line 1.0")

    global IND
    ind_pub = {"on": False}                 # set once MQTT is up; the indicator thread reads it

    def ind_changed(snapshot):
        if ind_pub["on"]:
            mqttpub.publish_indicator(snapshot)

    if args.indicator:
        if Indicator is None:
            print("[indicator] indicator.py could not be imported - indicator off")
        else:
            label = dash.get("live_label") or os.path.basename(os.path.normpath(args.export))
            icfg = dict(model.cfg.get("indicator", {}))
            if args.no_buzzer:
                icfg["pin_buzzer"] = None
            dev = Indicator(True, icfg, label=label, on_change=ind_changed)
            if dev.enabled:
                IND = dev
                IND.boot()

    if not args.no_warmup:
        # The first forward pass pulls the graph into the page cache and is ~1 s slower
        # (measured 2026-09-21); pay it now rather than on the first board.
        t0 = time.perf_counter()
        for _m in (model.models.values() if isinstance(model, Fleet) else [model]):
            _m.features(cv2.resize(_m.template, (_m.size, _m.size), interpolation=cv2.INTER_AREA))
        print(f"warm-up forward pass {1000 * (time.perf_counter() - t0):.0f} ms")

    publish = False
    if mqttpub is not None and not args.no_dashboard:
        publish = mqttpub.connect(dash)
        if publish:
            mqttpub.publish_config(model.cfg, model.threads, model.tile, len(model.S))
            mqttpub.publish_references(model.cfg, model.SV, export_dir=model.dir,
                                       template=model.template,
                                       search_dirs=tuple(args.refs_dir) if args.refs_dir else ("dataset",))
            mqttpub.publish_status(force=True)
            if hasattr(mqttpub, "publish_indicator"):
                ind_pub["on"] = True
                # retained, so this also clears a lamp left lit by an earlier --indicator run
                mqttpub.publish_indicator(IND.snapshot() if hasattr(IND, "snapshot")
                                          else {"enabled": False})
            stop = threading.Event()

            def status_loop():
                while not stop.wait(float(dash.get("status_period_s", 10))):
                    mqttpub.publish_status(force=True)
            threading.Thread(target=status_loop, daemon=True).start()

    gpio = Gpio(args.gpio or args.plc_out, trigger=args.gpio)
    try:
        if args.image or args.dir:
            from inference_onnx import list_images
            paths = [args.image] if args.image else list_images(args.dir)
            if not paths:
                ap.error("no photos found")
            IND.ready()
            run_files(model, paths, gpio, publish, args.bench)
        else:
            run_live(model, args, dash, gpio, publish)
    finally:
        gpio.close()
        IND.close()
        if publish:
            time.sleep(0.5)                 # let the last QoS-1 messages leave the socket
            mqttpub.disconnect()


if __name__ == "__main__":
    main()
