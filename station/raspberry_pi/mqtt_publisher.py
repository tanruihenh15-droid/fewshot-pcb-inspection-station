#!/usr/bin/env python3
"""
mqtt_publisher.py - pushes inspection results from the Pi to the dashboard over MQTT.

This module is DELIBERATELY UNABLE TO BREAK AN INSPECTION. Every public function
swallows its own exceptions and returns None. If paho is missing, if the broker is
down, if a JPEG fails to encode - the line keeps running and the operator keeps
getting OK/NG on the GPIO pins. The dashboard is a monitor, not a dependency.

It speaks the result format of inference_onnx.Model.inspect() (the 2026-09-21
position-window detector). Three verdicts, not two:

    OK       scored, fused score <= 1.0
    NG       scored, fused score  > 1.0
    INVALID  the board could not be registered (or failed the contrast check), so it
             was NOT measured. This is a request for another photo, never a defect,
             and the dashboard keeps it out of the reject count and the yield.

The score is already normalised: each mode's top-K distance is divided by that mode's
own threshold and the maximum is taken, so the pass line is 1.0 for every product.

Topics (all under `topic_prefix`, default "inspection"):

    <prefix>/frame     base64 JPEG - the registered board, or the upright frame that failed
    <prefix>/heatmap   base64 JPEG - the worst mode's distance map over the registered board
    <prefix>/report    JSON  - location / severity / action / confidence  (see derive_report)
    <prefix>/score     JSON  - verdict, score, per-mode scores, timings    PUBLISHED LAST
    <prefix>/auto      JSON  - the automatic trigger's countdown, so the operator can see
                              when the photo is coming instead of guessing
    <prefix>/status    JSON  - retained, device health, every status_period_s seconds
    <prefix>/config    JSON  - retained, the detector settings actually in force
    <prefix>/references JSON - retained, the five normal boards the system was taught from:
                              a thumbnail of each, its leave-one-out distinctness and coverage
    <prefix>/indicator JSON  - retained, the local traffic light / OLED / buzzer: the state the
                              Pi COMMANDED (no sensor on the lamps), the exact OLED frame as
                              a PNG, and each part's health; {"enabled": false} without
                              station.py --indicator

ORDER MATTERS. The dashboard buffers frame/heatmap/report and commits the record when
/score arrives, so score is always published last for a given board.

The browser can only speak MQTT over WebSocket, so mosquitto needs a websockets
listener - see PI_SETUP.md. Port 1883 alone will not work no matter what the code does.
"""

import base64
import json
import os
import time

import numpy as np

try:
    import cv2
except ImportError:                       # pragma: no cover - cv2 is always present on the Pi
    cv2 = None

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

PASS_LINE = 1.0             # the fused score is normalised, so this never changes

# Nine zones, row-major from the top-left, matching the dashboard's wording.
ZONES = ["top-left", "top-centre", "top-right",
         "mid-left", "centre",     "mid-right",
         "bottom-left", "bottom-centre", "bottom-right"]

# Plain words for the registration / contrast failure codes inference_onnx returns,
# so the operator is told what to do rather than handed an identifier.
INVALID_WORDS = {
    "few_keypoints": "too little texture found - is the board in view and in focus?",
    "few_matches":   "the board does not match the reference - wrong board or wrong side up?",
    "ransac_failed": "no consistent alignment found - re-seat the board",
    "few_inliers":   "alignment too weak - re-seat the board and hold it still",
    "reflection":    "the image looks mirrored - check the board orientation",
    "anisotropic":   "the board looks stretched - is it lying flat?",
    "scale":         "the board is too near or too far from the camera",
    "perspective":   "the board is tilted - lay it flat under the camera",
    "low_contrast":  "alignment could not be confirmed - re-capture",
    "lighting":      "the light changed since calibration - check the lamp and for shadows",
    "unreadable":    "the photo could not be read",
    "no_board_box":  "no board found in the photo - is one on the rig?",
    "unknown_product": "the board was found but it is not a product this station knows",
}

_client = None
_prefix = "inspection"
_queue = []                 # (topic, payload, qos, retain) held while the broker is away
_QUEUE_MAX = 100
_connected = False
_last_status = 0.0
_last_auto = None
_cfg = {}


# ====================================================
# Derived report
#
# None of this needs a second model. Location is where the most anomalous patches
# actually are in the worst mode's distance map; severity is how far the fused score
# sits past the pass line. The band edges are operational POLICY, not a measurement -
# they decide when a board is worth reworking rather than scrapping - so they are a
# config key a production engineer is meant to tune.
#
# Default bands are in units of the pass line. On the 2026-09-21 device run the
# weakest defect sat at 1.190 (margin +0.19 -> medium) and the strongest near 1.55
# (+0.55 -> high); the highest good board was 0.774, well clear of either.
# ====================================================
DEFAULT_BANDS = (0.15, 0.35)


def top_cell(dmap, top_k):
    """Which ninth of the board the top-k most anomalous patches fall in.

    The detector's maps carry NaN on edge rings and on patches the registration did not
    cover, so those are excluded before ranking rather than left to sort arbitrarily.
    """
    try:
        d = np.asarray(dmap, np.float64)
        flat = d.reshape(-1)
        ok = np.flatnonzero(np.isfinite(flat))
        if ok.size == 0:
            return 4
        k = max(1, min(int(top_k), ok.size))
        idx = ok[np.argpartition(flat[ok], -k)[-k:]]
        ys, xs = np.unravel_index(idx, d.shape)
        w = flat[idx] - flat[idx].min() + 1e-9      # weight by how anomalous each patch is
        cy = float((ys * w).sum() / w.sum())
        cx = float((xs * w).sum() / w.sum())
        g = d.shape[0]
        row = min(2, max(0, int(cy / (g / 3.0))))
        col = min(2, max(0, int(cx / (g / 3.0))))
        return row * 3 + col
    except Exception:
        return 4                                    # centre: "somewhere on the board"


def derive_report(score, dmap=None, top_k=5, bands=DEFAULT_BANDS):
    """location / severity / action / confidence, all from what the detector already produced.

    Defect TYPE is deliberately absent: this is a one-class anomaly model, so it can say
    where and how far a patch is from normal, but not which named defect class it is.
    """
    try:
        lo, hi = float(bands[0]), float(bands[1])
        margin = float(score) - PASS_LINE
        if margin <= 0:     severity, action = "none",   "pass"
        elif margin < lo:   severity, action = "low",    "pass-with-note"
        elif margin < hi:   severity, action = "medium", "rework"
        else:               severity, action = "high",   "scrap"
        # saturates at 2x the high band edge, so "confident" means "clearly past the line"
        confidence = min(0.99, 0.5 + abs(margin) / max(hi * 2.0, 1e-6) * 0.49)
        cell = top_cell(dmap, top_k) if dmap is not None else 4
        return {"type": "Anomaly (unclassified)", "location": ZONES[cell], "cell": cell,
                "severity": severity, "action": action, "confidence": round(confidence, 3),
                "margin": round(margin, 4)}
    except Exception:
        return {"type": "Anomaly (unclassified)", "location": "centre", "cell": 4,
                "severity": "none", "action": "pass", "confidence": 0.5, "margin": 0.0}


# ====================================================
# Encoding
# ====================================================
def _jpeg_b64(img_bgr, max_px, quality):
    """BGR ndarray -> base64 JPEG string, downscaled for transport."""
    if cv2 is None or img_bgr is None:
        return None
    try:
        h, w = img_bgr.shape[:2]
        if max(h, w) > max_px:
            s = max_px / float(max(h, w))
            img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return base64.b64encode(buf).decode("ascii") if ok else None
    except Exception:
        return None


# ====================================================
# Connection
# ====================================================
def _on_connect(client, userdata, flags, rc, properties=None):
    global _connected
    _connected = (rc == 0)
    if not _connected:
        print(f"[mqtt] refused by broker (rc={rc})")
        return
    print(f"[mqtt] connected, {len(_queue)} queued message(s) to flush")
    while _queue:                               # drain in the order they were produced
        topic, payload, qos, retain = _queue.pop(0)
        try:
            client.publish(topic, payload, qos=qos, retain=retain)
        except Exception:
            break


def _on_disconnect(client, userdata, rc, properties=None, reason=None):
    global _connected
    _connected = False
    print("[mqtt] disconnected - inspections continue, results will be queued")


def connect(settings=None):
    """Start the client. Returns True if the attempt began, False if MQTT is unavailable.

    `settings` is a plain dict: broker_host, broker_port, topic_prefix, client_id,
    snapshot_px, snapshot_quality, severity_bands, status_period_s. All optional.
    Non-blocking: connect_async + loop_start means a dead broker costs nothing at
    startup and reconnects on its own once it comes back.
    """
    global _client, _prefix, _cfg
    _cfg = dict(settings or {})
    _prefix = _cfg.get("topic_prefix", "inspection")
    if mqtt is None:
        print("[mqtt] paho-mqtt not installed - dashboard publishing disabled "
              "(sudo apt install python3-paho-mqtt)")
        return False
    host = _cfg.get("broker_host", "localhost")
    port = int(_cfg.get("broker_port", 1883))
    try:
        try:                                     # paho 2.x
            _client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=_cfg.get("client_id", "fyp-pi"))
        except AttributeError:                   # paho 1.x
            _client = mqtt.Client(client_id=_cfg.get("client_id", "fyp-pi"))
        _client.on_connect = _on_connect
        _client.on_disconnect = _on_disconnect
        _client.reconnect_delay_set(min_delay=1, max_delay=30)
        _client.connect_async(host, port, keepalive=60)
        _client.loop_start()
        print(f"[mqtt] publishing to {host}:{port} under '{_prefix}/'")
        return True
    except Exception as e:
        print(f"[mqtt] could not start client: {e}")
        _client = None
        return False


def disconnect():
    try:
        if _client:
            _client.loop_stop()
            _client.disconnect()
    except Exception:
        pass


def _send(topic, payload, qos=1, retain=False):
    """Publish, or queue if the broker is away. Never raises."""
    full = f"{_prefix}/{topic}"
    if _client is None:
        return
    try:
        if _connected:
            _client.publish(full, payload, qos=qos, retain=retain)
            return
    except Exception:
        pass
    if len(_queue) >= _QUEUE_MAX:
        _queue.pop(0)                            # drop the oldest; recent boards matter more
    _queue.append((full, payload, qos, retain))


def _num(v, nd=4):
    """JSON-safe number: NaN / inf / numpy scalars become plain floats or null."""
    try:
        if v is None:
            return None
        f = float(v)
        return round(f, nd) if np.isfinite(f) else None
    except Exception:
        return None


# ====================================================
# The things the Pi publishes
# ====================================================
def publish_config(model_cfg, threads=None, tile=None, n_refs=None):
    """Retained, so a browser opening later still learns what the detector is set to.

    `model_cfg` is the pi_config.json dict that inference_onnx.Model loaded.
    """
    try:
        sc = model_cfg.get("scoring", {})
        cal = sc.get("calibration")
        scale = sc.get("threshold_scale_device")
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "image_size": model_cfg.get("image_size"),
            "grid": model_cfg.get("grid"),
            "top_k": sc.get("top_k"),
            "modes": list(sc.get("modes", [])),
            "thresholds_raw": {m: _num(v, 5) for m, v in sc.get("thresholds", {}).items()},
            "threshold": PASS_LINE,
            "thr_src": (f"device calibration x{float(scale):.3f}" if scale
                        else "A3 = max(leave-one-out) per mode"),
            "calibrated_on": (cal or {}).get("boards"),
            "references": n_refs,
            # a Hailo export inherits the DINOv3 config's "precision": "fp32", so name the
            # backbone from its own `backbone` block rather than trusting that key
            "precision": ("hailo-8 int8" if model_cfg.get("backbone", {}).get("kind") == "hailo"
                          else model_cfg.get("precision", "fp32")),
            "backbone": ("WideResNet-50-2 · layer3 · Hailo-8"
                         if model_cfg.get("backbone", {}).get("kind") == "hailo"
                         else "DINOv3-S/16 · layers 9+11 · CPU"),
            "model": os.path.basename(str(model_cfg.get("onnx", ""))),
            "frame_mode": model_cfg.get("frame", {}).get("mode"),
            "min_inliers": model_cfg.get("registration", {}).get("min_inliers"),
            "threads": threads, "tile": tile,
        }
        _send("config", json.dumps(payload), qos=1, retain=True)
    except Exception as e:
        print(f"[mqtt] config publish skipped: {e}")


def _find_reference_image(base, export_dir, search_dirs, max_dirs=4000):
    """Where the five reference photos actually live, in the order worth trying.

    The export does not carry them - it only writes template.png for the anchor - so they
    are looked up by the basename pi_config.json recorded. Dropping copies in
    <export>/references/ is the arrangement that survives re-exports; the dataset walk is
    the convenience for a Pi that still has the capture folders.
    """
    if not base:
        return None
    for p in (os.path.join(export_dir or "", "references", base),
              os.path.join(export_dir or "", base)):
        if os.path.isfile(p):
            return p
    seen = 0
    for root in search_dirs or ():
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            seen += 1
            if seen > max_dirs:            # a mis-set root must not stall start-up
                return None
            if base in filenames:
                return os.path.join(dirpath, base)
    return None


def _thumb_b64(img_bgr, longest=360, quality=85):
    """A reference photo small enough to sit on a retained topic (~25 kB each)."""
    if cv2 is None or img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]
    if max(h, w) > longest:
        k = longest / float(max(h, w))
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * k)), max(1, int(h * k))),
                             interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return base64.b64encode(buf).decode() if ok else None


def publish_references(model_cfg, support_valid=None, export_dir=None, template=None,
                       search_dirs=("dataset",)):
    """Retained: the five normal boards the detector was taught from, as pictures.

    Nothing is re-derived on the device. pi_config.json already records which files became
    the reference set, that every one of them registered onto the anchor, and each one's
    leave-one-out score - the check that two references are not the same board shot twice,
    since a duplicate scores near zero against the others and teaches nothing new.
    `support_valid` is support_valid.npy, True where that reference reaches a patch after
    being warped onto the anchor, so its mean is the share of the board it contributes.

    The thumbnails are the point of the card, and they are best-effort: a reference whose
    file cannot be found still publishes its name and its numbers rather than being hidden.
    """
    try:
        export_dir = export_dir or ""
        files = [str(f) for f in model_cfg.get("supports", [])]
        anchor = str(model_cfg.get("anchor", "") or "")
        checks = model_cfg.get("setup_checks", {}) or {}
        loo = list(checks.get("loo_scores", []) or [])
        registers = checks.get("every_support_registers")
        min_loo = 0.01            # the export's own duplicate-reference rule

        cover, union, grid = [], None, None
        if support_valid is not None:
            v = np.asarray(support_valid).astype(bool)
            if v.ndim == 3:
                grid = int(v.shape[1])
                cover = [float(m.mean()) for m in v]
                union = float(v.any(axis=0).mean())

        # rebuild_bank.py keeps template.png pinned to the ORIGINAL export's support 0, so
        # after a re-capture the anchor is not one of the five any more. Saying "ANCHOR" on a
        # board that is not the coordinate frame would be worse than saying nothing.
        anchor_in_set = bool(anchor) and anchor in files

        refs, found = [], 0
        for i in range(len(files) or len(loo) or 0):
            name = files[i] if i < len(files) else f"reference {i + 1}"
            is_anchor = anchor_in_set and name == anchor
            path = _find_reference_image(name, export_dir, search_dirs)
            img = cv2.imread(path) if (path and cv2 is not None) else None
            # the anchor is the one picture the export always carries
            if img is None and is_anchor and template is not None:
                img, path = template, os.path.join(export_dir, "template.png")
            thumb = _thumb_b64(img)
            if thumb:
                found += 1
            distinct = _num(loo[i], 4) if i < len(loo) else None
            refs.append({
                "i": i + 1,
                "file": name,
                "anchor": is_anchor,
                "loo": distinct,
                "coverage": _num(cover[i], 4) if i < len(cover) else None,
                "thumb": thumb,
                "source": os.path.relpath(path) if path else None,
                # unknown is not failed: an older export without loo_scores still shows green
                "ok": (distinct is None or distinct >= min_loo) and registers is not False,
            })

        rebuilt = model_cfg.get("rebuilt_with") or None
        ok = bool(refs) and all(r["ok"] for r in refs) and registers is not False
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n": len(refs),
            "anchor": anchor or None,
            "all_register": registers,
            "min_loo": min_loo,
            "grid": grid,
            "union_coverage": _num(union, 4) if union is not None else None,
            # a rebuilt bank is younger than the export it came from, and `created` would
            # otherwise date this reference set to the boards it replaced
            "built": (rebuilt or {}).get("at") or model_cfg.get("created"),
            "rebuilt": bool(rebuilt),
            "template": ({"file": anchor, "in_set": anchor_in_set} if anchor else None),
            "images": found,
            "integrity": "READY" if ok else "CHECK",
            "refs": refs,
        }
        _send("references", json.dumps(payload), qos=1, retain=True)
        if found < len(refs):
            print(f"[mqtt] reference photos: {found}/{len(refs)} found - put the missing ones "
                  f"in {os.path.join(export_dir, 'references')}/ to show them on the dashboard")
    except Exception as e:
        print(f"[mqtt] references publish skipped: {e}")


def publish_inspection(res, frame_bgr=None, heat_bgr=None, dmap=None, capture=None):
    """One board. `res` is the dict from Model.inspect() with "_maps" already removed.

    frame_bgr  the registered board, or the upright frame that failed to register
    heat_bgr   the worst mode's distance map over the registered board (scored boards only)
    dmap       that distance map itself, for the location of the defect
    capture    optional {"lux":..,"exposure_us":..,"gain":..} from the camera metadata
    """
    if _client is None:
        return
    try:
        # 768 is the canonical warp's own size - the detector never sees more detail than
        # this, so sending more would be invented pixels, and sending less (the old 480)
        # threw away a third of the evidence image the heatmap is read against.
        snap_px = int(_cfg.get("snapshot_px", 768))
        quality = int(_cfg.get("snapshot_quality", 90))
        top_k = int(_cfg.get("top_k", 5))
        bands = _cfg.get("severity_bands", DEFAULT_BANDS)

        verdict = res.get("verdict", "INVALID")
        score = _num(res.get("score"))

        b64 = _jpeg_b64(frame_bgr, snap_px, quality)
        if b64:
            _send("frame", b64, qos=1)
        if heat_bgr is not None:
            hb = _jpeg_b64(heat_bgr, snap_px, quality)
            if hb:
                _send("heatmap", hb, qos=1)

        if score is not None:
            report = derive_report(score, dmap, top_k, bands)
        else:
            report = {"type": "Not measured", "location": "-", "cell": 4,
                      "severity": "none", "action": "re-capture", "confidence": 0.0,
                      "margin": 0.0}
        _send("report", json.dumps(report), qos=1)

        # --- score LAST: this is what commits the record on the dashboard
        ms = {k: _num(v, 1) for k, v in (res.get("ms") or {}).items()}
        reason = res.get("reason", "") or ""
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "file": res.get("file"),
            "result": verdict,
            "score": score,
            "threshold": PASS_LINE,
            "per_mode": {m: _num(v) for m, v in (res.get("per_mode") or {}).items()},
            "worst_mode": res.get("worst_mode"),
            # which product the router decided this is; absent on a single-product station
            "product": res.get("product"),
            "product_key": res.get("product_key"),
            "product_conf": _num(res.get("product_conf"), 3),
            "reason": reason,
            "reason_text": INVALID_WORDS.get(reason, reason),
            "action": res.get("action", ""),
            "inliers": res.get("inliers"), "kp": res.get("kp"), "good": res.get("good"),
            "resid_patches": _num(res.get("resid_patches"), 3),
            "contrast": _num(res.get("contrast")),
            "corners_found": res.get("corners_found"),
            "box_frac": _num(res.get("box_frac"), 3),
            "times": {k: v for k, v in ms.items() if k != "total"},
            "t_total": ms.get("total"),
            "capture": capture or {},
        }
        _send("score", json.dumps(payload), qos=1)
    except Exception as e:
        # A dashboard problem must never stop the line.
        print(f"[mqtt] inspection publish skipped: {e}")


def publish_auto(state, left=None, total=None):
    """The automatic trigger's countdown: state is settling / capturing / locked / idle.

    Not retained and QoS 0 on purpose: it is a live cue, and a stale countdown left on the
    broker would tell a browser opening tomorrow that a photo is about to be taken. Repeats
    are dropped, so a station sitting idle sends nothing.
    """
    global _last_auto
    if _client is None:
        return
    key = (state, left, total)
    if key == _last_auto:
        return
    _last_auto = key
    try:
        _send("auto", json.dumps({"state": state, "left": left, "total": total}), qos=0)
    except Exception:
        pass


def publish_indicator(snapshot):
    """indicator.Indicator.snapshot(), or {"enabled": False}. Retained, so a page opened
    later sees the lamp that is lit now; QoS 0, because only the newest state matters.
    Called from the indicator's own thread: paho's publish() is thread-safe."""
    try:
        _send("indicator", json.dumps(snapshot), qos=0, retain=True)
    except Exception as e:
        print(f"[mqtt] indicator publish skipped: {e}")


# ====================================================
# Device health
# ====================================================
def _read_first(path, cast=str, default=None):
    try:
        with open(path) as f:
            return cast(f.read().strip())
    except Exception:
        return default


def _cpu_temp():
    v = _read_first("/sys/class/thermal/thermal_zone0/temp", float)
    return round(v / 1000.0, 1) if v is not None else None


def _throttled():
    try:
        import subprocess
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=2).stdout.strip()
        return out.split("=", 1)[1] if "=" in out else out
    except Exception:
        return None


def _mem_pct():
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k] = float(v.split()[0])
        total, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
        return round(100.0 * (total - avail) / total, 1) if total else None
    except Exception:
        return None


def _disk_pct(path="/"):
    try:
        st = os.statvfs(path)
        used = (st.f_blocks - st.f_bfree) / float(st.f_blocks)
        return round(used * 100.0, 1)
    except Exception:
        return None


def publish_status(force=False):
    """Retained device health. Rate-limited, so it is safe to call from any loop."""
    global _last_status
    if _client is None:
        return
    period = float(_cfg.get("status_period_s", 10))
    now = time.time()
    if not force and now - _last_status < period:
        return
    _last_status = now
    try:
        payload = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "cpu_temp": _cpu_temp(), "throttled": _throttled(),
                   "load1": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None,
                   "mem_pct": _mem_pct(), "disk_pct": _disk_pct()}
        _send("status", json.dumps(payload), qos=0, retain=True)
    except Exception as e:
        print(f"[mqtt] status publish skipped: {e}")
