#!/usr/bin/env python3
"""indicator.py - local operator display for the station: a red/yellow/green traffic light
module and a 1.3" SH1106 OLED (I2C), both on the Pi.

The PLC outputs in station.py (BCM 17 OK, BCM 27 NG pulse, BCM 22 trigger) are NOT touched.
This is a separate, human-facing output: the PLC gets a 0.25 s NG pulse, while a person needs
the red light to stay on until the next board arrives.

Everything here is optional and can never stop an inspection:
  * station.py only puts a message on a queue and returns at once, so the I2C writes run on
    this module's own thread and add nothing to the cycle time;
  * if gpiozero, luma.oled or the hardware is missing, that part prints one warning and
    switches itself off; the LEDs and the OLED fail independently.

Wiring (Pi 5, physical pin numbers):
    OLED   VCC -> 1 (3.3 V)   GND -> 6   SCL -> 5 (GPIO3)   SDA -> 3 (GPIO2)
    Light  G   -> 29 (GPIO5)  Y   -> 31 (GPIO6)   R -> 33 (GPIO13)   GND -> 34
    Buzzer I/O -> 35 (GPIO19) VCC -> 17 (3.3 V)   GND -> 39     (active buzzer MODULE)

States:
    BOOT      all three LEDs flash once (lamp test)      "BOOT" + export name    short chirp
    READY     LEDs off                                   "READY" + counts
    BUSY      yellow blinks                              "INSPECTING"
    OK        green steady until the next board          big "OK" + score
    NG        red steady until the next board            big "NG" (inverted) + score   beeps
    INVALID   yellow steady                              "INVALID" + reason
    HOLD      yellow steady                              "ON HOLD" + why
The buzzer sounds ONLY on NG (plus the boot chirp that proves it is wired).

Optional block in pi_config.json (every key has a default):
    "indicator": {"pin_green": 5, "pin_yellow": 6, "pin_red": 13,
                  "pin_buzzer": 19, "buzzer_active_high": true, "buzzer_beeps": 3,
                  "i2c_port": 1, "i2c_address": 60, "driver": "sh1106", "rotate": 0}
(60 is 0x3C. Use "driver": "ssd1306" only for a 0.96" SSD1306 module.
 "pin_buzzer": null switches the buzzer off. A module marked "low level trigger" beeps when
 its I/O is LOW: set "buzzer_active_high": false, or it will sound all the time.)

Install on the Pi (inside the venv):  pip install luma.oled
"""
import queue
import threading
import time

W, H = 128, 64
DEFAULTS = {"pin_green": 5, "pin_yellow": 6, "pin_red": 13,
            "pin_buzzer": 19, "buzzer_active_high": True, "buzzer_beeps": 3,
            "i2c_port": 1, "i2c_address": 0x3C, "driver": "sh1106", "rotate": 0}
BEEP_ON_S, BEEP_OFF_S = 0.15, 0.10    # 3 beeps = 0.75 s, inside the 1 s a verdict is held
FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf")
OLED_INIT_ATTEMPTS = 5          # init = ~30 writes; a 2% NACK rate fails it ~45% of the time
OLED_WRITE_ATTEMPTS = 3         # redraws of one frame before it counts as failed
OLED_MAX_FAILS = 5              # consecutive failed frames before the OLED is switched off
RESULT_STATES = ("OK", "NG", "INVALID")
LED_PATTERN = {"BUSY": {"Y": "blink"}, "OK": {"G": "on"}, "NG": {"R": "on"},
               "INVALID": {"Y": "on"}, "HOLD": {"Y": "on"}}          # anything else (BOOT after its test, READY, OFF): all off
RESULT_MIN_S = 1.0              # a verdict stays visible at least this long, even in --dir replay
REASONS = {"lighting": "light changed", "no_board_box": "no board found",
           "low_contrast": "low contrast", "unreadable": "photo unreadable"}


# ---------------------------------------------------------------- drawing (pure, testable)
def _font(size):
    from PIL import ImageFont
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)       # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _fit(draw, text, max_w, sizes=(30, 26, 22, 18, 14)):
    """Largest font from `sizes` in which `text` fits `max_w` pixels."""
    for s in sizes:
        f = _font(s)
        if draw.textlength(text, font=f) <= max_w:
            return f
    return _font(sizes[-1])


def _counts(c):
    return f"OK {c['OK']}  NG {c['NG']}  INV {c['INVALID']}"


def render(state, info=None, counts=None):
    """One 128x64 1-bit frame for a state. Pure function, so it can be checked as a PNG on
    any machine (indicator_test.py --png) without the display attached."""
    from PIL import Image, ImageDraw
    info = info or {}
    counts = counts or {"OK": 0, "NG": 0, "INVALID": 0}
    inverted = state == "NG"
    bg, fg = (1, 0) if inverted else (0, 1)
    img = Image.new("1", (W, H), bg)
    d = ImageDraw.Draw(img)
    small = _font(11)

    if state in ("OK", "NG"):
        big = _fit(d, state, W)
        d.text((0, -2), state, font=big, fill=fg)
        if info.get("score") is not None:
            d.text((62, 2), f"{info['score']:.2f}", font=_font(14), fill=fg)
            d.text((62, 18), "pass <= 1.00", font=_font(9), fill=fg)
        line2 = []
        if info.get("seconds") is not None:
            line2.append(f"{info['seconds']:.1f} s")
        if info.get("number") is not None:
            line2.append(f"#{info['number']}")
        d.text((0, 36), "   ".join(line2), font=small, fill=fg)
        d.text((0, 51), _counts(counts), font=small, fill=fg)
    elif state == "INVALID":
        d.text((0, 0), "INVALID", font=_fit(d, "INVALID", W, (22, 18, 14)), fill=fg)
        reason = REASONS.get(info.get("reason"), str(info.get("reason") or "not measured"))
        d.text((0, 26), reason[:21], font=small, fill=fg)
        d.text((0, 39), "re-capture board", font=small, fill=fg)
        d.text((0, 51), _counts(counts), font=small, fill=fg)
    elif state == "BUSY":
        d.text((0, 6), "INSPECTING", font=_fit(d, "INSPECTING", W, (18, 16, 14)), fill=fg)
        if info.get("number") is not None:
            d.text((0, 32), f"board #{info['number']}", font=small, fill=fg)
        d.text((0, 51), _counts(counts), font=small, fill=fg)
    elif state == "ENROL":
        d.text((0, 2), "ENROL", font=_fit(d, "ENROL", W, (26, 22)), fill=fg)
        d.text((0, 33), str(info.get("label") or "teaching a product")[:21], font=small, fill=fg)
        d.text((0, 48), "NOT inspecting", font=small, fill=fg)
    elif state == "HOLD":
        d.text((0, 0), "ON HOLD", font=_fit(d, "ON HOLD", W, (22, 18, 14)), fill=fg)
        d.text((0, 26), str(info.get("reason") or "")[:21], font=small, fill=fg)
        d.text((0, 39), "NOT inspecting", font=small, fill=fg)
        d.text((0, 51), _counts(counts), font=small, fill=fg)
    elif state == "BOOT":
        d.text((0, 4), "BOOT", font=_font(22), fill=fg)
        d.text((0, 34), str(info.get("label") or "")[:21], font=small, fill=fg)
        d.text((0, 48), "lamp test", font=small, fill=fg)
    else:                                               # READY
        d.text((0, 2), "READY", font=_fit(d, "READY", W, (26, 22)), fill=fg)
        if info.get("label"):
            d.text((0, 33), str(info["label"])[:21], font=small, fill=fg)
        d.text((0, 51), _counts(counts), font=small, fill=fg)
    return img


def _png_b64(img):
    """The exact OLED frame for the dashboard: 1-bit 128x64 PNG, a few hundred bytes."""
    import base64
    import io
    buf = io.BytesIO()
    img.convert("1").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- hardware
class Indicator:
    """Traffic light + OLED. Every public method only enqueues and returns."""

    def __init__(self, enabled, cfg=None, label="", on_change=None):
        self.enabled = bool(enabled)
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.label = label
        self.on_change = on_change          # called with snapshot() after every change, on this thread
        self.leds = None
        self.oled = None
        self.buzzer = None
        self.counts = {"OK": 0, "NG": 0, "INVALID": 0}
        self.n = 0
        self._q = queue.Queue()
        self._thread = None
        self._state = "OFF"
        self._oled_present = False          # True once init succeeded, even if later switched off
        self._oled_errors = 0               # failed frames since start
        self._png = None                    # the last frame sent to the OLED, base64 PNG
        self._ng_beeps = 0
        self._last_beep = None
        self._buzzer_disabled = self.cfg.get("pin_buzzer") is None
        if not self.enabled:
            return
        self._open_leds()
        self._open_buzzer()
        self._open_oled()
        self._oled_present = self.oled is not None
        if self.leds is None and self.oled is None and self.buzzer is None:
            print("[indicator] no LED, buzzer or OLED available - indicator off")
            self.enabled = False
            return
        self._state = "READY"
        self._notify()
        self._thread = threading.Thread(target=self._run, name="indicator", daemon=True)
        self._thread.start()

    # ------------------------------------------------ what the dashboard sees
    def snapshot(self):
        """The COMMANDED state: what the Pi told each part to do. There is no sensor on the
        LEDs or the buzzer, so a dead bulb would not show here; only OLED write errors are
        actually observed (an I2C NACK)."""
        c = self.cfg
        if self.oled is not None:
            oled = "ok"
        elif self._oled_present:
            oled = "failed"                 # was working, switched off after repeated errors
        else:
            oled = "absent"
        return {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "enabled": self.enabled,
            "state": self._state,
            "leds": LED_PATTERN.get(self._state, {}) if self.leds else None,
            "light": {"status": "ok" if self.leds else "absent",
                      "pins": {"G": c["pin_green"], "Y": c["pin_yellow"], "R": c["pin_red"]}},
            "oled": {"status": oled, "driver": c["driver"],
                     "address": f"0x{int(c['i2c_address']):02X}",
                     "errors": self._oled_errors,
                     "png": self._png if self.oled is not None else None},
            "buzzer": {"status": ("disabled" if self._buzzer_disabled else
                                  "ok" if self.buzzer is not None else "absent"),
                       "pin": c.get("pin_buzzer"), "beeps": int(c["buzzer_beeps"]),
                       "ng_alarms": self._ng_beeps, "last": self._last_beep},
            "counts": dict(self.counts),
        }

    def _notify(self):
        if self.on_change is not None:
            try:
                self.on_change(self.snapshot())
            except Exception as e:
                print(f"[indicator] state publish failed ({e})")

    def _open_leds(self):
        try:
            from gpiozero import LED                     # lgpio backend on a Pi 5
            c = self.cfg
            self.leds = {"G": LED(c["pin_green"]), "Y": LED(c["pin_yellow"]), "R": LED(c["pin_red"])}
            print(f"[indicator] traffic light on BCM G{c['pin_green']} Y{c['pin_yellow']} R{c['pin_red']}")
        except Exception as e:
            print(f"[indicator] traffic light unavailable ({e})")
            self.leds = None

    def _open_buzzer(self):
        c = self.cfg
        if c.get("pin_buzzer") is None:
            print("[indicator] buzzer off (pin_buzzer is null)")
            return
        try:
            from gpiozero import Buzzer
            self.buzzer = Buzzer(int(c["pin_buzzer"]), active_high=bool(c["buzzer_active_high"]),
                                 initial_value=False)
            print(f"[indicator] buzzer on BCM {c['pin_buzzer']} (NG only, "
                  f"active {'high' if c['buzzer_active_high'] else 'low'})")
        except Exception as e:
            print(f"[indicator] buzzer unavailable ({e})")
            self.buzzer = None

    def _beep(self, n, on_time=BEEP_ON_S, off_time=BEEP_OFF_S):
        if self.buzzer is not None and n > 0:
            self.buzzer.beep(on_time=on_time, off_time=off_time, n=n, background=True)

    def _open_oled(self, attempts=OLED_INIT_ATTEMPTS):
        """The init sequence is ~30 I2C writes and one NACK aborts it, so a marginal
        jumper fails it often. Retry a few times before giving up."""
        try:
            from luma.core.interface.serial import i2c
            from luma.oled import device as luma_dev
        except Exception as e:
            print(f"[indicator] OLED unavailable ({e}) - 'pip install luma.oled'")
            self.oled = None
            return
        c = self.cfg
        last = None
        for k in range(attempts):
            try:
                serial = i2c(port=int(c["i2c_port"]), address=int(c["i2c_address"]))
                cls = getattr(luma_dev, str(c["driver"]).lower())
                self.oled = cls(serial, width=W, height=H, rotate=int(c["rotate"]))
                print(f"[indicator] OLED {c['driver']} on i2c-{c['i2c_port']} "
                      f"0x{int(c['i2c_address']):02X}"
                      + (f" (after {k + 1} attempts - check the I2C wiring)" if k else ""))
                return
            except Exception as e:
                last = e
                time.sleep(0.2)
        print(f"[indicator] OLED unavailable after {attempts} attempts ({last}) - check wiring, "
              f"'i2cdetect -y 1'")
        self.oled = None

    # ------------------------------------------------ called from station.py
    def boot(self):
        self._put("BOOT", {"label": self.label})

    def ready(self):
        self._put("READY", {"label": self.label})

    def busy(self):
        self.n += 1
        self._put("BUSY", {"number": self.n})

    def enrol(self, label=None):
        """Held for enrolment: no board is being judged and the PLC outputs are cleared."""
        self._put("ENROL", {"label": label or self.label})

    def hold(self, reason):
        """The station cannot measure at all - the light is outside the band the references
        were taught under - so nothing is judged. It has to be visible: a held station still
        showing READY would let board after board pass the rig uninspected."""
        self._put("HOLD", {"reason": reason})

    def result(self, res):
        """res = the dict Model.inspect() returns (verdict, score, ms, reason)."""
        v = res.get("verdict")
        state = v if v in ("OK", "NG") else "INVALID"        # ERROR is shown as INVALID
        self.counts[state] += 1
        ms = res.get("ms") or {}
        self._put(state, {"score": res.get("score"), "reason": res.get("reason"),
                          "seconds": (sum(ms.values()) / 1000.0) if ms else None,
                          "number": self.n or None})

    def close(self):
        if not self.enabled:
            return
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=RESULT_MIN_S + 2.0)
        self._safe(self._all_off)
        if self.buzzer is not None:
            self._safe(self.buzzer.off)
        if self.oled is not None:
            self._safe(self.oled.clear)
        self._state, self._png = "OFF", None
        self._notify()                      # the dashboard must not keep showing a lit lamp

    # ------------------------------------------------ worker
    def _put(self, state, info):
        if self.enabled:
            self._q.put((state, dict(info), dict(self.counts)))

    @staticmethod
    def _plan(items):
        """From everything queued, what to show: the newest RESULT (never skipped, even if
        the next board's BUSY arrived right behind it, as in --dir replay), then the newest
        state after it. Older results and stale BUSY/READY are dropped, so a backlog never
        builds up behind the hold."""
        boot = [it for it in items if it[0] == "BOOT"][:1]        # the lamp test is never skipped
        items = [it for it in items if it[0] != "BOOT"]
        if not items:
            return boot
        last = max((i for i, it in enumerate(items) if it[0] in RESULT_STATES), default=None)
        if last is None:
            return boot + items[-1:]
        return boot + [items[last]] + items[last + 1:][-1:]

    def _run(self):
        hold_until = 0.0
        while True:
            items = [self._q.get()]
            while True:
                try:
                    items.append(self._q.get_nowait())
                except queue.Empty:
                    break
            stop = None in items
            if stop:
                items = items[:items.index(None)]
            for state, info, counts in self._plan(items) if items else []:
                if state not in RESULT_STATES:            # a result stays up >= RESULT_MIN_S
                    time.sleep(max(0.0, hold_until - time.time()))
                self._show(state, info, counts)
                if state in RESULT_STATES:
                    hold_until = time.time() + RESULT_MIN_S
            if stop:
                time.sleep(max(0.0, hold_until - time.time()))   # let the last result be seen
                return

    def _show(self, state, info, counts):
        if state == "NG":                                 # the ONLY verdict that sounds
            if self.buzzer is not None:
                self._ng_beeps += 1
                self._last_beep = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._safe(self._beep, int(self.cfg["buzzer_beeps"]))
        elif state == "BOOT":                             # one short chirp proves the wiring
            self._safe(self._beep, 1, 0.08, 0.0)
        self._safe(self._set_leds, state)
        self._state = state
        if self.oled is not None:
            try:
                img = render(state, info, counts)
            except Exception as e:                        # a drawing bug must not kill the thread
                print(f"[indicator] render failed ({e})")
                img = None
            if img is not None and self._draw(img) and self.on_change is not None:
                self._png = _png_b64(img)
        self._notify()

    def _draw(self, img):
        """A dropped write leaves a torn frame, so redraw the whole frame; switch the OLED
        off only after OLED_MAX_FAILS frames in a row could not be written at all."""
        frame = img.convert(self.oled.mode)
        for _ in range(OLED_WRITE_ATTEMPTS):
            try:
                self.oled.display(frame)
                self._oled_fails = 0
                return True
            except Exception as e:
                err = e
        self._oled_fails = getattr(self, "_oled_fails", 0) + 1
        self._oled_errors += 1
        print(f"[indicator] OLED write failed ({err}), {self._oled_fails}/{OLED_MAX_FAILS}")
        if self._oled_fails >= OLED_MAX_FAILS:
            print("[indicator] OLED off - check the I2C wiring")
            self.oled = None
        return False

    def _all_off(self):
        if self.leds:
            for led in self.leds.values():
                led.off()

    def _set_leds(self, state):
        if not self.leds:
            return
        g, y, r = self.leds["G"], self.leds["Y"], self.leds["R"]
        self._all_off()
        if state == "BOOT":
            for led in (r, y, g):                         # lamp test, 0.9 s, worker thread only
                led.on(); time.sleep(0.3); led.off()
        elif state == "BUSY":
            y.blink(on_time=0.2, off_time=0.2, background=True)
        elif state == "ENROL":
            # slow, so it does not read as BUSY: the line is held, not working
            y.blink(on_time=1.0, off_time=1.0, background=True)
        elif state == "OK":
            g.on()
        elif state == "NG":
            r.on()
        elif state == "INVALID":
            y.on()

    @staticmethod
    def _safe(fn, *a):
        try:
            fn(*a)
        except Exception as e:
            print(f"[indicator] {e}")
