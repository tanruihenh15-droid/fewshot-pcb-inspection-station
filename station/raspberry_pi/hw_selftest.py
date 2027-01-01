#!/usr/bin/env python3
"""hw_selftest.py - check every wired component of the station after re-wiring.

Run ON THE PI, inside the venv, from ~/yolo_project:
    python Raspi/hw_selftest.py                 # all tests, asks y/n after each one
    python Raspi/hw_selftest.py --only lamp oled
    python Raspi/hw_selftest.py --auto          # no questions, only software/I2C checks

Tests (pins = the station's, see station.py PIN_* and indicator.py):
    relay    OK relay  BCM17 (phys 11)  -> click + PLC input LED 0.00
             NG relay  BCM27 (phys 13)  -> click + PLC input LED 0.01
    lamp     green BCM5 (29), yellow BCM6 (31), red BCM13 (33), GND 34
    buzzer   BCM19 (35), GND 39
    oled     SH1106 on I2C-1 0x3C (SDA 3, SCL 5, VCC 1, GND 6) + 200 write stress test
    trigger  BCM22 (phys 15) input, PLC/button closes it to GND (14), waits 15 s
    camera   Picamera2 still -> hw_selftest_camera.jpg

Nothing here touches the model or pi_config.json. Do not run it while station.py is running
(both would claim the same GPIO pins).
"""
import argparse
import os
import sys
import time

PIN_OK, PIN_NG, PIN_TRIGGER = 17, 27, 22
PIN_G, PIN_Y, PIN_R = 5, 6, 13
PIN_BUZZER = 19
I2C_PORT, I2C_ADDR = 1, 0x3C
ALL_TESTS = ("relay", "lamp", "buzzer", "oled", "trigger", "camera")

RESULTS = []          # (name, "PASS"/"FAIL"/"SKIP", note)


def record(name, status, note=""):
    RESULTS.append((name, status, note))
    print(f"  -> {status}: {name}" + (f" ({note})" if note else ""))


def ask(question, auto):
    """Operator confirms what they saw/heard. In --auto mode the answer is unknown -> SKIP."""
    if auto:
        return None
    while True:
        a = input(f"  {question} [y/n/r=repeat] ").strip().lower()
        if a in ("y", "n", "r"):
            return a


def confirm_loop(name, action, question, auto):
    """Run action, ask; 'r' runs it again."""
    while True:
        action()
        a = ask(question, auto)
        if a is None:
            record(name, "SKIP", "ran, not confirmed (--auto)")
            return
        if a == "r":
            continue
        record(name, "PASS" if a == "y" else "FAIL")
        return


# ---------------------------------------------------------------- tests
def test_relay(args):
    print("\n[relay] OK relay BCM17 (phys 11), NG relay BCM27 (phys 13)")
    from gpiozero import DigitalOutputDevice
    for label, pin, plc in (("OK relay", PIN_OK, "0.00"), ("NG relay", PIN_NG, "0.01")):
        dev = DigitalOutputDevice(pin, initial_value=False)
        try:
            def pulse():
                print(f"  {label} ON for 2 s ...")
                dev.on(); time.sleep(2.0); dev.off()
            confirm_loop(f"{label} BCM{pin}", pulse,
                         f"Did the {label} click (and PLC input {plc} light, if connected)?",
                         args.auto)
        finally:
            dev.off(); dev.close()


def test_lamp(args):
    print("\n[lamp] traffic light G BCM5 (29), Y BCM6 (31), R BCM13 (33), GND 34")
    from gpiozero import LED
    for label, pin in (("green", PIN_G), ("yellow", PIN_Y), ("red", PIN_R)):
        led = LED(pin)
        try:
            def blink():
                print(f"  {label} ON 1.5 s ...")
                led.on(); time.sleep(1.5); led.off()
            confirm_loop(f"lamp {label} BCM{pin}", blink, f"Did ONLY the {label} light come on?",
                         args.auto)
        finally:
            led.off(); led.close()


def test_buzzer(args):
    print(f"\n[buzzer] BCM19 (35), active {'low' if args.buzzer_active_low else 'high'}")
    from gpiozero import Buzzer
    bz = Buzzer(PIN_BUZZER, active_high=not args.buzzer_active_low, initial_value=False)
    try:
        def beep():
            print("  3 beeps ...")
            bz.beep(on_time=0.15, off_time=0.10, n=3, background=False)
            bz.off()
        print("  (silence first: if it is ALREADY sounding now, the module is low-trigger ->"
              " rerun with --buzzer-active-low)")
        time.sleep(1.0)
        confirm_loop("buzzer BCM19", beep, "Heard 3 beeps, and silent before/after?", args.auto)
    finally:
        bz.off(); bz.close()


def test_oled(args):
    print(f"\n[oled] SH1106 on i2c-{I2C_PORT} 0x{I2C_ADDR:02X} (VCC 1, SDA 3, SCL 5, GND 6)")
    if not os.path.exists(f"/dev/i2c-{I2C_PORT}"):
        record("oled i2c bus", "FAIL", f"/dev/i2c-{I2C_PORT} missing - enable I2C in raspi-config")
        return
    # 1) is anything answering at 0x3C?
    try:
        from smbus2 import SMBus
        with SMBus(I2C_PORT) as bus:
            bus.write_quick(I2C_ADDR)
        record("oled detect 0x3C", "PASS")
    except ImportError:
        record("oled detect 0x3C", "SKIP", "smbus2 not installed - init below still tests it")
    except PermissionError:
        record("oled detect 0x3C", "FAIL", "permission denied - 'sudo usermod -aG i2c $USER', re-login")
        return
    except OSError as e:
        record("oled detect 0x3C", "FAIL", f"no reply ({e}) - check SDA/SCL/VCC/GND, 'i2cdetect -y 1'")
        return
    # 2) init + draw
    try:
        from luma.core.interface.serial import i2c
        from luma.core.render import canvas
        from luma.oled.device import sh1106
    except ImportError as e:
        record("oled draw", "FAIL", f"{e} - 'pip install luma.oled'")
        return
    dev, last = None, None
    for _ in range(5):
        try:
            dev = sh1106(i2c(port=I2C_PORT, address=I2C_ADDR))
            break
        except Exception as e:
            last = e
            time.sleep(0.2)
    if dev is None:
        record("oled init", "FAIL", f"{last} - wiring loose? (a loose jumper failed init before)")
        return
    record("oled init", "PASS")
    # 3) stress: 200 full frames; a loose wire shows up as write errors here
    errors = 0
    t0 = time.time()
    for i in range(200):
        try:
            with canvas(dev) as d:
                d.rectangle(dev.bounding_box, outline="white")
                d.text((8, 10), "HW SELFTEST", fill="white")
                d.text((8, 30), f"frame {i + 1}/200", fill="white")
        except Exception:
            errors += 1
    dt = time.time() - t0
    record("oled 200-frame stress", "PASS" if errors == 0 else "FAIL",
           f"{errors} write errors, {200 / dt:.0f} fps")
    with canvas(dev) as d:
        d.rectangle(dev.bounding_box, outline="white")
        d.text((20, 14), "OLED OK ?", fill="white")
        d.text((20, 34), "look at me", fill="white")
    a = ask("Is the OLED showing 'OLED OK ?' with a border, sharp and not garbled?", args.auto)
    record("oled picture", "SKIP" if a is None else ("PASS" if a == "y" else "FAIL"))
    try:
        dev.cleanup()           # clears and turns the panel off
    except Exception:
        pass


def test_trigger(args):
    print("\n[trigger] BCM22 (phys 15) input, pull-up: closing it to GND (14) = pressed")
    from gpiozero import Button
    btn = Button(PIN_TRIGGER)
    try:
        if btn.is_pressed:
            record("trigger idle", "FAIL", "already LOW at rest - shorted, or PLC contact stuck closed")
            return
        record("trigger idle", "PASS", "HIGH at rest")
        if args.auto:
            record("trigger press", "SKIP", "--auto")
            return
        print(f"  Now close the trigger (PLC output / short 15 to 14) within {args.trigger_wait:.0f} s ...")
        ok = btn.wait_for_press(timeout=args.trigger_wait)
        if not ok:
            record("trigger press", "FAIL", "no press seen")
            return
        t0 = time.time()
        btn.wait_for_release(timeout=args.trigger_wait)
        record("trigger press", "PASS", f"held {time.time() - t0:.2f} s")
    finally:
        btn.close()


def test_camera(args):
    print("\n[camera] Picamera2 still")
    try:
        from picamera2 import Picamera2
    except ImportError as e:
        record("camera", "FAIL", f"{e} - 'sudo apt install python3-picamera2', venv needs system packages")
        return
    if not Picamera2.global_camera_info():
        record("camera", "FAIL", "no camera detected - check the ribbon cable / 'rpicam-hello --list-cameras'")
        return
    cam = Picamera2()
    try:
        cam.configure(cam.create_still_configuration())
        cam.start()
        time.sleep(2.0)
        out = os.path.abspath("hw_selftest_camera.jpg")
        cam.capture_file(out)
        md = cam.capture_metadata()
        record("camera", "PASS", f"saved {out}, Lux {md.get('Lux', float('nan')):.1f}")
    except Exception as e:
        record("camera", "FAIL", str(e))
    finally:
        try:
            cam.stop(); cam.close()
        except Exception:
            pass


TESTS = {"relay": test_relay, "lamp": test_lamp, "buzzer": test_buzzer,
         "oled": test_oled, "trigger": test_trigger, "camera": test_camera}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=ALL_TESTS, help="run only these tests")
    ap.add_argument("--skip", nargs="+", choices=ALL_TESTS, default=[], help="skip these tests")
    ap.add_argument("--auto", action="store_true", help="no y/n questions (outputs still fire)")
    ap.add_argument("--buzzer-active-low", action="store_true", help="for a low-level-trigger module")
    ap.add_argument("--trigger-wait", type=float, default=15.0, help="seconds to wait for a trigger press")
    args = ap.parse_args()

    names = [t for t in (args.only or ALL_TESTS) if t not in args.skip]
    print("Station hardware self-test:", ", ".join(names))
    print("Make sure station.py is NOT running.")
    for n in names:
        try:
            TESTS[n](args)
        except KeyboardInterrupt:
            print("\n  interrupted")
            record(n, "SKIP", "Ctrl-C")
            break
        except Exception as e:
            record(n, "FAIL", f"{type(e).__name__}: {e}")

    print("\n================ SUMMARY ================")
    for name, status, note in RESULTS:
        print(f"  {status:4}  {name:28} {note}")
    fails = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"  {fails} FAIL, {sum(1 for _, s, _ in RESULTS if s == 'PASS')} PASS, "
          f"{sum(1 for _, s, _ in RESULTS if s == 'SKIP')} SKIP")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
