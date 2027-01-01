# Board Inspection Runbook

**Tan Rui Heng (B122320146) · UTeM FYP · AIoT industrial anomaly detection**

Everything needed to take the system from "code on a laptop" to "plug the Pi in and it works",
with the reason behind each step. Read Part A once; use Part B daily.

*Updated 2026-10-03. Detector: the 2026-09-21 `inference_onnx.py` against the `pi_export_new` export.*

> **Export folder.** Every command below says `--export pi_export_new`. The earlier export was
> `pi_export_v3` (the one validated on the Pi on 2026-09-21: 0 FP out of 29 normals, 15/15 defects).
> If `pi_export_new` has a different reference bank or different thresholds, those numbers do not
> carry over - re-run the held-out set before quoting them.

---

## 1. What this system is

The detector already works and has been validated on the Pi. This document is about the
**IoT layer** wrapped around it: the part that makes results visible, reviewable and defensible.

### 1.1 The detector (validated, not modified by anything here)

```
photo -> YOLO board box -> board colour mask -> four corners -> upright frame
      -> SIFT onto the template (gated: inliers, scale, tilt, reflection, contrast)
      -> DINOv3-S/16 -> each patch vs the SAME position on the references, +-R patches
      -> per mode (R1, R2, R3): top-K mean distance / that mode's own threshold
      -> fused score = the largest of them -> NG above 1.0
```

**Three outcomes, not two:**

| Verdict | Meaning | What the line does |
|---|---|---|
| **OK** | measured, fused score <= 1.0 | pass |
| **NG** | measured, fused score > 1.0 | reject |
| **INVALID** | could not be registered, so **not measured** | ask for another photo |

INVALID is not a defect. Calling an unmeasured board NG would be a guess, and so would calling it OK.

Measured on the Pi, 2026-09-21 (768 px, fp32, 4 threads, tile 6, modes R1+R2+R3):
held-out normals **0 FP out of 28**, normal max **0.774**; defects **15/15**, defect min
**1.190**; margin **+0.416**; median **6087 ms** per board; `get_throttled` stayed `0x0`.

### 1.2 The station, deliberately separate from the detector

```
station.py ─┬─ camera (locked settings) ─> JPEG q95 file ─> inference_onnx.Model.inspect()
            │                                                      │
            ├─ MJPEG :8090 ──────────────────────> browser  <──────┤ MQTT (mosquitto :9001)
            └─ GPIO ──> PLC  <─────────────────────────────────────┘
```

`station.py` **imports `inference_onnx.py` unchanged**. Every threshold, gate and score
comes from the detector and `pi_config.json`; the station only adds the camera, the live
view, the trigger, the dashboard feed and the PLC output around it.

**Why the still goes through a JPEG file.** Every reference and validation image was
captured by `capture_dataset.py`, written as JPEG quality 95, and read back with
`cv2.imread`. Inspecting the same kind of file keeps the live input identical to what was
validated, rather than a raw array the detector was never measured on. It also archives
every board, in `captures/<date>/`, for free.

**Why MQTT between them.** One inspection takes ~6 s. A web server calling the detector
directly would freeze the site for that long. With MQTT in between, **the dashboard can
die without stopping the line**: GPIO → PLC never touches this path.

### 1.3 LAN first, not cloud

The broker lives on the Pi. A laptop or phone joins the same network, and a phone hotspot
with mobile data switched off is enough. **No internet is needed at any point**, as long as
the dashboard's `lib/` folder sits beside it (see Step 5).

"Broker on the edge gateway" is the standard edge-computing argument (lower latency, no
cloud dependency, keeps running when the link drops); the three-tier IoT architecture is
intact. Going cloud later is a config change: a `bridge` block in mosquitto.conf.

---

## 2. What runs where

| Component | File | Purpose |
|---|---|---|
| Detector | `inference_onnx.py` | the validated pipeline in §1.1, offline modes `--image` / `--dir` |
| **Station** | `station.py` | camera, live view, trigger, MQTT, GPIO around the detector |
| Camera capture | `capture_dataset.py` | locked exposure / gain / AWB; also builds `capture_profile.json` |
| Dashboard feed | `mqtt_publisher.py` | publishes results; **cannot break an inspection** |
| Live video | `mjpeg_server.py` | serves the camera's preview stream over HTTP |
| Message bus | `mosquitto` (apt) | 1883 (local Python) + 9001 (browsers) |
| Web UI | `dashboard.html` + `lib/` | Live / History / Analytics / System |

### MQTT topics

Published per board **in this order**:

| Topic | Payload | QoS | Retained |
|---|---|---|---|
| `inspection/frame` | JPEG: the registered board, or the upright frame that failed | 1 | no |
| `inspection/heatmap` | JPEG: the worst mode's distance map over the board (scored boards only) | 1 | no |
| `inspection/report` | JSON: location / severity / action / confidence | 1 | no |
| `inspection/score` | JSON: verdict, fused score, R1/R2/R3, inliers, reason, timings | 1 | no |
| `inspection/auto` | JSON: the automatic trigger's countdown (settling / capturing / locked) | 0 | no |
| `inspection/status` | JSON: CPU temp, throttled, memory, disk | 0 | **yes** |
| `inspection/config` | JSON: the detector settings actually in force | 1 | **yes** |
| `inspection/references` | JSON: the 5 normal boards the detector was built from - a thumbnail of each, plus its leave-one-out distinctness and coverage (shown on the **System** page) | 1 | **yes** |

**Score last:** the dashboard buffers the first three and commits one record when `score`
arrives. **QoS 1:** an inspection must not be silently dropped. **Retained status/config:**
a browser opening at any moment sees the current device state immediately.

---

## Part A · One-time setup

Assumes user `pi`, project at `~/yolo_project`, and the Python venv at
`~/yolo_project/venv` (the one that has cv2, onnxruntime and ultralytics). Substitute your own.

### Step 1 · Install the message bus

```bash
sudo apt update && sudo apt install -y mosquitto mosquitto-clients python3-paho-mqtt
```

**Why:** `mosquitto` is the broker; `mosquitto_pub/sub` test the transport separately from
the detector (Step 6); `python3-paho-mqtt` is the Python client.

**Why apt and not pip:** Debian trixie refuses `pip install` into the system Python
(PEP 668). The venv was created with `--system-site-packages`, so an apt-installed package
is visible inside it too. Check once:

```bash
cd ~/yolo_project && source venv/bin/activate && python -c "import paho.mqtt.client; print('paho ok')"
```

### Step 2 · Enable the WebSocket listener ⚠️ THE CRITICAL STEP

```bash
sudo tee /etc/mosquitto/conf.d/websocket.conf > /dev/null <<'EOF'
listener 1883 localhost
listener 9001
protocol websockets
allow_anonymous true
EOF
sudo systemctl restart mosquitto && sudo systemctl enable mosquitto
```

**Why:** a fresh mosquitto listens only on 1883 (native MQTT). **Browsers can only speak
MQTT over WebSocket.** Without this the page sits on "Disconnected" forever while
`mosquitto_sub` on the Pi works perfectly, which is why this costs people hours.

**Verify:** `ss -lnt | grep -E '1883|9001'` shows two lines, `127.0.0.1:1883` and
`0.0.0.0:9001`. Once the station runs live you also see `0.0.0.0:8090`.

### Step 3 · Keep the station files together in `~/yolo_project/Raspi/`

The top level of `~/yolo_project` still holds older `inference_onnx*.py`, `mqtt_publisher.py`
and `capture_dataset.py`. The current set lives in the `Raspi/` subfolder, and the station is
always started **from `~/yolo_project`** as `python Raspi/station.py`:

- Python imports from the script's own folder first, so the station picks up the new
  detector in `Raspi/` and never the old files one level up.
- The working directory stays `~/yolo_project`, so `pi_export_new` and `capture_profile.json`
  are found by their plain names, and live stills land in `~/yolo_project/captures/`.

`Raspi/` must contain these five, with these fingerprints (2026-10-02):

| File | md5 |
|---|---|
| inference_onnx.py | `73994036b0602084bf5c6186be1265f7` |
| station.py | `5a2eaba23882c3f6421a95080bc24a40` |
| mqtt_publisher.py | `6bb980f77592a269ece16b13a409c560` |
| mjpeg_server.py | `95e86aaf73da6a892adf461dd6197253` |
| capture_dataset.py | `1fe5a7b09d4c208dd4eb38dec396cb9c` |

```bash
cd ~/yolo_project/Raspi && md5sum inference_onnx.py station.py mqtt_publisher.py mjpeg_server.py capture_dataset.py
```

To replace one, from the laptop (PowerShell, in the project's `Raspi` folder):

```powershell
scp station.py pi@raspberrypi.local:~/yolo_project/Raspi/
```

**If the detector next to the station is an old one, the station says so and exits**
(*"the inference_onnx.py in this folder is an OLD version"*) instead of running it.

### Step 4 · Optional tuning in `pi_config.json`

Every key has a default, so **skip this unless you need it**. To tune, add a `"dashboard"`
block at the top level of the export's `pi_config.json`:

```json
"dashboard": {
  "broker_host": "localhost",
  "snapshot_px": 768,
  "severity_bands": [0.15, 0.35],
  "live_port": 8090,
  "live_fps": 10,
  "live_label": "Custom Board_1"
}
```

| Key | Default | What it does |
|---|---|---|
| `snapshot_px` / `snapshot_quality` | 768 / 90 | the inspected-board and heatmap JPEGs sent to the browser. 768 is the canonical warp's own size (~175 KB base64 a frame); anything larger is invented pixels, and the old 480 was upscaled again by the browser |
| `severity_bands` | `[0.15, 0.35]` | margin past the pass line: `<0.15` low, `<0.35` medium, else high |
| `live_port` / `live_fps` / `live_quality` | 8090 / 10 / 85 | the MJPEG stream. The frame itself is `capture_dataset.PREVIEW_SIZE` (800x600 lores, never saved); q85 costs ~6.4 Mbps at 10 fps against q70's 4.6 |
| `live_overlay` / `live_yolo_period_s` | true / 1.5 | the board box and corners drawn on the live view |
| `auto_stable` / `auto_interval_s` | 3 / 0.4 | polls the board must hold still before it is inspected |
| `auto_move_px` | 12 | how far a corner may drift between polls and still count as still |
| `auto_clear` / `auto_cooldown_s` | 2 / 3.0 | polls with no board before the trigger re-arms, and the pause after one |
| `auto_swap_px` | 4x `auto_move_px` | a corner jump this big means a different board was put down, so the trigger re-arms |
| `auto_max_area` | 0.92 | corners spanning more than this much of the frame are the mat, not a board |
| `live_label` | Custom Board_1 | the name on that box |
| `lux_tolerance` | 0.05 | how far the light may drift from calibration before a shot is refused, and (in `--auto`) before the trigger holds |

> **`severity_bands` is operational policy, not a model output.** It decides rework versus
> scrap, which is a production engineer's call. With the default, the weakest defect on the
> device (1.190, margin +0.19) is *medium / rework* and the strongest (~1.55) *high / scrap*.

### Step 5 · The dashboard files

Three files must stay together, on the laptop or on the Pi:

```
dashboard.html
lib/
  chart.umd.min.js
  mqtt.min.js
```

**Why `lib/` matters:** those are the chart and MQTT libraries. Without them the page tries
to download both from a public CDN, which fails with no internet, and without `mqtt.min.js`
the page cannot reach the broker at all. With `lib/` present the page makes zero internet
requests (verified).

In `dashboard.html`, the `CONFIG` block:

```js
DEMO: false,
BROKER: "ws://raspberrypi.local:9001",
STREAM_URL: "http://raspberrypi.local:8090/stream.mjpg",
```

Use the hostname, not an IP: DHCP changes the IP, the hostname follows the Pi. If Windows
cannot resolve `.local`, use the IP from `hostname -I` on the Pi.

Leave `THRESHOLD` at 1.0. The Pi publishes its settings on the retained `inspection/config`
topic and the dashboard takes them from there.

To let phones open it too, serve it from the Pi:

```bash
cd ~/yolo_project && python3 -m http.server 8000
```

and open `http://raspberrypi.local:8000/dashboard.html`.

### Step 6 · Test in three layers

**6a. Transport only.** With the dashboard open and showing Connected:

```bash
mosquitto_pub -h localhost -t inspection/score -m '{"result":"NG","score":1.19,"threshold":1.0,"per_mode":{"R1":1.19,"R2":1.05,"R3":1.1},"worst_mode":"R1"}'
```

A NG record appears. If not, Step 2 is wrong. **Why first:** it proves broker, WebSocket,
topics and browser in one line, before any detector code is involved.

**6b. The station reproduces the detector exactly.** Run both on the same folder with the
same thread count and compare the verdict and score columns:

```bash
cd ~/yolo_project && source venv/bin/activate
python Raspi/inference_onnx.py --export pi_export_new --threads 4 --dir dataset/pipeline_test/eval_normal | grep -E ' (OK|NG|INVALID) ' > /tmp/a.txt
python Raspi/station.py --export pi_export_new --dir dataset/pipeline_test/eval_normal --no-dashboard --no-warmup | grep -E ' (OK|NG|INVALID) ' > /tmp/b.txt
diff /tmp/a.txt /tmp/b.txt && echo "IDENTICAL"
```

**Why:** the station prints the same columns as the detector. `IDENTICAL` proves that
wrapping it changed nothing. Use the same `--threads` for both, since a different thread
count can change the last decimal of a sum.

**6c. The dashboard fills with real data:**

```bash
python Raspi/station.py --export pi_export_new --dir <eval folder>
```

### Step 7 · Start on boot

```bash
sudo tee /etc/systemd/system/fyp-web.service > /dev/null <<'EOF'
[Unit]
Description=FYP dashboard static server
After=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/yolo_project/web
ExecStart=/usr/bin/python3 -m http.server 8080 --bind 0.0.0.0
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/fyp-station.service > /dev/null <<'EOF'
[Unit]
Description=FYP inspection station
After=network-online.target mosquitto.service
Wants=mosquitto.service

[Service]
User=pi
WorkingDirectory=/home/pi/yolo_project
ExecStart=/home/pi/yolo_project/venv/bin/python Raspi/station.py --export pi_export_new --auto
# add --enrol to allow teaching a new product from the browser on this station. The build is
# interlocked behind an explicit switch to enrolment mode, so the line is never stopped by a
# stray click - but it does put a bank-building endpoint on a production machine. Your call.
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
```

**Do not enable `fyp-web`.** `station.py` serves `web/` on 8080 itself, so the unit above is
only kept for the rare case of wanting the page with the station stopped - and then it must be
given a different port. Enabled on 8080 it **takes the port from the station**, which prints

```
[web] port 8080 is taken (...). Something else is serving it - stop it, or pass --web-port.
```

and then runs on without a dashboard of its own. The page still loads, because the old server is
serving the same folder, so the only visible symptom is the Enrol tab showing **NO API**. With
`Restart=always` it also comes straight back five seconds after a `pkill`. On an existing Pi:

```bash
sudo systemctl disable --now fyp-web
ss -ltnp 'sport = :8080'            # must print nothing before starting the station
```

`fyp-station` is deliberately left stopped, because **the camera takes one process
at a time**: with the service running, `python Raspi/station.py` fails, and the failure does
not say "the service has the camera". Start it for a demo and stop it to go back to working
by hand:

```bash
sudo systemctl start fyp-station    # demo;  'stop' to get the camera back
```

Enable it on boot only once the bench is final:

```bash
sudo systemctl enable fyp-station
```

**Reading what a service is doing** — a crash loop looks exactly like a healthy service from
the outside, because `Restart=always` keeps bringing it back:

```bash
systemctl status fyp-station --no-pager && journalctl -u fyp-station -n 40 --no-pager
```

```bash
journalctl -u fyp-station -f
```

**After copying new files over, restart the service** — scp does not reload a running one:

```bash
sudo systemctl restart fyp-station
```

**Why the venv's Python in `ExecStart`:** the system Python has no cv2, so a unit pointing
at `/usr/bin/python3` would crash on the first import and restart forever. `fyp-web` is the
exception: `http.server` is standard library, so the system Python is correct there.

**Why `--bind 0.0.0.0`:** without it `http.server` listens on localhost only and the phone
cannot reach the page at all.

> The unit uses `--auto`, so it needs no keyboard and no wiring: it inspects a board once the
> board settles. Swap it for `--gpio` when the trigger line to the PLC is wired, which is the
> right choice on a moving conveyor; `--auto` suits a bench where boards are placed by hand.

### Step 8 · Check the clock

```bash
timedatectl | grep -E 'System clock|NTP'
```

**Why:** the Pi 5 has no RTC battery. After a power cut the clock can jump backwards and
every timestamp becomes wrong. Connect to a network with internet once before a demo so it
syncs; it stays right for the rest of that boot even offline.

---

## Part B · Daily operation

### Start

```bash
ssh pi@raspberrypi.local
cd ~/yolo_project && source venv/bin/activate
python Raspi/station.py --export pi_export_new
```

`station.py` now serves `web/` itself on port **8080**, so there is no separate
`python3 -m http.server` to start and nothing to restart when you finish enrolling. Open
`http://<pi>:8080/dashboard_v2.html`. (`dashboard.html` on the laptop still works, as before.)

The station warms the model up first (~4 s), prints where the live view is, and waits.
**ENTER** inspects the board under the camera. **q + ENTER** quits.

| Task | Command |
|---|---|
| Live, keyboard trigger | `python Raspi/station.py --export pi_export_new` |
| **Live, automatic** | `python Raspi/station.py --export pi_export_new --auto` |
| Live, GPIO trigger + PLC | `python Raspi/station.py --export pi_export_new --gpio` |
| Replay a folder into the dashboard | `python Raspi/station.py --export pi_export_new --dir <folder>` |
| Inspect without the dashboard | add `--no-dashboard` |
| Per-stage timings on each line | add `--bench` |
| **Serve the dashboard from the station** | on by default, `http://<pi>:8080/dashboard_v2.html` |
| Dashboard on another port / off | `--web-port 8081` / `--no-web` |
| **Live, automatic, with enrolment built in** | `python Raspi/station.py --export pi_export_new --auto --enrol` |
| Detector alone, offline | `python Raspi/inference_onnx.py --export pi_export_new --dir <folder>` |
| Recalibrate the threshold at install | `python Raspi/inference_onnx.py --export pi_export_new --dir <normals> --calibrate` |

### Stop

In the station's window, **q + ENTER** (or Ctrl+C). Both release the camera cleanly.
**Do not just close the terminal**: the camera may stay locked until a reboot.
To power the Pi off: `sudo shutdown -h now`, then wait for the green LED to stop.
Never pull the power while it is running; it can corrupt the SD card.

### Using the dashboard

**Live:** the camera on the left with the board box drawn on it, the board that was just
judged on the right, then the four figures, the heatmap and report, then the trends.
**Pause** freezes the page so you can talk over one board.

**History:** every inspection, filterable. **View Heatmap** opens the judged board and its
heatmap side by side with the fused score and the R1/R2/R3 scores. Arrow keys step, Esc closes.

**Analytics:** yield (measured boards only), score distribution, defect locations, and
Threshold Diagnostics.

**System:** device health from the Pi, the configuration it is actually running, and which
report fields are derived versus roadmap.

### Automatic trigger (`--auto`)

No keypress: the station watches the preview, and inspects a board **once** when a board is
really there and has stopped moving. "Really there" means two things agree: the detector found
a board (when one is configured) and the corners do not span almost the whole frame. On their
own the corners are not proof - `board_quad()` is a corner finder, not a detector, so shown an
empty mat it traces the mat and reports a perfect, perfectly still "board". Stillness is what says the hand that placed
it has been withdrawn, and the corners are what the pipeline actually warps through, so they
are a better "ready" signal than a detector box.

After inspecting, the trigger **locks until the board leaves or is swapped** (a corner jump bigger than `auto_swap_px` counts as a new board, so you can change boards in place without lifting one clear of the camera first). A board left under the camera
is inspected once, not every few seconds. To inspect the next one, take the old one away.

**The dashboard counts it down.** While the board is settling, the live view shows 3, 2, 1
over the picture, then CAPTURING, then a tick with "take the board away". Without it the
operator hovers over the board waiting for something to happen, which is exactly the movement
the trigger is waiting out. The countdown is sent not retained and QoS 0: it is a live cue, and
a stale one would tell a browser opening tomorrow that a photo is imminent.

ENTER still forces an inspection immediately, and `q` + ENTER still quits.

Tune it with the `auto_*` keys in Step 4. Boards being placed slowly? Raise `auto_stable`.
A wobbly table making it never settle? Raise `auto_move_px`.

### Threshold Diagnostics

Label boards Normal or Defect (History rows, or in the heatmap dialog). The panel reports
recall, false-positive rate, the gap between the highest normal and the lowest defect, and
a recommended pass line. It uses **only human labels**: using the machine's verdict would be
circular, since the verdict comes from the very line being tested.

**What it will show on this product.** If a light-coloured good board is among the labelled
ones, the panel reports *not separable*: two such boards scored 1.837 and 1.849 on the
device, above every defect (strongest 1.553). That is the method's documented limitation
(board colour variation produces a stronger signal than a missing resistor), not a
dashboard fault. It must be reported in the thesis, either with a reproducible reason for
excluding those boards or as a limitation.

---

## 2.9 Two products on one rig (`--router`)

The station is built around one product: an export answers *is this board good?* for the board
it was built from. It cannot answer *which board is this?*, so running two products on the same
rig needs one more decision, taken first.

`router/board2_yolo` is a single YOLOv8-nano trained on both boards
(`router/yolo_two_board_train.ipynb`, 640 px, 101 epochs of a planned 120, early stopped at
patience 30). Its class order is **fixed and the Pi relies on it**:

| class | key | product |
|---|---|---|
| 0 | `custom_board` | the perfboard |
| 1 | `d1_r32` | the WeMos D1 R32 (ESP32) |

It returns the class **and** the board box in one pass, so routing costs one detector run in
total: the chosen product's model is handed that box through `Model._box_in` instead of
detecting the same photo again.

### The config

`router.json` maps each class to the export that inspects it. Export folders are resolved when
the station loads them, so a product whose export does not exist yet is fine in the file.

```json
{
  "weights": "board2_yolo.hef",
  "conf": 0.5,
  "min_box_frac": 0.02,
  "products": {
    "custom_board": {"label": "Custom Board_1",       "export": "pi_export_wrn_L5"},
    "d1_r32":       {"label": "WeMos D1 R32 (ESP32)", "export": "esp32/pi_export_d1r32"}
  }
}
```

Three backends, picked from the file extension: `.hef` (Hailo-8, the fast one on the Pi),
`.onnx` (onnxruntime on the CPU, needs neither Hailo nor torch) and `.pt` (ultralytics).

### The box source is part of the measurement

This is the one thing that will silently ruin a routed station if it is got wrong.

In `quad` mode the detector box is **not** just a crop. `board_mask()` samples the hue it
segments the board on from the middle third of the cropped region, so a different box finds a
different quad and warps a different image. Measured on 2026-12-12 over eight perfboard photos:
moving the box by 8 % changes the 768x768 canonical warp by **24-43 grey levels** on average.

So a bank built through one detector cannot be judged through another. Everything that touches
a routed product has to take its box from the router:

```bash
python3 Raspi/rebuild_bank.py --export base --refs shots --relist --new-template \
        --gate --router router.json --out pi_export_newproduct
python3 Raspi/inference_onnx.py --export pi_export_newproduct --dir test --router router.json
```

`station.py --enrol` passes `--router` to both of those automatically when the station itself
was started with `--router`, so an export enrolled from the web Enrol tab is consistent by
construction. All three use the same helper, `router.attach()`.

### Running it

```bash
python3 Raspi/station.py --router router.json --gpio --publish --indicator --enrol
```

`--router` replaces `--export`. Both products are loaded at startup, not on demand: fetching a
backbone and a bank off the disk takes seconds, and that stall would otherwise land on the
first board of the second type, in the middle of a demo. `--router` also turns on the shared
Hailo VDevice, because the chip then has the router network plus one backbone per product on
it.

The console line and the dashboard both name the product. On the Live tab a pill under the
verdict shows the product and the router's confidence, and the measurement panel gains
**Product** and **Router** (ms) rows. Neither appears on a single-product station - the payload
carries no product and the pill stays hidden.

A board the router finds but has no export for is **INVALID / `unknown_product`**, not a
defect: nothing was measured, because there is nothing to measure it against. A photo with no
board at all is **INVALID / `no_board_box`**.

### Measured on the Pi, 2026-12-13

The router runs on the device. It was checked against every real capture folder on the Pi, and
against the same photos on a laptop, and two things came out of it.

**1. The int8 HEF is real but weaker, so the shipped config uses the ONNX.** The HEF parses, nc
is read as 2, custom_board is 35/35 and a frame costs 10-15 ms. But on the *same 160 D1 R32
photos* the two backends disagree:

| folder | ONNX fp32 | HEF int8 |
|---|---|---|
| r8_norm (50) | 50/50 | 49/50 |
| r6_norm (50) | 50/50 | **40/50** |
| r8_noR (20) | 20/20 | 20/20 |
| r8_snip (20) | 20/20 | **17/20** |
| r8_fod (20) | 20/20 | **19/20** |
| **total** | **160/160** | **145/160** |

d1_r32 confidence fell from 0.89 to 0.575-0.769 while custom_board barely moved. The cause is
printed in `router/compile.log`: only 64 calibration images were available, so the Hailo
compiler dropped to *optimization level 0* and warned that accuracy would suffer. Running the
ONNX on the Pi reproduced 160/160, so `router.json` ships with
`"weights": "router/board2_yolo.onnx"`. The HEF is kept as a quantisation-cost result, not as
the operating configuration. `conf` is 0.25 rather than 0.5 for headroom; it only gates *is
there a board at all*, since the class is an argmax and the threshold cannot change it.

**2. The router generalises to the current fixture, not to the D1 R32 in general.** Accuracy
tracks the capture round:

| round | correct |
|---|---|
| R8 (2026-12-06, jig rebuilt, every photo re-seated) | 233/240 = **97.1 %** |
| R8 test A-E | 57/60 |
| R6 (2026-12-04, the pink-sticker batch) | 217/270 = 80.4 % |
| R4 | about 30 % |
| R2 / R3 | about 15 % |

The Roboflow `d1r32` v2 labels came from the recent rig, so the earlier rounds are a different
background and framing and are out of distribution. Claim the router on the current fixture.

**Watch what you feed it.** `*_exp_*`, `*_lobo_*`, `r2_banks/*`, `r4_fused/*` and `*_out/` hold
`template_*.png` and reference crops - already-cropped canonical images, not rig photos. The
router scores near zero on those and the number means nothing.

Verified earlier on the laptop: the class decision 278/278 on rig photos; the box seam inert
when unused and bit-identical to a detector box when used; the build and scoring paths cropping
bit-identically through `router.attach()`; routing end to end against stub models; and the
Hailo multi-class arithmetic against `np.unravel_index`.

**Still open:** no export has been built with `--router` yet, so there is no routed end-to-end
figure. 160/160 is the router choosing a product, not the station judging a board.

---

## 3. Design decisions and why

### 3.1 The detector is wrapped, never edited

`inference_onnx.py` was validated bit-for-bit against the notebook on the device. The
station subclasses its `Model` only to **keep** the images it already makes (the upright
frame and the registered board) so the dashboard can show them; nothing is recomputed and
no value changes. Step 6b proves it.

### 3.2 INVALID is its own state everywhere

It drives neither GPIO output, is excluded from the defect rate and the yield, has no
heatmap (the previous board's would be a lie), and shows the reason in plain words
("alignment too weak, re-seat the board and hold it still"). A board rejected for being
unmeasurable and a board rejected for a defect need different actions from the operator.

### 3.3 The dashboard can never stop the line

Every function in `mqtt_publisher.py` swallows its own exceptions. The PLC is signalled
before the dashboard is fed. When the broker is away, messages queue locally (max 100)
and flush in order on reconnect.

### 3.4 Live video comes from the same process

A camera can only be opened by one process. The station opens it once and takes two
streams off the one sensor: the full-resolution still that gets inspected, and a small
preview stream for the live view. The YOLO box on the live view is re-computed every 1.5 s
and pauses during an inspection, so it never competes with the detector for the cores.

**Frame rate is set by the exposure time, not the CPU.** Max fps is 1 / exposure. At
330 ms exposure that is ~3 fps; with diffuse light of 1000-1500 lux it is 30 fps. The
station prints the ceiling at start-up. Do not "fix" it by turning auto-exposure back on:
every measurement depends on the locked settings.

### 3.5 The defect report is derived, not predicted

| Field | Source |
|---|---|
| Location | weighted centroid of the top-K patches in the worst mode's distance map, one of nine zones |
| Severity / action | how far the fused score sits past 1.0, against `severity_bands` |
| Confidence | the same margin, normalised |
| Type | **not reported** |

The detector is one-class: it can say where and how far a patch is from normal, but naming
a defect class needs a supervised classifier and labelled defects. Reporting a type would
be fabrication, and "how does it know it's a scratch?" is the first question it would draw.

---

## 4. Current status

| Capability | State |
|---|---|
| Detector on the Pi | ✅ 0/28 FP, 15/15, 6.1 s per board, no throttling at 768 |
| Station wraps the detector | ✅ **IDENTICAL** to the detector alone on the v3 eval set, on the Pi (2026-09-22) |
| Live station on the Pi | ✅ camera, MQTT, stream (0 errors), lighting guard all working; waiting for the 9/19 light (Lux 40.2) to be restored |
| Dashboard on the new score scale | ✅ three verdicts, pass line 1.0, per-mode scores |
| Offline operation | ✅ zero internet requests with `lib/` |
| Persistent storage (SQLite) | ❌ history and labels live in the browser only |
| GPIO trigger wired | ⚠️ not yet |

**Storage** is the remaining gap: labels survive a refresh but live in one browser; a
different laptop sees nothing and a Pi reboot keeps no record. The fix is SQLite on the Pi.
Note that dashboard history from the old detector is deliberately not carried over: its
scores were raw distances and cannot be compared with the new normalised ones.

---

## 5. Troubleshooting

| Symptom | Cause |
|---|---|
| Page stuck on "Disconnected", `mosquitto_sub` works on the Pi | Step 2 not done |
| `the inference_onnx.py in this folder is an OLD version` | station.py is next to an old detector; see Step 3 |
| `ModuleNotFoundError: cv2` | forgot `source venv/bin/activate`, or a systemd unit uses `/usr/bin/python3` |
| Detection runs, nothing on the dashboard | look for `[mqtt]` lines; is `python3-paho-mqtt` installed? |
| Every board is RE-CAPTURE | registration failing: board placement, focus, or light changed since the references were shot |
| Live view says "not in live mode" | normal during `--dir`/`--image`; the stream only runs live |
| Live view is a slideshow | expected at long exposure, see §3.4 |
| `Camera __init__ sequence did not complete` | another process holds the camera; do not run `pi_camera_stream.py` |
| Timestamps wrong after a reboot | no RTC battery, see Step 8 |

## 6. Quick reference

```bash
ss -lnt | grep -E '1883|9001|8090'                     # the three ports
mosquitto_sub -h localhost -t 'inspection/#' -v        # watch every message
vcgencmd measure_temp && vcgencmd get_throttled        # thermal state
```

| Address | What |
|---|---|
| `http://raspberrypi.local:8000/dashboard.html` | the dashboard (when served from the Pi) |
| `ws://raspberrypi.local:9001` | MQTT for browsers |
| `http://raspberrypi.local:8090/stream.mjpg` | live video |


### Reference photos on the System page

The export does not carry the five reference images - it writes only `template.png`, the
anchor. The station looks for each one by the filename `pi_config.json` recorded, in this
order: `<export>/references/`, then `<export>/`, then a recursive walk of `dataset`
(change with `--refs-dir`, repeatable). The anchor falls back to `template.png`.

To show all five, copy them next to the export **on the Pi**:

```bash
mkdir -p ~/yolo_project/pi_export_new/references
```

then from **Windows PowerShell**, with the five files you exported from:

```powershell
scp ref1.jpg ref2.jpg ref3.jpg ref4.jpg ref5.jpg pi@raspberrypi.local:yolo_project/pi_export_new/references/
```

The names must match `supports` in `pi_config.json` exactly. On start-up the station
prints `reference photos: n/5 found`; a reference whose photo is missing still appears on
the dashboard with its numbers, just without a picture.


### Enrolling a new product from the web page (Enrol tab)

There are two ways to run it. **Prefer the first.**

#### In the station itself (one process, one port)

```bash
cd ~/yolo_project && source venv/bin/activate
python Raspi/station.py --export pi_export_wrn_L5 --auto --enrol
```

The station serves the dashboard and the enrolment API on the same port 8080, and shares its
camera and its Hailo device with the build. Nothing has to be stopped and restarted, and the
dashboard does not disappear when you finish.

**The line keeps running until you say otherwise.** The Enrol tab shows a row saying the station
is INSPECTING, and **Build the bank** is greyed out. Press **Switch to enrolment mode** and the
station stops judging boards, clears the PLC outputs and puts the traffic light on a slow amber
blink; only then will it build. Press **Back to inspecting** when you are done.

That interlock is deliberate. A build takes the camera and the backbone for roughly half a
minute, during which the PLC receives no verdict at all - that has to be something the operator
chose, not something a stray click did.

#### Standalone, with the station stopped

```bash
cd ~/yolo_project && source venv/bin/activate
python Raspi/enrol_server.py --export pi_export_wrn_L5 --web web
```

Use this when there is no station running - a bench, a spare Pi, or a product that has no export
yet. There is no station to hold, so the mode row does not appear and the build is never gated.
**`station.py` must be stopped**: one camera, one process.

`--export` is an existing export. The new product **inherits its model, its ONNX/HEF graph and its
scoring settings**; only the bank, the template and the thresholds are replaced.

| Step | What happens on the Pi |
|---|---|
| Calibrate (optional) | `capture_dataset.calibrate_on()` on the station's own camera; the result is held on the session, nothing is written yet |
| Add references | camera shots go through the locked exposure at JPEG q95, the same path `capture_dataset.py` uses; uploads are re-encoded at q95 |
| Build | `rebuild_bank.py --relist --new-template --gate --out pi_export_web_<timestamp>`, then the profile (if any) is written to `<new export>/capture_profile.json` |
| Test | one photo: `--image`; several: `--dir`, so the backbone is loaded once for the batch |

### Seeing the camera while you enrol

The Enrol tab shows the camera above the capture buttons, so the frame can be judged before a
photo is taken. It uses whichever source exists:

| Running as | Source | Why |
|---|---|---|
| `station.py --enrol` | the MJPEG stream on **:8090** | it is already running, and one producer feeds every viewer - a second one costs the camera nothing |
| `enrol_server.py` alone | `/api/enrol/preview.jpg`, polled twice a second | there is no stream in that mode |

**Only the visible tab streams.** The Live tab's view is paused whenever another page is
open, and the Enrol camera only runs on the Enrol tab, so there is never more than one MJPEG
connection. This matters: the producer encodes once however many viewers there are, but each
viewer costs its own bandwidth, and a link that cannot carry two builds a backlog in the
socket buffer - seen as lag. (The Live tab used to stream behind History, Analytics, System
and About as well; it no longer does.)

If one stream is still too slow for the link, the levers are in the export's `dashboard`
block: `"live_fps"` (default 10) and `"live_quality"` (default 85). Quality 70 roughly halves
the bytes per frame.

The Enrol camera runs **only while the Enrol tab is open**. It freezes for a few seconds during a
calibration, which holds the camera lock for the whole measurement - that is expected, not a
fault.

The stream address follows the host the page was served from (`FOLLOW_PAGE_HOST`), **except on
localhost**, where the hardcoded `CONFIG.STREAM_URL` is kept so a local copy still points at
the Pi. Open the page from the Pi's own address and it resolves itself.

### Camera profiles are per export

`station.py` reads **`<export>/capture_profile.json` when the export carries one**, and the shared
`capture_profile.json` in `~/yolo_project` otherwise. That is what lets two products with different
lighting share one Pi: each bank is scored under the exposure it was built under.

Calibrating from the Enrol tab therefore **cannot move the deployed product's operating point**:

- it is refused unless the station is in enrolment mode (it changes the exposure the camera runs at)
- the station's own locked settings are kept aside and **re-applied when you leave enrolment mode**
- the measured profile is written **into the new export**, never over the shared file
- the per-shot light check follows the new lock, or every reference would be rejected for sitting
  far from the previous product's Lux

Calibrate **before** taking the references - they have to be shot under the light the new bank will
be scored under. Skipping it is right when nothing about the light has changed: the new bank then
simply inherits the exposure the station is already running at.

`capture_dataset.py --calibrate` is unchanged and still writes the shared profile; it now runs the
same `calibrate_on()` measurement the page runs, so the two cannot drift.

Neither tool is reimplemented. **How they are run depends on which way you started it**, and the
reason is the Hailo device:

| Started as | `rebuild_bank` / `inference_onnx` run | why |
|---|---|---|
| `enrol_server.py` alone | in a subprocess | nothing else holds the chip; one backbone at a time |
| `station.py --enrol` | **in the station's own process** | the station already holds the VDevice, and `shared_vdevice()` is one-per-process - a subprocess could not have it |

Inside the station the tools' output is captured line by line into the operator's log. Only the
build thread's output is captured; the station's own console lines still go to the terminal.

A refused reference raises `BuildError` instead of exiting, so one bad photo reports itself in
the log and leaves the station running. `inference_onnx.py` is unchanged - it still refuses a bad
config with `sys.exit()`, which in a worker thread only ends that thread, and is reported the
same way.

**The first photo becomes the template.** Everything else is registered onto it, so add the
cleanest, most representative board first. Removing a reference renumbers the rest, so the first
one by name is always the first one you added.

#### The gate: positional or global, decided from the five photos

`--gate` runs the rule fixed on 2026-09-17 instead of keeping the shipped export's modes, because
the shipped modes were chosen for the board that export was built from, not for this one. The
build measures both options and then picks:

| # | Condition | Measured by |
|---|---|---|
| 1 | every reference registers onto the template | `model.register()` per reference |
| 2 | every **ordered pair** of references registers onto each other | the same `register()`, with the template keypoints swapped for reference *i*'s |
| 3 | the worst residual is within the window radius R | `resid_patches` from RANSAC inliers |
| 4 | `thr_R <= 1.25 * thr_G` | rule A3 on the registered bank vs the raw bank |

All four hold for a window → that window is kept, and the export scores positionally. None holds →
the export falls back to **global** matching: `scoring.modes` becomes the single wide mode
`R<grid-1>`, which compares every patch with every reference patch, and `registration.required`
is set to `false` so boards that do not align are still scored instead of coming back `INVALID`.

Both banks really are built, because the two thresholds the rule compares are not measured on the
same images - `thr_R` on registered frames, `thr_G` on the frames as captured. That is why the
build takes roughly twice as long as a plain rebuild; the page shows the time each phase took.

Two consequences worth knowing before the demo:

- **A global export has no presence stage.** The component outlines are positions on the template,
  so they mean nothing once alignment is dropped. The build says so and leaves presence out.
- **The heatmap is laid over the frame, not a warp.** `inference_onnx.py --heatmap-dir` used to
  re-run `register()` to get the image back; on a global export that would overlay the map on an
  image the detector never scored, so it now uses the frame directly. `station.py` seeds
  `last_warped` from `canonical()` for the same reason - without it the dashboard would show no
  heatmap at all for a global product.
- **The dashboard writes the wide mode as `GLOBAL`.** The export calls it `R47`; the page knows
  the grid is 48 from the Pi's own config message, and a window of radius `grid-1` reaches every
  position, so it relabels it. Nothing in the export or the CSV changes.
- **A global export keeps a reduced INVALID check.** `confirm()` asks whether the frame beats its
  own shifted copy against the anchor, which only means something after alignment. The global path
  uses `textured()` instead: same `self_sim_max`, same minimum of 20 patches, no new constant - a
  blank or blurred frame is still `INVALID`, only the alignment claim is dropped.

**The gate is a decision procedure, not a guarantee.** What has been measured is that it falls
back to global when registration fails. It has also been measured choosing position where position
scored *worse* - on VisA with the WRN backbone, `GATE-WRN 0.796` against `GROT-WRN 0.925`. The
Enrol page therefore shows the evidence for each condition and never claims the choice was right.
Run the gate demo with a DINOv3 export, and confirm on held-out boards of the new product.

**What it will still refuse.** `rebuild_bank.py` rejects a template with too few SIFT keypoints or
a board it cannot separate from the mat. On a positional export an unregisterable test photo comes
back `INVALID` rather than OK or NG. The page shows an amber warning on any reference whose Lux is
more than 10% off the calibrated value.

#### A physical shutter button (optional)

```bash
python3 Raspi/enrol_server.py --export pi_export_wrn_L5 --web web --shutter-pin 23
```

One press, one reference photo, up to `--n-refs` (default 5). Wire the button between the pin and
ground - the internal pull-up does the rest, no resistor needed.

**There is no default pin, on purpose.** BCM 17/27/22 are the PLC, 5/6/13 the traffic light, 19 the
buzzer and 2/3 the OLED's I2C; the server refuses those outright. Run `pinout` on the Pi and pick a
free one (4, 12, 16, 20, 21, 23, 24, 25, 26 are free on this build). If `indicator.py`'s pins were
changed in the config, check there too.

**A web-enrolled bank is a demonstration, not a validated detector.** Five references give five
leave-one-out points to set A3 from. The numbers in the thesis come from the controlled captures.

To run the new export for real afterwards:

```bash
python3 Raspi/station.py --export pi_export_web_<timestamp> --auto --indicator
```

If the page is served by a plain `python3 -m http.server`, the Enrol tab says `NO API` and every
control is disabled, because the endpoints are not there.

### Viewing the dashboard on a phone

The page works at phone width (single column, no horizontal scrolling). The obstacle is not
layout, it is reach: the HTML sits on the Windows laptop, and `raspberrypi.local` does not
resolve on most Android phones. Serve the page **from the Pi** and both problems go away -
`CONFIG.FOLLOW_PAGE_HOST` (default true) makes the page treat whatever host it was served
from as the Pi, so the broker and the MJPEG stream follow automatically and nothing has to be
edited per device.

On the **Pi**:

```bash
mkdir -p ~/yolo_project/web
```

From **Windows PowerShell**, with `dashboard_v2.html` and the `lib` folder beside it:

```powershell
scp -r "$HOME\OneDrive\Desktop\FYP Project\dashboard_v2.html" "$HOME\OneDrive\Desktop\FYP Project\lib" pi@raspberrypi.local:yolo_project/web/
```

On the **Pi**, find the address and serve the folder:

```bash
hostname -I && cd ~/yolo_project/web && python3 -m http.server 8080 --bind 0.0.0.0
```

Then open `http://<that address>:8080/dashboard_v2.html` on the phone, on the same Wi-Fi.
Check on the System page that **Broker** reads `ws://<that address>:9001`.

Three things that stop it working, in the order they usually bite:

| Symptom | Cause |
|---|---|
| Page loads, status stays **Disconnected** | mosquitto's `listener 9001` is bound to localhost; it must listen on all interfaces |
| Live view blank, everything else fine | port 8090 unreachable, or the station is not running |
| Nothing loads at all | phone is on a different network, or on mobile data |

The history on the phone is that phone's own - `localStorage` is per browser, so the laptop
and the phone keep separate records of the same boards.

### The automatic trigger holds when the light is wrong

In `--auto`, every poll reads `Lux` with the preview frame and compares it against the
profile's `lux_locked`, the same band and the same tolerance a captured shot is already judged
by. Outside it the trigger holds: no board is settled, nothing is photographed, the console
says so once, the amber lamp comes on and the OLED shows **ON HOLD**. It reports again, and
returns to READY, when the light comes back.

This is not a new threshold. It is the per-shot lighting check moved in front of the trigger
instead of behind the photo.

**Why it was needed (2026-12-16).** The rig was far darker than the 151.4 Lux the references
were taught under. Every capture came back `INVALID lighting` - correctly - but the detector,
fed a scene nothing was calibrated for, put a board-sized box on bare mat, so `--auto` settled
on nothing and photographed the empty stage every few seconds.

**What it does NOT do.** It does not make the station work in bad light. It makes it refuse,
loudly, instead of filling the log with INVALID photos of nothing. A held station inspects no
boards at all, so on a line driving a PLC the lamp and the MQTT state are what tell the
operator why the rig went quiet.

A GPIO press or ENTER is unaffected: a person asking for this board gets the photo and the
`INVALID lighting` that explains it. `--no-lux-check`, or a profile with no `lux_locked`,
disables the hold along with the per-shot check.
