# Code Guide: the inspection station and its device code

Copied 2026-12-23 from `FYP Project/`. These are copies: the originals in `Raspi/`, `router/`,
`hailo_toolchain/` and `jetson_nano/` were not changed. Edit the originals, not these.

The notebooks in folders 01 to 10 design and test the method. The code here makes it run on a real device.

| Folder | Runs on | What it is |
|---|---|---|
| `yolo_project/` | **Raspberry Pi 5** | The live station. Same layout as `~/yolo_project` on the Pi |
| `hailo_compile_WSL/` | Laptop, inside WSL | Compiles the networks into `.hef` files for the Hailo-8 chip |
| `jetson_nano/` | Original Jetson Nano | The same pipeline measured on a second device |

---

## 1. How one board is inspected

```
camera (locked exposure)            capture_dataset.py
  -> photo saved as JPEG q95        station.py
  -> which product is it?           router.py            (only with --router)
  -> find the board                 hailo_detector.py    (YOLOv8n)
  -> straighten, SIFT register      inference_onnx.py
  -> patch features                 hailo_backbone.py    (WRN-50-2 on the Hailo-8)
                                    or ONNX Runtime      (DINOv3 / EfficientNet-B4 on the CPU)
  -> compare with 5 references      inference_onnx.py    (same position, +-1, 2, 3 patches)
  -> score / pass line              OK <= 1.0 < NG;  INVALID = could not be measured
  -> dashboard, relays, light       mqtt_publisher.py, station.py, indicator.py
```

`inference_onnx.py` makes the decision. `station.py` calls it and adds the camera, trigger, dashboard
and outputs around it. All thresholds and settings come from `pi_config.json` in the export folder, so a
new product is a new folder, not new code.

---

## 2. `yolo_project/Raspi/`: what each file does

Keep these files in one folder. They import each other.

### Core: needed for the station to run

| File | Job |
|---|---|
| **`station.py`** | **The main program.** Camera, automatic trigger, live inspection, web server, relays |
| **`inference_onnx.py`** | **The detector.** Framing, registration, scoring, verdict. Also runs alone on a photo or folder |
| `hailo_backbone.py` | WRN-50-2 features on the Hailo-8 |
| `hailo_detector.py` | YOLO board box on the Hailo-8 (about 11 ms, against about 320 ms on the CPU) |
| `capture_dataset.py` | Camera setup, exposure calibration, capture of reference and test photos |
| `shared.py` | Board-outline helper used by `capture_dataset.py`. If it is missing there is no error, only a wrong focus reading |
| `router.py` | Two-class YOLO that decides custom board or WeMos D1 R32, then picks that product's export |
| `rebuild_bank.py` | Builds the 5-shot reference bank and pass line on the device. `--gate` chooses position or global matching |
| `enrol_server.py` | The web "Enrol" tab: add 5 photos, build the bank, test it |
| `mqtt_publisher.py` | Sends results to the dashboard. If it fails, inspection continues |
| `mjpeg_server.py` | Live camera view on port 8090 |
| `indicator.py` | Traffic light, OLED and buzzer |

### Setup and checking

| File | Job |
|---|---|
| `hw_selftest.py`, `indicator_test.py` | Test the wiring: relays, lamp, OLED, buzzer, trigger, camera |
| `check_conditions.py` | Has the light changed since the references were taken? |
| `check_quad.py`, `check_position.py` | Can the board be found and straightened? Is it placed where the references were? |
| `check_router_dataset.py` | Does the router still separate the two products on new photos? |
| `check_gemm.py`, `profile_cpu.py`, `regress_compare.py` | Fast scorer equals the original, time per step, old against new verdicts |
| `make_wrn_export.py`, `make_cnn_export.py` | Make a starting export for WRN (Hailo) or a CPU backbone. Run `rebuild_bank.py` afterwards |

### Evaluation: behind the device results

| File | Job |
|---|---|
| `compare_backbones.py`, `compare_days.py` | Score the same photos with several exports, per day and defect type |
| `matched_fp.py`, `pair_mcnemar.py` | Recall at equal false alarms, paired significance test |
| `thermal_soak.py`, `bench_backbone.py` | Long-run temperature check, backbone speed |
| `dump_backbone_inputs.py`, `dump_hailo_features.py` | Save the Pi's frames and features for use on Kaggle, the laptop or the Nano |
| `esp32_r4_eval.sh`, `r4_analyse.py`, `heat_sheets.py` | WeMos D1 R32 round 4: run, analyse, heatmap sheets |

`PI_SETUP.md` is the full runbook (installation, services, troubleshooting).

### Other files in `yolo_project/`

| File | Job |
|---|---|
| `web/dashboard_v2.html` + `web/lib/` | The dashboard. Keep `lib/` beside it so it works without internet |
| `router.json`, `router/board2_yolo.onnx` | Router settings and model |
| `wrn50_l3.hef` | WRN-50-2 compiled for the Hailo-8, used by `make_wrn_export.py` |

---

## 3. How to run it

All commands in this section run **on the Pi**, after:

```bash
cd ~/yolo_project && source venv/bin/activate
```

Always start from `~/yolo_project` and always give `--export` (or `--router`). Without it the station
looks for an old folder named `pi_export`. The examples use `pi_export_wrn_L5`: replace it with your current export.

| I want to | Command |
|---|---|
| Run the full station | `python Raspi/station.py --export pi_export_wrn_L5 --auto --plc-out --indicator` |
| Also allow web enrolment | add `--enrol` |
| Inspect only when I press ENTER | `python Raspi/station.py --export pi_export_wrn_L5` |
| Run two products | `python Raspi/station.py --router router.json --auto --plc-out --indicator` |
| Let the PLC trigger the photo | use `--gpio` instead of `--auto --plc-out` |
| Test a folder of photos, no camera | `python Raspi/inference_onnx.py --export pi_export_wrn_L5 --dir <folder> --csv out.csv` |
| Test the wiring | `python Raspi/hw_selftest.py` |

Dashboard: `http://raspberrypi.local:8080/dashboard_v2.html`. Stop with `q` + ENTER or Ctrl+C, so the
camera is released.

**Set up a new product**

```bash
python Raspi/capture_dataset.py --preview                 # height and focus
python Raspi/capture_dataset.py --calibrate               # lock the exposure
python Raspi/capture_dataset.py --session my_refs         # take 5 normal boards
python Raspi/rebuild_bank.py --export pi_export_wrn_L5 --refs dataset/my_refs --relist --new-template --gate --out pi_export_myproduct
```

For a routed station, add `--router router.json` to `rebuild_bank.py`. The bank must be built with the
same board box that will be used to judge it.

**WeMos D1 R32** files stay separate: run from `~/yolo_project/esp32` and call `python ../Raspi/<script>.py`.

### Pins (BCM numbering)

| Pin | Use | Pin | Use |
|---|---|---|---|
| 17 | OK relay | 5 / 6 / 13 | Green / yellow / red lamp |
| 27 | NG relay | 19 | Buzzer |
| 22 | PLC trigger input | 2 / 3 | OLED (I2C, 0x3C) |

---

## 4. What is NOT in this folder

This folder holds the code, not a complete working installation. These are on the Pi and were not found in `FYP Project/`, so
**back them up from there**:

| Missing | Why it matters |
|---|---|
| `pi_export_*/` folders | Reference bank, template, thresholds, `pi_config.json`, board YOLO. **The station cannot start without one** |
| `capture_profile.json` | The locked camera settings |
| `venv/` and Mosquitto settings | Reinstall with `PI_SETUP.md`, Part A |

To copy one export back, on the **laptop** (PowerShell):

```powershell
scp -r pi@raspberrypi.local:yolo_project/pi_export_wrn_L5 .
```

Left out on purpose: old scripts from the earlier design (`kaggle_export.py`, `test_ivpq_speed.py`,
`fallback_search.py`) and one-off D1 R32 experiments. They are still in `FYP Project/Raspi/`.

---

## 5. `hailo_compile_WSL/`

| File | Job |
|---|---|
| `wrn_export.py`, `wrn_post.py` | WRN-50-2 up to layer3 to ONNX, and the averaging step done on the Pi |
| `cnn_quant_eval.py` | Checks that int8 keeps the verdicts (uses `quant_eval.py` and the older `inference_onnx.py` in this folder) |
| `compile_wrn.py` | Produces `wrn50_l3.hef` |
| `build_yolo_hef.py`, `build_board2_hef.py` | One-class board YOLO and two-class router YOLO to `.hef` |
| `effb4_export.py`, `effb4_int8_check.py` | EfficientNet-B4 export, and the int8 version for the Pi CPU |
| `setup_torchcpu.sh`, `README.txt` | PyTorch environment, notes on all the original scripts |

DINOv3 is not here because the Hailo-8 could not run it accurately (feature cosine 0.46), so it runs on the CPU.

---

## 6. `jetson_nano/`

| File | Job |
|---|---|
| **`nano_pipeline.py`** | Whole DINOv3 pipeline in one program: 3.38 s for one board, one verdict every 1.83 s when pipelined |
| `nano_front_stages.py`, `nano_cpu_stages.py`, `nano_features.py`, `gpu_scorer.py` | The stages it uses: find board, register, features, score |
| `convert_*_op13.py`, `export_dinov3_norms.py` | Convert the models for the Nano's older TensorRT |
| `score_nano_features.py`, `summarize_e2e.py` | Score on the laptop, summarise results |
| `nano_step*.sh` | The test runs, in order |
| `inference_onnx.py` | Copy of the Pi detector, which these scripts import |

The ONNX models, engines and test frames are large and stay in `FYP Project/jetson_nano/`.

---

## 7. Check before a demo

- **The Pi may hold a different version.** These are the laptop's files. The md5 table in `PI_SETUP.md`
  (Step 3) is from October and no longer matches four of its five files. Compare with `md5sum Raspi/*.py` on the Pi.
- **`router.json` says `conf` 0.5, but `PI_SETUP.md` says 0.25.** This only affects whether a board is
  found, not which product is chosen. Decide which one you want.
- **`PI_SETUP.md` section 2.9 shows a `--publish` option that `station.py` does not have.** Leave it out,
  or the station will refuse to start.
- **The router uses the ONNX model on purpose:** 160/160 correct on the Pi, against 145/160 for the `.hef`.
- **Disable the old web service**, or it takes port 8080 and the Enrol tab shows NO API:
  `sudo systemctl disable --now fyp-web` (on the Pi).
