# Five-Shot Anomaly Detection Station for Assembled PCBs

Code of the final year project thesis *AIoT industrial anomaly detection* (Universiti Teknikal Malaysia Melaka, FTKEK).
The station inspects an assembled board from five normal reference boards, sets its own pass line and sends each
verdict to a PLC and a web dashboard. The selected detector uses frozen DINOv3-S/16 features with registered
positional matching. The station runs on a Raspberry Pi 5 with a Hailo-8, and the Jetson Nano (original P3450)
was measured as a second platform.

Supplementary tables, per-board results and pseudocode are on Google Drive (link in the thesis, Section 3.8).

## Layout

| Folder | What it holds | Thesis section |
|---|---|---|
| `notebooks/01_localisation_and_export` | YOLOv8-nano board localisation, deployable export, two-class product router and its training curves | 3.3, 3.6, 4.9 |
| `notebooks/02_mvtec_benchmark` | Five-shot MVTec AD baseline and position gate (`mvtec_pa_patchcore_5shot`), backbone funnel, shot sensitivity, component ablation, rotation policy, automatic position/global rule | 4.1, App. A |
| `notebooks/03_visa_position_gate` | Registration and the position gate on the VisA PCB subsets, with the post hoc diagnosis | 4.1, App. B |
| `notebooks/04_mvtec_defective_references` | Global PCA-LOF against the number of references on MVTec AD | 4.4, App. A |
| `notebooks/05_board_positional_method` | Positional method on the first capture and the controlled recapture (768 pixels, deployed) | 4.3, App. E |
| `notebooks/06_board_defective_references` | One defective reference, PC-LOF and the larger reference pools | 4.4 |
| `notebooks/07_backbone_selection` | Thirteen frozen backbones on the custom board over the test days, DINOv3 fp16 fidelity | 4.2, 4.8 |
| `notebooks/08_published_methods` | Comparison with published methods on days 0 to 15 (run 3 final, run 4 with anomalib) and the MVTec reimplementation check | 4.5, App. D |
| `notebooks/09_drift_remedies` | Pre-registered remedies for day-to-day drift and the false-alarm diagnostics | 4.6 |
| `notebooks/10_export_cells` | Cells that build the Pi export folders (fp32 and EfficientNet-B4 int8), YOLO retrain, calibration, Jetson trial | 3.6, 4.8 |
| `results` | `plot_all_results.py` with the CSV files and figures of Chapter 4 | 4 |
| `station/raspberry_pi` | Station program (`station.py`), detector (`inference_onnx.py`), Hailo backbone, router, enrolment server, MQTT publisher, indicators, evaluation scripts | 3.6, 4.6 to 4.11 |
| `station/dashboard` | Offline XAI dashboard (single HTML page with MQTT over WebSocket) | 4.11 |
| `station/hailo_compile` | ONNX export and Hailo-8 compilation of WideResNet-50-2 and YOLO, quantisation checks (run in WSL) | 4.8 |
| `station/jetson_nano` | TensorRT conversion and the three-thread pipeline on the Jetson Nano | 4.8, App. G |

`station/CODE_GUIDE.md` and `station/raspberry_pi/PI_SETUP.md` explain how to set up and run the station.

## Running

The notebooks were run on Kaggle (T4 GPU). Upload a notebook, attach the dataset named in its first cell and run the
cells from top to bottom. MVTec AD and VisA are public datasets and are not included. The custom board images are
not included in this repository.

The station code runs on a Raspberry Pi 5 (Raspberry Pi OS, Python 3.11) with the AI HAT+ (Hailo-8).
Model files (`.onnx`, `.hef`, TensorRT engines) and export folders are not included, because they are large
binaries. Build them with `notebooks/10_export_cells` and `station/hailo_compile`.

The YOLO notebooks read a Roboflow key from Kaggle secrets (`ROBOFLOW_API_KEY`). No key is stored in this repository.

## Licences

MVTec AD is under a non-commercial licence, and YOLOv8 (Ultralytics) is under AGPL-3.0. Check both before any
commercial use. `station/dashboard/lib` holds the unmodified Chart.js and MQTT.js builds under their own licences.
