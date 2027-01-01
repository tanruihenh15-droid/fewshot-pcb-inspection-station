# ============================== RETRAIN THE BOARD DETECTOR ON THIS CAPTURE ==============================
# The deployed architecture is camera -> YOLO board box -> ROI crop -> canonical frame -> DINOv3, and the old
# detector does not transfer to this capture: it locks onto the potentiometer, producing a box that is a few
# percent of the photo, so the frame becomes a close-up of one component.
#
# Labels do not have to be drawn by hand. The colour mask already finds the board reliably on these photos, so
# its bounding box becomes the training label and YOLO learns to reproduce it in one fast pass. State this in
# the thesis: the detector is trained on mask-derived boxes, which makes it a fast approximation of the mask
# rather than an independent annotation, and it is used for localisation only, never for the anomaly decision.
#
# Runs on any dataset laid out in role folders. About 10 minutes for 100 epochs on a Kaggle GPU.
YOLO_OUT      = "/kaggle/working/board_yolo_v2"
YOLO_IMGSZ    = 640
YOLO_EPOCHS   = 100
YOLO_VAL_FRAC = 0.2
YOLO_PAD_LBL  = 0.02       # grow the mask box slightly, so the label is not tight on the board edge

import shutil, random as _random

def build_yolo_dataset(root=YOLO_OUT + "_data"):
    """one label per photo, taken from the colour mask's bounding box"""
    allp = ref_pool + test_paths
    _random.Random(SEED).shuffle(allp)
    n_val = max(1, int(len(allp) * YOLO_VAL_FRAC))
    split = {p: ("val" if i < n_val else "train") for i, p in enumerate(allp)}
    for s in ("train", "val"):
        for sub in ("images", "labels"):
            os.makedirs(f"{root}/{sub}/{s}", exist_ok=True)
    made, failed = 0, []
    for p in allp:
        bgr = cv2.imread(str(p))
        m = board_mask(bgr)                       # the full photo, no detector involved
        if m is None:
            failed.append(p)
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        H_, W_ = bgr.shape[:2]
        px, py = YOLO_PAD_LBL * w, YOLO_PAD_LBL * h
        x0, y0 = max(0.0, x - px), max(0.0, y - py)
        x1, y1 = min(W_, x + w + px), min(H_, y + h + py)
        cx, cy = (x0 + x1) / 2 / W_, (y0 + y1) / 2 / H_
        bw, bh = (x1 - x0) / W_, (y1 - y0) / H_
        s = split[p]
        stem = Path(p).stem
        shutil.copy(p, f"{root}/images/{s}/{stem}.jpg")
        with open(f"{root}/labels/{s}/{stem}.txt", "w") as f:
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        made += 1
    with open(f"{root}/data.yaml", "w") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: board\n")
    print(f"labels written {made}/{len(allp)}" + (f" | mask failed on {len(failed)}" if failed else ""))
    if failed:
        print("  " + ", ".join(os.path.basename(p) for p in failed[:5]))
    return f"{root}/data.yaml"


DATA_YAML = build_yolo_dataset()

# ---- check a few labels by eye before spending GPU time
import glob as _glob
_lbl = sorted(_glob.glob(f"{YOLO_OUT}_data/images/train/*.jpg"))[:4]
fig, ax = plt.subplots(1, len(_lbl), figsize=(4 * len(_lbl), 4))
for a, ip in zip(np.atleast_1d(ax), _lbl):
    im = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
    H_, W_ = im.shape[:2]
    cx, cy, bw, bh = [float(v) for v in open(ip.replace("images", "labels").replace(".jpg", ".txt")).read().split()[1:]]
    x0, y0 = int((cx - bw / 2) * W_), int((cy - bh / 2) * H_)
    x1, y1 = int((cx + bw / 2) * W_), int((cy + bh / 2) * H_)
    cv2.rectangle(im, (x0, y0), (x1, y1), (255, 0, 0), max(2, W_ // 300))
    a.imshow(im); a.axis("off"); a.set_title(os.path.basename(ip)[-16:], fontsize=8)
fig.suptitle("training labels, taken from the colour mask")
plt.tight_layout(); plt.show()

# ---- train
from ultralytics import YOLO as _YOLO
res = _YOLO("yolov8n.pt").train(data=DATA_YAML, epochs=YOLO_EPOCHS, imgsz=YOLO_IMGSZ, batch=16,
                                project=YOLO_OUT, name="run", exist_ok=True, seed=SEED, verbose=False)
NEW_WEIGHTS = str(Path(res.save_dir) / "weights" / "best.pt")
print("new weights:", NEW_WEIGHTS)

# ---- does the new detector give a usable box on every photo
yolo_model = _YOLO(NEW_WEIGHTS)
_BOX.clear(); _IMG.clear(); _FRAME_OK.clear(); _KP.clear()
fracs, misses = [], []
for p in ref_pool + test_paths:
    bgr = cv2.imread(str(p))
    pred = yolo_model(bgr, conf=YOLO_CONF, verbose=False)[0]
    if not len(pred.boxes):
        misses.append(p); fracs.append(0.0); continue
    bi = int(np.argmax(pred.boxes.conf.detach().cpu().numpy()))
    x1, y1, x2, y2 = pred.boxes.xyxy[bi].detach().cpu().numpy()
    fracs.append(float((x2 - x1) * (y2 - y1) / (bgr.shape[0] * bgr.shape[1])))
fracs = np.array(fracs)
print(f"\nboard found on {int((fracs > 0).sum())}/{len(fracs)} | box area fraction "
      f"min {fracs.min():.3f} median {np.median(fracs):.3f} max {fracs.max():.3f}")
print(f"boxes that would be rejected as too small (< MIN_BOX_FRAC {MIN_BOX_FRAC}): "
      f"{int((fracs < MIN_BOX_FRAC).sum())}/{len(fracs)}")

# ---- the deployed architecture end to end, against the detector-free frame
FRAME_MODE = "quad"                      # camera -> YOLO box -> ROI crop -> four corners -> upright frame
rows = []
for fm in ["quad", "quad_only"]:
    r = run_pipeline(paths["support_5shot"][:SHOT], test_paths, frame=fm, verbose=False)
    d = summary(r, test_labels)
    rows.append({"frame": fm, "modes used": "+".join(r["fuse_modes"]),
                 "supports registered": f"{sum(x.status == ALIGNED for x in r['reg_s'])}/{SHOT}",
                 "queries aligned": f"{int(r['q_ok'].sum())}/{len(r['q_ok'])}",
                 "GLOBAL AUROC": d.loc["GLOBAL", "AUROC"], "R1 AUROC": d.loc["R1", "AUROC"],
                 "R1 gap": d.loc["R1", "gap"], "FUSE AUROC": d.loc["FUSE", "AUROC"],
                 "FUSE gap": d.loc["FUSE", "gap"]})
    clear_caches()
with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 220):
    print("\nthe deployed architecture (quad, with the retrained detector) against the detector-free frame")
    print(pd.DataFrame(rows).to_string(index=False))
print("\nIf the two rows agree, the detector costs nothing on this capture and the deployed architecture keeps "
      "its localisation stage for the case where the board does not fill the frame. Keep FRAME_MODE = 'quad' "
      "and re-run sections 8 onwards with it.")
