#!/usr/bin/env python3
"""Laptop: one labelled contact sheet of heatmaps per set and per config/bank, plus an index page.

Each tile = the Pi heatmap, a red (NG) or green (OK) frame, photo number, score, board letter (norm), and in cyan the
place that should be caught: the removed part's box (part sets) or the marked object (fod/snip).

    python ../Raspi/heat_sheets.py r8        (run in esp32/)  ->  r8_heatmaps/index.html
    python ../Raspi/heat_sheets.py r4 r8 [--marks]   several rounds; --marks adds the cyan target marks; on one page (written to the LAST round's folder)
"""
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r4_analyse as ra  # noqa: E402

ROUNDS = [a for a in sys.argv[1:] if not a.startswith("--")]
MARKS = "--marks" in sys.argv   # cyan box/line on the part or object that should be caught (off by default)
OUT = f"{ROUNDS[-1]}_heatmaps"
CFGS = [("dino768ps", "ref5a"), ("dino768ps", "ref5b"), ("wrnt2p", "ref5a"), ("wrnt2p", "ref5b")]
PARTS = {"noR": "R", "noC": "C", "no222": "222", "noM7": "M7", "noTR": "TR", "Crev": "C"}
TITLE = {"norm": "Normal boards A-E (seen)", "F_allback": "Board F, all parts back", "noR": "R removed",
         "noC": "C removed", "no222": "222 removed", "noM7": "M7 removed", "noTR": "TR removed", "Crev": "C reversed",
         "snip": "folder r8_snip = foreign objects (H6)", "fod": "folder r8_fod = wire snips (H7)"}
ORDER = ["norm", "F_allback", "noR", "noC", "no222", "noM7", "noTR", "Crev", "snip", "fod"]
R4SET = {"norm": "r4_norm", "noR": "r4_F_noR", "noC": "r4_F_noC", "no222": "r4_F_no222", "noM7": "r4_F_noM7",
         "noTR": "r4_F_noTR", "fod": "r4_fod"}
R4TITLE = dict(TITLE, fod="Foreign objects and wire snips on boards A-E")
TW, COLS = 240, 10
old, fr4 = cv2.imread("roi_work/template.png"), cv2.imread("roi_r4/template.png")
os.makedirs(OUT, exist_ok=True)


def r4_marks():
    """r4_fod_circle/fod_locations.json: '0000': [x0,y0,x1,y1] box or [[x,y],[x,y]] line, roi_r4 frame."""
    p = "r4_fod_circle/fod_locations.json"
    if not os.path.exists(p):
        return {}
    out = {}
    for k, v in json.load(open(p)).items():
        out[k] = [{"type": "line", "v": v} if isinstance(v[0], list) else {"type": "box", "v": v}]
    return out


def src(rnd):
    """Round 4 heatmaps redrawn with the current code (no outline boxes) live in r4_reheat/ once pulled."""
    return "r4_reheat" if rnd == "r4" and os.path.isdir("r4_reheat") else f"{rnd}_out"


def sheet(rnd, s, sname, c, b, LOC):
    SRC = src(rnd)
    tag = f"{c}_{b}_{sname}"
    if not os.path.exists(f"{SRC}/{tag}.csv"):
        return None
    T = cv2.imread(f"{SRC}/template_{c}_{b}.png"); S = T.shape[0]
    rows = sorted(csv.DictReader(open(f"{SRC}/{tag}.csv")), key=lambda r: r["file"])
    box = ra.mapped_boxes(ra.homography(old, T))[PARTS[s]] if s in PARTS else None
    Hobj = ra.homography(fr4, T) if s in ("snip", "fod") else None
    tiles = []
    for i, r in enumerate(rows):
        f = r["file"]; ng = r["verdict"] == "NG"
        p = glob.glob(f"{SRC}/heat_{tag}/*{f}")
        im = cv2.imread(p[0]) if p else np.zeros((768, 768, 3), np.uint8)
        k = im.shape[0] / S
        if MARKS and box is not None:
            x0, y0, x1, y1 = [int(v * k) for v in box]
            cv2.rectangle(im, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), (255, 255, 0), 3)
        key = f if f in LOC else f[-8:-4]
        if MARKS and Hobj is not None and key in LOC:
            for mk in LOC[key]:
                v = mk["v"]
                pts = np.float32([[v[0], v[1]], [v[2], v[1]], [v[2], v[3]], [v[0], v[3]]]) if mk["type"] == "box" \
                    else np.float32(v)
                q = (cv2.perspectiveTransform(pts[None], Hobj)[0] * k).astype(np.int32)
                cv2.polylines(im, [q], mk["type"] == "box", (255, 255, 0), 3)
        t = cv2.resize(im, (TW, TW))
        cv2.rectangle(t, (0, 0), (TW - 1, TW - 1), (0, 0, 255) if ng else (0, 200, 0), 5)
        lab = f[-8:-4] + (f" {'ABCDE'[i % 5]}" if s == "norm" else f" {sname[-1]}" if s == "unseen" else "") + f"  {float(r['score']):.2f}"
        if r.get("ng_by") == "presence" or (r.get("presence_over") not in (None, "", "[]")):
            lab += " P"
        cv2.rectangle(t, (5, 5), (TW - 5, 28), (0, 0, 0), -1)
        cv2.putText(t, lab, (9, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % COLS:
        tiles.append(np.full((TW, TW, 3), 34, np.uint8))
    img = np.vstack([np.hstack(tiles[j:j + COLS]) for j in range(0, len(tiles), COLS)])
    n_ng = sum(r["verdict"] == "NG" for r in rows)
    name = f"{sname}__{c}_{b}.jpg"
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return f"<h3>{c} {b}: NG {n_ng}/{len(rows)}</h3><img src='{name}' loading='lazy'>"


def unseen_table(rnd, c, b):
    """Unseen boards (leave-one-board-out banks): the Pi saved no heatmaps for these, so a score table."""
    cells = []
    for X in "ABCDE":
        p = f"{rnd}_out/{c}_{b}_lobo_{X}.csv"
        if not os.path.exists(p):
            return ""
        for r in sorted(csv.DictReader(open(p)), key=lambda r: r["file"]):
            col = "#c33" if r["verdict"] == "NG" else "#2a2"
            cells.append(f"<td style='background:{col}'>{X} {r['file'][3:-4]}<br>{float(r['score']):.2f}</td>")
    n_ng = sum("#c33" in x for x in cells)
    rows = "".join("<tr>" + "".join(cells[j:j + 5]) + "</tr>" for j in range(0, len(cells), 5))
    return (f"<h3>{c} {b}: NG {n_ng}/{len(cells)}</h3><table style='border-collapse:collapse;font-size:12px'"
            f" cellpadding='4' border='1'>{rows}</table>")


if "r4" in ROUNDS and os.path.isdir("r4_reheat"):
    diff = 0
    for p in glob.glob("r4_reheat/*.csv"):
        q = p.replace("r4_reheat", "r4_out")
        if os.path.exists(q):
            a = {r["file"]: r["verdict"] for r in csv.DictReader(open(p))}
            o = {r["file"]: r["verdict"] for r in csv.DictReader(open(q))}
            diff += sum(a[f] != o.get(f) for f in a)
    print("round 4 redraw vs original verdicts: differences =", diff)

rounds_html = []
for rnd in ROUNDS:
    if rnd == "r4":
        sets, titles, LOC = R4SET, R4TITLE, r4_marks()
    else:
        sets = {s: f"{rnd}_{s}" for s in ORDER}; titles = TITLE
        LOC = json.load(open(f"{rnd}_object_locations.json")) if os.path.exists(f"{rnd}_object_locations.json") else {}
    part = [f"<h1 id='{rnd}'>Round {rnd[1:]}</h1><p>"
            + " | ".join(f"<a href='#{rnd}_{s}'>{s}</a>" for s in sets) + (" | <a href='#%s_unseen'>unseen</a>" % rnd
                                                                         if rnd == "r4" else "") + "</p>"]
    for s, sname in sets.items():
        part.append(f"<h2 id='{rnd}_{s}'>{sname}: {titles[s]}</h2>")
        for c, b in CFGS:
            h = sheet(rnd, s, sname, c, b, LOC)
            if h:
                part.append(h)
        if s == "norm" and rnd == "r4":
            part.append("<h2 id='r4_unseen'>Round 4 unseen boards (leave-one-board-out, 25 photos)</h2>")
            for c, b in CFGS:
                hs = [sheet(rnd, "unseen", f"lobo_{X}", c, b, LOC) for X in "ABCDE"] if os.path.isdir(
                    f"{src(rnd)}/heat_{c}_{b}_lobo_A") else []
                part += [h.replace("<h3>", f"<h3>board {X} ") for X, h in zip("ABCDE", hs) if h] or                     [unseen_table(rnd, c, b)]
    rounds_html.append(part)

html = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{' + '.join(ROUNDS)} heatmaps</title><style>"
        "body{font-family:sans-serif;background:#222;color:#eee;margin:16px}img{max-width:100%;display:block;margin:6px 0 18px}"
        "a{color:#9cf}h2{margin-top:28px}h1{margin-top:40px;border-top:2px solid #555;padding-top:12px}</style></head><body>",
        "<p>Red frame = NG, green = OK." + (" Cyan = the place that should be caught." if MARKS else "") + " Score is the patch score relative to "
        "the threshold (NG over 1). P = presence stage fired.</p><p>Rounds: "
        + " | ".join(f"<a href='#{r}'>Round {r[1:]}</a>" for r in ROUNDS) + "</p>"]
for part in rounds_html:
    html += part
html.append("</body></html>")
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write("\n".join(html))
print(f"{OUT}/index.html with", len(glob.glob(f"{OUT}/*.jpg")), "sheets")
