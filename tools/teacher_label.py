#!/usr/bin/env python3
"""Distillation, step 1: the YOLOv8n teacher (neural-net/weights/best.pt) labels raw footage.

Output is a YOLO-format dataset (images/, labels/, meta/) in the class order the Limelight
models use (0 yellow_pollen, 1 red_nectar, 2 blue_nectar), split into:
  auto/    every box is confident (>= --high): goes straight into student training
  review/  at least one borderline box (--low .. --high), OR the second-opinion detector
           (--second, the shipped Limelight SSD) sees a ball the teacher did not: a person checks
           it first, so the student is never taught "no ball here" where a ball may be
Frames with no boxes at all are kept in auto/ as negatives only up to --neg-frac of the output.

16:9 (or wider) sources are cut into overlapping 4:3 crops so balls keep their shape (the
Limelight 3A sensor is 4:3). Near-duplicate frames are skipped.

Usage (on the Mac mini):
  venv/bin/python teacher_label.py --weights weights/best.pt --out out/run1 footage/*.mp4 footage/stills/
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

NAMES = {"yellow": 0, "red": 1, "blue": 2}  # teacher names -> Limelight class ids
CLASS_LABELS = ["yellow_pollen", "red_nectar", "blue_nectar"]
COLOURS = [(0, 220, 255), (0, 0, 255), (255, 80, 0)]


def ball_like(x1, y1, x2, y2, W, H):
    """Same filter as Hive-Vision lab/tools/truth_lib.py: drop huge or elongated boxes."""
    w, h = float(x2 - x1), float(y2 - y1)
    return h > 0 and (0.55 <= w / h <= 1.8) and (w * h <= 0.031 * W * H)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def red_blobs(img, min_area=60):
    """Ball-like strongly red regions (HSV). The teacher almost never labels red nectar, so any
    red blob it did not box sends the frame to review instead of teaching "red = background"."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    H, W = img.shape[:2]
    out = []
    for j in range(1, n):
        x, y, w, h, area = st[j]
        if area >= min_area and ball_like(x, y, x + w, y + h, W, H) and area >= 0.45 * w * h:
            out.append((1, float(x), float(y), float(x + w), float(y + h), 0.0))
    return out


class Second:
    """A TF2-OD-API INT8 SSD (Limelight format) as a second opinion; boxes in input-image pixels."""

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.i = Interpreter(path)
        self.i.allocate_tensors()
        d = self.i.get_input_details()[0]
        self.inp, self.hw = d["index"], tuple(int(v) for v in d["shape"][1:3])
        o = {x["name"]: x["index"] for x in self.i.get_output_details()}
        self.o = [o[f"StatefulPartitionedCall:{k}"] for k in (3, 2, 1)]  # boxes, classes, scores

    def __call__(self, img, conf):
        H, W = img.shape[:2]
        x = cv2.resize(img, (self.hw[1], self.hw[0]))[:, :, ::-1][None].copy()
        self.i.set_tensor(self.inp, x)
        self.i.invoke()
        bx, cl, sc = (self.i.get_tensor(k)[0] for k in self.o)
        return [(int(c), float(b[1] * W), float(b[0] * H), float(b[3] * W), float(b[2] * H), float(s))
                for b, c, s in zip(bx, cl, sc) if s >= conf]


def frames(sources, stride):
    for src in sources:
        p = Path(src)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    img = cv2.imread(str(f))
                    if img is not None:
                        yield f"{p.name}_{f.stem}", img
        else:
            cap = cv2.VideoCapture(str(p))
            i = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if i % stride == 0:
                    yield f"{p.stem}_{i:06d}", img
                i += 1


def content_crop(img):
    """Trim black letterbox bars."""
    m = img.max(2) > 20
    ys, xs = np.where(m)
    if len(xs) == 0:
        return img
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def crops43(img):
    """Whole frame if roughly 4:3 (or taller); else two overlapping 4:3 crops (left, right)."""
    H, W = img.shape[:2]
    if W / H <= 1.45:
        return [(0, img)]
    w = int(round(H * 4 / 3))
    return [(0, img[:, :w]), (W - w, img[:, W - w:])]


def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--low", type=float, default=0.25, help="below this a box is ignored")
    ap.add_argument("--high", type=float, default=0.5, help="at or above this a box is trusted")
    ap.add_argument("--stride", type=int, default=3, help="video: label every Nth frame")
    ap.add_argument("--dedupe", type=float, default=4.0, help="skip frames whose 64x48 grey thumb differs by less (mean abs)")
    ap.add_argument("--neg-frac", type=float, default=0.15, help="max share of empty frames in auto/")
    ap.add_argument("--save-w", type=int, default=640, help="saved image width (Limelight-like)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--second", default="", help="second-opinion INT8 SSD .tflite (e.g. the shipped Limelight model)")
    ap.add_argument("--second-conf", type=float, default=0.3)
    ap.add_argument("--red-check", action="store_true",
                    help="send frames with an unboxed red blob to review (noisy near red robots/field parts)")
    a = ap.parse_args()

    out = Path(a.out)
    for split in ("auto", "review"):
        for d in ("images", "labels", "meta"):
            (out / split / d).mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    second = Second(a.second) if a.second else None
    names = model.names
    stats = {"frames_seen": 0, "dupes": 0, "auto": 0, "review": 0, "auto_empty": 0, "neg_dropped": 0,
             "boxes_auto": [0, 0, 0], "boxes_review": [0, 0, 0], "second_flags": 0}
    last = {}
    random.seed(0)
    for name, raw in frames(a.sources, a.stride):
        stats["frames_seen"] += 1
        img0 = content_crop(raw)
        key = name.rsplit("_", 1)[0]
        t = thumb(img0)
        if key in last and np.abs(t - last[key]).mean() < a.dedupe:
            stats["dupes"] += 1
            continue
        last[key] = t
        for x0, img in crops43(img0):
            H, W = img.shape[:2]
            r = model.predict(img, imgsz=a.imgsz, conf=a.low, device=a.device, verbose=False)[0]
            sure, unsure = [], []
            for b in r.boxes:
                cname = names[int(b.cls[0])]
                if cname not in NAMES:
                    continue
                x1, y1, x2, y2 = map(float, b.xyxy[0])
                if not ball_like(x1, y1, x2, y2, W, H):
                    continue
                c = float(b.conf[0])
                (sure if c >= a.high else unsure).append((NAMES[cname], x1, y1, x2, y2, c))
            missed = []
            if second is not None:
                for cid, sx1, sy1, sx2, sy2, sc in second(img, a.second_conf):
                    if not ball_like(sx1, sy1, sx2, sy2, W, H):
                        continue
                    if all(iou((sx1, sy1, sx2, sy2), bb[1:5]) < 0.2 for bb in sure + unsure):
                        missed.append((cid, sx1, sy1, sx2, sy2, sc))
            for rb in (red_blobs(img) if a.red_check else []):
                if all(iou(rb[1:5], bb[1:5]) < 0.2 for bb in sure + unsure + missed):
                    missed.append(rb)
            split = "review" if unsure or missed else "auto"
            stats["second_flags"] += 1 if missed else 0
            if split == "auto" and not sure:
                total_auto = stats["auto"] + 1
                if (stats["auto_empty"] + 1) / total_auto > a.neg_frac:
                    stats["neg_dropped"] += 1
                    continue
                stats["auto_empty"] += 1
            stem = f"{name}_x{x0}"
            s = a.save_w / W
            small = cv2.resize(img, (a.save_w, int(round(H * s))), interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
            boxes = sure + unsure
            with open(out / split / "labels" / f"{stem}.txt", "w") as f:
                for cid, x1, y1, x2, y2, c in boxes:
                    f.write(f"{cid} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
            (out / split / "meta" / f"{stem}.json").write_text(json.dumps({
                "source": name, "crop_x0": x0, "size": [sw, sh],
                "boxes": [{"cls": CLASS_LABELS[cid], "conf": round(c, 3), "xyxy": [round(v * s, 1) for v in (x1, y1, x2, y2)],
                           "sure": c >= a.high} for cid, x1, y1, x2, y2, c in boxes],
                "second_only": [{"cls": CLASS_LABELS[cid], "conf": round(c, 3), "xyxy": [round(v * s, 1) for v in (x1, y1, x2, y2)]}
                                for cid, x1, y1, x2, y2, c in missed]}))
            stats[split] += 1
            for cid, *_ in boxes:
                stats["boxes_" + split][cid] += 1
    (out / "classes.txt").write_text("\n".join(CLASS_LABELS) + "\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    sys.exit(main())
