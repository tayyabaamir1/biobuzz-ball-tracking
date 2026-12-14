#!/usr/bin/env python3
"""E1: baseline detectors, as released, on the D1 robot test set (9 Dec 2026).

For each model: pick the lowest score threshold that keeps the false-box budget on ball-free frames
(<= 1 false box per 100 frames), then report per-class recall by range, colour confusion, and the
same numbers at a fixed 0.5 threshold. Runs on the Mac mini venv (ai_edge_litert + cv2).

Usage: e1_eval.py DATA_DIR OUT.json name=model.tflite[:pollen_only] ...
  DATA_DIR holds clean/{train,test}/{images,labels} from d1_clean_labels.py.
"""
import json, re, sys
from pathlib import Path
import cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter

data, out = Path(sys.argv[1]), Path(sys.argv[2])
CLS = ["yellow", "red", "blue"]
EMPTY = ("14_empty", "15_notballs")


class Model:
    def __init__(self, path, pollen_only=False):
        self.i = Interpreter(path, num_threads=4)
        self.i.allocate_tensors()
        d = self.i.get_input_details()[0]
        self.idx, self.S, self.dtype = d["index"], d["shape"][1:3], d["dtype"]
        outs = self.i.get_output_details()
        # post-processed SSD: boxes [1,N,4], classes [1,N], scores [1,N], count [1]
        o = {x["name"]: x["index"] for x in outs}  # same layout as tools/sim/kaggle/real_eval.py
        self.box, self.cls, self.sc = (o[f"StatefulPartitionedCall:{k}"] for k in (3, 2, 1))
        self.pollen_only = pollen_only

    def __call__(self, img):
        H, W = img.shape[:2]
        x = cv2.resize(img, (int(self.S[1]), int(self.S[0])))[:, :, ::-1][None].copy()
        if self.dtype == np.float32:
            x = x.astype(np.float32) / 255.0
        self.i.set_tensor(self.idx, x.astype(self.dtype))
        self.i.invoke()
        bx = self.i.get_tensor(self.box)[0]
        cl, sc = self.i.get_tensor(self.cls)[0], self.i.get_tensor(self.sc)[0]
        res = []
        for bb, c, s in zip(bx, cl, sc):
            c = 0 if self.pollen_only else int(c)
            if s > 0.05 and 0 <= c < 3:
                res.append((c, bb[1] * W, bb[0] * H, bb[3] * W, bb[2] * H, float(s)))
        return res


def truth(lbl, W, H):
    t = []
    for l in lbl.read_text().split("\n"):
        if l.strip():
            c, cx, cy, w, h = map(float, l.split())
            t.append((int(c), (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return t


def match(det, gt):
    """Greedy by score; a detection matches a truth box if its centre is inside it or IoU >= 0.3."""
    used, pairs = set(), []
    for d in sorted(det, key=lambda d: -d[5]):
        cx, cy = (d[1] + d[3]) / 2, (d[2] + d[4]) / 2
        best = None
        for j, g in enumerate(gt):
            if j in used:
                continue
            inside = g[1] <= cx <= g[3] and g[2] <= cy <= g[4]
            ix = max(0, min(d[3], g[3]) - max(d[1], g[1])); iy = max(0, min(d[4], g[4]) - max(d[2], g[2]))
            u = (d[3] - d[1]) * (d[4] - d[2]) + (g[3] - g[1]) * (g[4] - g[2]) - ix * iy
            if inside or (u > 0 and ix * iy / u >= 0.3):
                best = j
                break
        if best is None:
            pairs.append((d, None))
        else:
            used.add(best)
            pairs.append((d, gt[best]))
    return pairs, used


frames = []  # (split, scene, img, gt)
for split in ("test", "train"):
    for p in sorted((data / "clean" / split / "images").glob("*.png")):
        scene = p.stem.split("__")[0]
        if split == "train" and scene not in EMPTY:
            continue
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        frames.append((split, scene, img, truth(data / "clean" / split / "labels" / f"{p.stem}.txt", W, H)))
n_empty = sum(1 for f in frames if f[1] in EMPTY)
print(f"{sum(1 for f in frames if f[0] == 'test')} test frames, {n_empty} ball-free frames")


def score(raw, thr):
    rec = {}  # (range, class) -> [hit, total]
    conf = [0, 0]  # wrong-colour matches, all matches
    fp_empty = fp_test = 0
    by_scene = {}
    for (split, scene, _, gt), dets in zip(frames, raw):
        dets = [d for d in dets if d[5] >= thr]
        if scene in EMPTY:
            fp_empty += len(dets)
            by_scene[scene] = by_scene.get(scene, 0) + len(dets)
            continue
        rng = int(re.search(r"range(\d+)", scene).group(1))
        pairs, used = match(dets, gt)
        fp_test += sum(1 for _, g in pairs if g is None)
        for d, g in pairs:
            if g is not None:
                conf[1] += 1
                conf[0] += d[0] != g[0]
        for j, g in enumerate(gt):
            hit = any(gg is g and d[0] == g[0] for d, gg in pairs)
            r = rec.setdefault(f"{rng}:{CLS[g[0]]}", [0, 0])
            r[0] += hit
            r[1] += 1
    return {"thr": thr, "fp_per_100_empty": 100 * fp_empty / max(1, n_empty), "fp_on_test_frames": fp_test, "fp_empty_by_scene": by_scene,
            "colour_confusion": conf[0] / max(1, conf[1]), "recall": rec}


results = {}
for spec in sys.argv[3:]:
    name, path = spec.split("=", 1)
    pollen = path.endswith(":pollen_only")
    m = Model(path.replace(":pollen_only", ""), pollen)
    raw = [m(f[2]) for f in frames]
    sweep = [score(raw, t) for t in np.round(np.arange(0.05, 0.96, 0.01), 2)]
    ok = [s for s in sweep if s["fp_per_100_empty"] <= 1.0]
    results[name] = {"pollen_only": pollen, "at_budget": ok[0] if ok else None,
                     "at_0.5": next(s for s in sweep if abs(s["thr"] - 0.5) < 1e-6), "sweep": sweep}
    print(name, "budget threshold:", ok[0]["thr"] if ok else "never meets budget")
out.write_text(json.dumps(results, indent=1))
