"""Kaggle GPU script, E2: fine-tune the D0 SSD (synthetic) on real D1 robot frames + ball-free random images.

Based on train_ssd.py. Train mix: D1 robot ball frames (x REAL_REPEAT), COCO val2017 images with no sports ball
(negatives, never FTC balls), and a slice of the renders so D0 is not forgotten. Starts from the full D0 checkpoint.
The D1 empty / look-alike frames are NOT trained on: they are the held-out false-box test.

Output (/kaggle/working): model.tflite (full INT8, uint8 input, TFLite_Detection_PostProcess),
labels.txt, pipeline.config, metrics.json, samples/*.jpg, ckpt/ (for later fine-tuning on real frames).

MODE is set before pushing: "smoke" (500 frames, 200 steps) or "full".
Class ids: 0 yellow_pollen, 1 red_nectar, 2 blue_nectar (load-bearing, same as labels.txt on the Limelight).
"""
import glob
import json
import os
import subprocess
import sys
import textwrap
import time

MODE = "e2"
CFG = dict(train=(0, 6000), val=(90000, 90200), steps=6000, batch=16, eval_n=200)
REAL_REPEAT, N_NEG = 12, 2000
NAMES = ["yellow_pollen", "red_nectar", "blue_nectar"]
W = "/kaggle/working"
T = "/tmp/work"
os.makedirs(T, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


def sh(cmd, **kw):
    log("$ " + cmd[:200])
    subprocess.run("set -o pipefail; " + cmd, shell=True, check=True, executable="/bin/bash", **kw)


# ---------------------------------------------------------------- environment
# Kaggle's Python (3.13) has no TF 2.15 wheels, so the OD API runs in its own Python 3.11 env.
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
PY = f"{T}/venv/bin/python"
if not os.path.exists(PY):
    sh(f"{sys.executable} -m pip install -q uv")
    sh(f"{sys.executable} -m uv venv -q --python 3.11 {T}/venv")
    sh(f'{sys.executable} -m uv pip install -q --python {PY} "tensorflow[and-cuda]==2.15.1" "keras==2.15.0" '
       '"tensorflow-text==2.15.0" "tf-models-official==2.15.0" "numpy==1.26.4" "protobuf==3.20.3" tf_slim '
       'pycocotools lvis contextlib2 pillow "tensorflow-io==0.35.0" 2>&1 | tail -20')
sh(f"{PY} -c 'import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices())'")
if not os.path.exists(f"{T}/protoc/bin/protoc"):
    sh(f"cd {T} && wget -q https://github.com/protocolbuffers/protobuf/releases/download/v3.20.3/protoc-3.20.3-linux-x86_64.zip "
       f"&& unzip -q -o protoc-3.20.3-linux-x86_64.zip -d protoc")
if not os.path.isdir(f"{T}/models"):
    sh(f"git clone -q --depth 1 https://github.com/tensorflow/models {T}/models && ls {T}/models/research/object_detection | head -3 && git -C {T}/models log -1 --format=%H_%cd")
    sh(f"cd {T}/models/research && {T}/protoc/bin/protoc object_detection/protos/*.proto --python_out=.")

# TF >= 2.13 moved control_flow_ops.case into control_flow_case; older libraries (tf_slim, the OD API)
# still call the old name. sitecustomize runs at interpreter start, so this patch is in place before they import.
os.makedirs(f"{T}/patch", exist_ok=True)
open(f"{T}/patch/sitecustomize.py", "w").write(
    "try:\n"
    "    import tensorflow.compat.v1 as _v1\n"
    "    from tensorflow.python.ops import control_flow_ops as _c\n"
    "    def _fallback(name):\n"
    "        if hasattr(_v1, name):\n"
    "            return getattr(_v1, name)\n"
    "        raise AttributeError(name)\n"
    "    _c.__getattr__ = _fallback\n"
    "    for _n in ('case', 'cond', 'while_loop'):\n"
    "        if _n not in vars(_c):\n"
    "            setattr(_c, _n, getattr(_v1, _n))\n"
    "except Exception as _e:\n"
    "    print('sitecustomize patch skipped:', _e)\n")
ENV = dict(os.environ, PYTHONPATH=f"{T}/patch:{T}/models/research:{T}/models/research/slim", TF_CPP_MIN_LOG_LEVEL="2")
sh(f"{PY} -c 'from tensorflow.python.ops import control_flow_ops as c; print(\"patched:\", c.case, c.cond, c.while_loop)'", env=ENV)

# ---------------------------------------------------------------- data
roots = [r for r in glob.glob("/kaggle/input/**/labels", recursive=True) if "/real/" not in r]
REAL = glob.glob("/kaggle/input/**/real/images", recursive=True)[0].rsplit("/", 1)[0]
CKPT = glob.glob("/kaggle/input/**/ckpt/ckpt-11.index", recursive=True)[0][:-len(".index")]
log(f"real at {REAL}, D0 ckpt {CKPT}")
# negatives: COCO val2017 images without a sports ball (category 37)
if not os.path.isdir(f"{T}/neg"):
    sh(f"cd {T} && wget -q http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip "
       f"&& wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q annotations_trainval2017.zip annotations/instances_val2017.json")
    ann = json.load(open(f"{T}/annotations/instances_val2017.json"))
    ball = {a["image_id"] for a in ann["annotations"] if a["category_id"] == 37}
    ok = sorted(im["file_name"] for im in ann["images"] if im["id"] not in ball)
    import random as _r
    _r.Random(0).shuffle(ok)
    os.makedirs(f"{T}/neg")
    for f in ok[:N_NEG]:
        os.rename(f"{T}/val2017/{f}", f"{T}/neg/{f}")
    log(f"negatives: {N_NEG} of {len(ok)} ball-free COCO images")
if not roots:
    z = glob.glob("/kaggle/input/**/*.zip", recursive=True)[0]
    sh(f"cd {T} && unzip -q -o {z}")
    roots = [f"{T}/labels"]
DATA = os.path.dirname(roots[0])
log(f"data at {DATA}")

stage = lambda name, body: open(f"{T}/{name}.py", "w").write(textwrap.dedent(body))

stage("make_records", f"""
import os, time, tensorflow as tf
from concurrent.futures import ThreadPoolExecutor
DATA, T = {DATA!r}, {T!r}
NAMES = {NAMES!r}
def feat_b(v): return tf.train.Feature(bytes_list=tf.train.BytesList(value=v))
def feat_f(v): return tf.train.Feature(float_list=tf.train.FloatList(value=v))
def feat_i(v): return tf.train.Feature(int64_list=tf.train.Int64List(value=v))
import glob
REAL, NEG = {REAL!r}, {T!r} + "/neg"
def example(i):
    if isinstance(i, int):
        fid = f"{{i:07d}}"; ip, lp = f"{{DATA}}/images/{{fid}}.jpg", f"{{DATA}}/labels/{{fid}}.txt"
    else:
        ip, lp = i; fid = os.path.basename(ip)
    img = open(ip, "rb").read()
    x0 = []; x1 = []; y0 = []; y1 = []; cls = []; txt = []
    for line in (open(lp) if lp else []):
        p = line.split()
        if len(p) != 5: continue
        c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
        a, b = max(0.0, cx - w / 2), min(1.0, cx + w / 2)
        d, e = max(0.0, cy - h / 2), min(1.0, cy + h / 2)
        if b <= a or e <= d: continue
        x0.append(a); x1.append(b); y0.append(d); y1.append(e); cls.append(c + 1); txt.append(NAMES[c].encode())
    return tf.train.Example(features=tf.train.Features(feature={{
        "image/encoded": feat_b([img]), "image/format": feat_b([b"jpeg"]),
        "image/filename": feat_b([fid.encode()]), "image/source_id": feat_b([fid.encode()]),
        "image/height": feat_i([480]), "image/width": feat_i([640]),
        "image/object/bbox/xmin": feat_f(x0), "image/object/bbox/xmax": feat_f(x1),
        "image/object/bbox/ymin": feat_f(y0), "image/object/bbox/ymax": feat_f(y1),
        "image/object/class/label": feat_i(cls), "image/object/class/text": feat_b(txt)}}))
def shard(job):
    name, s, ids = job
    with tf.io.TFRecordWriter(f"{{T}}/{{name}}-{{s:03d}}.tfrecord") as w:
        for i in ids:
            w.write(example(i).SerializeToString())
    return len(ids)
def write(name, lo, hi, shards):
    t = time.time(); ids = list(range(lo, hi))
    with ThreadPoolExecutor(shards) as ex:
        n = sum(ex.map(shard, [(name, s, ids[s::shards]) for s in range(shards)]))
    print(f"{{name}}: {{n}} frames in {{time.time() - t:.0f}}s", flush=True)
real = [(p, p.replace("/images/", "/labels/")[:-4] + ".txt") for p in sorted(glob.glob(REAL + "/images/*.jpg"))]
neg = [(p, None) for p in sorted(glob.glob(NEG + "/*.jpg"))]
def write_list(name, items, shards):
    import random; random.Random(1).shuffle(items)
    with ThreadPoolExecutor(shards) as ex:
        n = sum(ex.map(shard, [(name, s, items[s::shards]) for s in range(shards)]))
    print(f"{{name}}: {{n}} examples", flush=True)
write_list("train", list(range({CFG['train'][0]}, {CFG['train'][1]})) + real * {REAL_REPEAT} + neg, 64)
print("real frames", len(real), "negatives", len(neg), flush=True)
write("val", {CFG['val'][0]}, {CFG['val'][1]}, 16)
open(f"{{T}}/label_map.pbtxt", "w").write("".join(
    f"item {{{{ id: {{k + 1}} name: '{{n}}' }}}}\\n" for k, n in enumerate(NAMES)))
""")
if not glob.glob(f"{T}/train-*.tfrecord"):
    sh(f"{PY} {T}/make_records.py", env=ENV)
log("records ready")

# ---------------------------------------------------------------- config
BASE = "ssd_mobilenet_v2_320x320_coco17_tpu-8"
if not os.path.isdir(f"{T}/{BASE}"):
    sh(f"cd {T} && wget -q http://download.tensorflow.org/models/object_detection/tf2/20200711/{BASE}.tar.gz && tar xzf {BASE}.tar.gz")
STEPS, B = CFG["steps"], CFG["batch"]
stage("make_config", f"""
from object_detection.utils import config_util
T, BASE = {T!r}, {BASE!r}
cfg = config_util.get_configs_from_pipeline_file(f"{{T}}/{{BASE}}/pipeline.config")
cfg["model"].ssd.num_classes = 3
tc = cfg["train_config"]
tc.batch_size = {B}; tc.num_steps = {STEPS}; tc.use_bfloat16 = False
tc.fine_tune_checkpoint = {CKPT!r}; tc.fine_tune_checkpoint_type = "full"
# The "full" restore brings D0's global step (40000) with it, which is past any cosine schedule's end (lr = 0:
# run 1 did not train). A constant rate does not depend on the step.
tc.optimizer.momentum_optimizer.learning_rate.constant_learning_rate.learning_rate = 0.004
for r, pat in ((cfg["train_input_config"], "train-*.tfrecord"), (cfg["eval_input_configs"][0], "val-*.tfrecord")):
    r.label_map_path = f"{{T}}/label_map.pbtxt"
    del r.tf_record_input_reader.input_path[:]
    r.tf_record_input_reader.input_path.append(f"{{T}}/{{pat}}")
cfg["eval_config"].metrics_set[:] = ["coco_detection_metrics"]
config_util.save_pipeline_config(config_util.create_pipeline_proto_from_configs(cfg), f"{{T}}/cfg")
""")
sh(f"{PY} {T}/make_config.py", env=ENV)
sh(f"cp {T}/cfg/pipeline.config {W}/pipeline.config")

# ---------------------------------------------------------------- train
sh(f"cd {T}/models/research && {PY} object_detection/model_main_tf2.py "
   f"--pipeline_config_path={T}/cfg/pipeline.config --model_dir={T}/train "
   f"--checkpoint_every_n={max(100, STEPS // 10)} --alsologtostderr 2>&1 "
   f"| grep -E 'Step [0-9]+ per-step|loss|Error|error' | grep -v -i warning | tail -n 400 | tee {W}/train_log.txt",
   env=ENV)
log("training done")

# ---------------------------------------------------------------- export + INT8
sh(f"cd {T}/models/research && {PY} object_detection/export_tflite_graph_tf2.py "
   f"--pipeline_config_path={T}/cfg/pipeline.config --trained_checkpoint_dir={T}/train "
   f"--output_directory={T}/export --max_detections=30", env=ENV)
stage("convert", f"""
import numpy as np, tensorflow as tf, random
from PIL import Image
from object_detection.utils import config_util
DATA, T, W = {DATA!r}, {T!r}, {W!r}
rs = config_util.get_configs_from_pipeline_file(f"{{T}}/cfg/pipeline.config")["model"].ssd.image_resizer.fixed_shape_resizer
H, WD = rs.height, rs.width
print("model input", H, WD, flush=True)
ids = list(range({CFG['train'][0]}, {CFG['train'][1]}))
random.Random(0).shuffle(ids)
import glob as _g
paths = [f"{{DATA}}/images/{{i:07d}}.jpg" for i in ids[:150]] + sorted(_g.glob({REAL!r} + "/images/*.jpg"))[:150]
def rep():
    for p in paths:
        im = np.asarray(Image.open(p).convert("RGB").resize((WD, H)), np.float32)
        yield [(im / 127.5 - 1.0)[None]]
c = tf.lite.TFLiteConverter.from_saved_model(f"{{T}}/export/saved_model")
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.representative_dataset = rep
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
c.inference_input_type = tf.uint8
c.inference_output_type = tf.float32
tfl = c.convert()
open(f"{{W}}/model.tflite", "wb").write(tfl)
open(f"{{W}}/labels.txt", "w").write("\\n".join({NAMES!r}) + "\\n")
""")
sh(f"{PY} {T}/convert.py", env=ENV)
sh(f"mkdir -p {W}/ckpt && cp {T}/train/checkpoint $(ls -t {T}/train/ckpt-*.index | head -1 | sed 's/.index$//').* {W}/ckpt/")
log("exported")

# ---------------------------------------------------------------- evaluate the INT8 model on held-out renders
stage("evaluate", f"""
import json, os, time, numpy as np, tensorflow as tf
from PIL import Image, ImageDraw
DATA, W = {DATA!r}, {W!r}
NAMES = {NAMES!r}
it = tf.lite.Interpreter(model_path=f"{{W}}/model.tflite"); it.allocate_tensors()
inp = it.get_input_details()[0]; outs = it.get_output_details()
IH, IW = int(inp["shape"][1]), int(inp["shape"][2])
ids = list(range({CFG['val'][0]}, {CFG['val'][0]} + {CFG['eval_n']}))
def run(i):
    im = Image.open(f"{{DATA}}/images/{{i:07d}}.jpg").convert("RGB")
    it.set_tensor(inp["index"], np.asarray(im.resize((IW, IH)), np.uint8)[None]); it.invoke()
    o = [it.get_tensor(d["index"])[0] for d in outs]
    boxes = next(a for a in o if a.ndim == 2 and a.shape[-1] == 4)
    flat = [a for a in o if a.ndim == 1 and a.shape[0] == boxes.shape[0]]
    cls = next(a for a in flat if np.allclose(a, np.round(a)))
    sc = next(a for a in flat if a is not cls)
    n = int(next(a for a in o if a.size == 1).item())
    return im, boxes[:n], cls[:n].astype(int), sc[:n]
def gts(i):
    g = []
    for line in open(f"{{DATA}}/labels/{{i:07d}}.txt"):
        p = line.split()
        if len(p) == 5:
            c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
            g.append((c, cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2, w * IW))
    return g
def iou(a, b):
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0
dets = {{c: [] for c in range(3)}}; npos = {{c: 0 for c in range(3)}}
BINS = [(0, 10), (10, 18), (18, 28), (28, 45), (45, 1e9)]
hit = {{t: [[0, 0] for _ in BINS] for t in (0.3, 0.5)}}
lat = []
os.makedirs(f"{{W}}/samples", exist_ok=True)
for k, i in enumerate(ids):
    s = time.time(); im, bx, cl, sc = run(i); lat.append(time.time() - s)
    g = gts(i); used = set()
    for c in range(3): npos[c] += sum(1 for x in g if x[0] == c)
    for j in np.argsort(-sc):
        best, bi = 0, -1
        for gi, x in enumerate(g):
            if x[0] == cl[j] and gi not in used:
                v = iou(bx[j], x[1:5])
                if v > best: best, bi = v, gi
        tp = best >= 0.5
        if tp: used.add(bi)
        dets[int(cl[j])].append((float(sc[j]), tp))
    for t in hit:
        for x in g:
            b = next(q for q, (lo, hi) in enumerate(BINS) if lo <= x[5] < hi)
            hit[t][b][1] += 1
            hit[t][b][0] += any(cl[j] == x[0] and sc[j] >= t and iou(bx[j], x[1:5]) >= 0.5 for j in range(len(sc)))
    if k < 12:
        d = ImageDraw.Draw(im)
        for x in g: d.rectangle([x[2] * 640, x[1] * 480, x[4] * 640, x[3] * 480], outline=(0, 255, 0))
        for j in range(len(sc)):
            if sc[j] >= 0.3:
                y0, x0, y1, x1 = bx[j]
                d.rectangle([x0 * 640, y0 * 480, x1 * 640, y1 * 480], outline=(255, 0, 0))
                d.text((x0 * 640, y0 * 480 - 10), f"{{NAMES[cl[j]][:6]}} {{sc[j]:.2f}}", fill=(255, 0, 0))
        im.save(f"{{W}}/samples/{{i:07d}}.jpg")
def ap(c):
    d = sorted(dets[c], reverse=True); tp = np.cumsum([x[1] for x in d]); fp = np.cumsum([not x[1] for x in d])
    if not d or npos[c] == 0: return None
    rec = tp / npos[c]; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for q in range(len(mpre) - 2, -1, -1): mpre[q] = max(mpre[q], mpre[q + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
m = {{"mode": {MODE!r}, "steps": {STEPS}, "eval_images": len(ids),
     "AP50": {{NAMES[c]: ap(c) for c in range(3)}}, "gt_counts": {{NAMES[c]: npos[c] for c in range(3)}},
     "recall_by_width_px_at_model_input": {{str(t): {{f"{{lo}}-{{hi if hi < 1e9 else 'inf'}}": (h[0] / h[1] if h[1] else None, h[1])
                                 for (lo, hi), h in zip(BINS, hit[t])}} for t in hit}},
     "cpu_latency_ms_median": 1000 * float(np.median(lat)),
     "model_bytes": os.path.getsize(f"{{W}}/model.tflite"),
     "input": {{k: str(v) for k, v in inp.items() if k in ("shape", "dtype", "quantization")}}}}
json.dump(m, open(f"{{W}}/metrics.json", "w"), indent=1)
print(json.dumps(m, indent=1))
""")
sh(f"{PY} {T}/evaluate.py", env=ENV)
log("all done")
