# FTC BioBuzz ball detector

An INT8 TensorFlow Lite SSD detector for the FTC BioBuzz game, prepared for the Limelight 3A. This repository is the small, shareable implementation package: it contains the released model and tools for preparing and evaluating compatible data. It deliberately does not include research papers, raw footage, datasets, or experiment outputs.

## Contents

- `models/e2r4_ssd.tflite` — released E2 run-4 detector (5 MB).
- `models/e2_ssd_labels.txt` — class IDs: `yellow_pollen`, `red_nectar`, `blue_nectar`.
- `tools/teacher_label.py` — labels new robot-camera footage with a YOLO teacher, with an optional second-opinion SSD check.
- `tools/evaluate.py` — evaluates an INT8 TFLite detector on a YOLO-format dataset.
- `training/train_e2.py` — Kaggle training script for the E2 recipe.

## Use on a Limelight 3A

The detector is a full-integer INT8, 300 × 300 SSD-MobileNetV2 model. Import `models/e2r4_ssd.tflite` into a Limelight neural pipeline and use the supplied labels in the order shown above. Test the pipeline on your own robot before use in a match: camera position, exposure, lighting, field elements, and ball condition can materially change results.

The model was evaluated offline; live Limelight 3A frame rate and behaviour have not yet been verified. It can mistake yellow tennis balls or similarly coloured objects for pollen.

## Training and evaluation

`training/train_e2.py` is intended for Kaggle and documents its expected datasets. The repository contains neither training images nor external model weights. You must provide data you are permitted to use and follow the licences of any dependencies or source datasets.

Example evaluation invocation:

```bash
python3 tools/evaluate.py DATASET_DIRECTORY results.json e2r4=models/e2r4_ssd.tflite
```

## Scope and attribution

This is a research release for FTC teams. The underlying model was fine-tuned using robot-camera frames, synthetic renders, and ball-free negatives. The real frames were first labelled by [Hive Vision](https://github.com/hivevisionftc/Hive-Vision)'s YOLOv8n model (AGPL-3.0), and the labels were then cleaned and checked by eye. Do not treat the included model as a replacement for testing on your own robot and field.

The tools reference external dependencies and models with their own terms; see their upstream documentation before redistributing derived work. This repository is released under the MIT + NO CLAUDE Licence (MITNC-1.0); see [`LICENSE`](LICENSE). Dependencies (for example Ultralytics, which `tools/teacher_label.py` imports) and the source datasets keep their own licences.
