# E2 run-4 model card

## Intended use

Detect FTC BioBuzz pollen and nectar balls using a Limelight 3A-compatible neural pipeline.

## Technical details

- Format: TensorFlow Lite (`.tflite`), full-integer INT8.
- Architecture: SSD-MobileNetV2.
- Input: 300 × 300 image.
- Classes: `yellow_pollen`, `red_nectar`, `blue_nectar` (in that order).
- File: `models/e2r4_ssd.tflite`.

## Known limitations

- It has not been tested live on the Limelight 3A.
- It may detect yellow tennis balls or similarly coloured objects as pollen.
- Results from another robot, camera mount, room, or field configuration may differ.
- It should not be used as the sole safety or match-critical decision signal without local validation.

## Before deployment

1. Load the model and labels into a Limelight neural pipeline.
2. Confirm class order and bounding-box output on representative images.
3. Run a local test with empty-field, clutter, and ball scenes.
4. Select a confidence threshold based on the team’s own false-detection tolerance.
