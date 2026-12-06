# OSNet-x0.25 INT8 (TFLite / LiteRT)

Pre-converted **TensorFlow Lite (LiteRT)** `INT8`-quantized version of **OSNet-x0.25** (Omni-Scale Network) only about **451** kilobytes in size. it's a tiny and compact AI model designed to run locally on phones (Android/iOS) or weak edge devices, and its function is to identify and track people in video.

Converted from the official [Torchreid (`deep-person-reid`)](https://github.com/KaiyangZhou/deep-person-reid) **ImageNet-pretrained** PyTorch weights (567 tensors, with `128 → 512` FC projection layer) so developers can use it directly in Android, iOS, or embedded pipelines without going through the PyTorch → ONNX → TensorFlow → TFLite conversion chain.



## What is it used for in practice?

The model does not identify the person by name and is not a facial recognition engine. Instead, it is used as a *visual fingerprint generator* (Feature Extractor) for object tracking (such as in security systems, crowd counting, or drones):

The model outputs a list of numbers (feature vector) that describes the person's general appearance - clothing colors, patterns, bag, body type, etc.

If the person disappears behind a pillar and returns, or moves from camera A to camera B, the system compares the lists of numbers and realizes that it is the same person (and saves the same ID number for him).

The original is in a completely different format. The researchers who developed OSNet (in the torchreid library) distributed the official model in PyTorch format (.pth) and with full precision (fp32), not in TFLite or **INT8**.

What you see here is a manual conversion (custom pipeline). To get to such a file, I took the original model and passed it through a chain of conversions, from PyTorch to **ONNX**, from there to TensorFlow, and finally conversion and compression (Quantization) to TFLite using calibration images (Calibration dataset) so that the accuracy is not affected.

---

## Model Specifications

| Property | Value |
| :--- | :--- |
| **File** | `osnet_x0_25_int8.tflite` |
| **File Size** | ~441 KiB (451,128 bytes) |
| **Architecture** | OSNet-x0.25 (Omni-Scale Network) |
| **Source Weights** | Torchreid ImageNet-pretrained (`osnet_x0_25_imagenet`) |
| **Quantization** | `INT8` internal weights & activations, `FLOAT32` I/O |
| **Input Tensor** | `[1, 256, 128, 3]` - `float32`, `NHWC` (`H=256, W=128`), `RGB` |
| **Output Tensor** | `[1, 512]` - `float32` feature embedding |

> **Note on Weights:** This model uses **ImageNet-pretrained** weights rather than weights fine-tuned on a dedicated Re-ID dataset (such as Market-1501 or MSMT17). It produces a 512-D visual embedding suitable for lightweight multi-object tracking (e.g., DeepSORT / StrongSORT / BoT-SORT pipelines), though discriminative accuracy between similarly dressed individuals will be lower than a Re-ID fine-tuned checkpoint.

---

## Preprocessing & Usage

Because the input and output tensors remain `float32`, you do not need manual input quantization/dequantization in your app code.

### 1. Input Preprocessing
Crop the detected person bounding box, resize to **128 × 256 (W × H)** in **RGB** order, scale pixel values to `[0, 1]`, and apply standard ImageNet normalization:

* **Mean:** `[0.485, 0.456, 0.406]`
* **Std:** `[0.229, 0.224, 0.225]`

```text
normalized_pixel = (pixel / 255.0 - mean) / std
```

### 2. Comparing Embeddings
L2-normalize the `[1, 512]` output vector and compute **Cosine Similarity** (or Cosine Distance `1 - similarity`) between detections to match identities across frames.

### Minimal Python Example

```python
import numpy as np
from PIL import Image
import tensorflow as tf  # or ai_edge_litert.interpreter

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize((128, 256), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.expand_dims(arr, axis=0)  # [1, 256, 128, 3]

interpreter = tf.lite.Interpreter(model_path="osnet_x0_25_int8.tflite")
interpreter.allocate_tensors()

input_idx = interpreter.get_input_details()[0]["index"]
output_idx = interpreter.get_output_details()[0]["index"]

interpreter.set_tensor(input_idx, preprocess("person_crop.jpg"))
interpreter.invoke()

embedding = interpreter.get_tensor(output_idx)[0]  # [512]
embedding = embedding / (np.linalg.norm(embedding) + 1e-12)  # L2 normalize
```

---

## Credits & References

* **Original Paper:** Kaiyang Zhou, Yongxin Yang, Andrea Cavallaro, Tao Xiang - *"Omni-Scale Feature Learning for Person Re-Identification"* (ICCV 2019).
* **Original Repository:** [KaiyangZhou/deep-person-reid (Torchreid)](https://github.com/KaiyangZhou/deep-person-reid)
* **TFLite INT8 Conversion & Packaging:** [LMLK-seal](https://github.com/LMLK-seal)

---

## License

This repository is distributed under the **MIT License**, following the original [Torchreid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/LICENSE) license.

```text
MIT License

Original OSNet / Torchreid implementation and weights:
Copyright (c) 2018-2021 Kaiyang Zhou

TFLite INT8 conversion and repository packaging:
Copyright (c) 2026 LMLK-seal

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
