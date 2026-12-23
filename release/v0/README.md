---
license: apache-2.0
pipeline_tag: image-classification
thumbnail: https://huggingface.co/EchoForgeEF/Glaux-v0/resolve/main/assets/glaux.jpg
tags:
- image-classification
- mobilenet-v2
- onnx
- coreml
- raspberry-pi
- ipad
- transfer-learning
---

<p align="center"><img src="https://huggingface.co/EchoForgeEF/Glaux-v0/resolve/main/assets/glaux.jpg" alt="Glaux: a statue of Athena with her owl, under a night sky" width="100%"></p>

# Glaux v0

Glaux is a small image model that looks through a camera and says which of seven everyday things it sees, or that it sees nothing. It is MobileNetV2, pretrained on ImageNet and retrained on 220 photos taken at home, and it runs live on an iPad. *Glaux* (γλαῦξ) is the Ancient Greek word for the little owl, Athena's bird.

This is a first version, made to learn how training an image model works. It knows the things it was trained on, in the place they were photographed. It is not a general object recognizer.

| | |
|---|---|
| **SEES** | Apple · Beer · Bowl · Filtered (a water dispenser) · Handsoap · Spoon · Yogurt, and Nothing |
| **BASE** | MobileNetV2, torchvision's `IMAGENET1K_V2` weights |
| **SIZE** | 2.2 million weights; 224 × 224 RGB input |
| **DATA** | 220 photos: 177 to train, 43 held out |
| **FILES** | `GlauxModel.mlpackage` (Core ML, float16) · `model_int8.onnx` · `model_fp32.onnx` · `labels.txt` · `model_info.json` |
| **TRAINED** | 2026-12-22, Google Colab |
| **AUTHOR** | Charles Tao · [stickmancharles.com](https://stickmancharles.com) · [echoforgeef.com](https://echoforgeef.com) |

## Results

| File | Runs on | Size | Held-out photos right |
|---|---|:-:|:-:|
| `GlauxModel.mlpackage` | iPad, iPhone, Mac | 4.6 MB | 43 of 43 (measured before conversion) |
| `model_int8.onnx` | Raspberry Pi 4 and other CPUs | 2.7 MB | 43 of 43 |
| `model_fp32.onnx` | anything with ONNX Runtime | 9.1 MB | 43 of 43 |

On an iPad Air (M2), the Neural Engine takes about 6 ms per frame, including cropping the camera picture, and keeps up with the camera at 30 frames per second.

**Don't read 43 of 43 as "100% accurate".** The held-out photos were picked at random from the same sessions as the training photos, so some are probably near-copies of photos the model studied. They were also used to choose the best epoch. And 43 photos is a small test. Glaux v0 has not been tested on fresh photos from another day or another room, where it should be expected to do worse.

## What it gets wrong

- **It doesn't know what it doesn't know.** It has to pick one of its eight labels. On 1,000 flower photos, none of which show anything it was trained on, it named one of its objects with at least 60% confidence 11% of the time (int8 model), most often "Apple". The app and the example below say "not sure" under 60%, which catches most of these, not all.
- **"Nothing" is thin.** It has only 22 photos, so an empty scene in a new place may be called something else.
- **It learned these objects, not the categories.** Another brand of yogurt or a different bowl may not be recognized.

## Use it

**Python**, on a computer or a Raspberry Pi:

```python
# pip install huggingface_hub onnxruntime pillow numpy
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

REPO = "EchoForgeEF/Glaux-v0"
info = json.load(open(hf_hub_download(REPO, "model_info.json")))
model = ort.InferenceSession(hf_hub_download(REPO, "model_int8.onnx"))

photo = ImageOps.exif_transpose(Image.open("photo.jpg")).convert("RGB")
photo = ImageOps.fit(photo, (224, 224))                       # the centre square, shrunk
x = (np.asarray(photo) / 255 - info["mean"]) / info["std"]    # the same preparation as in training
x = x.transpose(2, 0, 1)[None].astype(np.float32)             # 1 × 3 × 224 × 224

logits = model.run(None, {"image": x})[0][0]
probs = np.exp(logits - logits.max())
probs /= probs.sum()
best = probs.argmax()
print(info["labels"][best] if probs[best] >= 0.6 else "not sure", f"{probs[best]:.0%}")
```

**iPad, iPhone or Mac** (iOS 17 or macOS 14 and later): download the Core ML model and drag it into an Xcode project.

```bash
hf download EchoForgeEF/Glaux-v0 --include "GlauxModel.mlpackage/*" --local-dir .
```

It takes a 224 × 224 picture and returns `classLabel` and `classLabel_probs`. Normalizing and softmax happen inside the model. With Vision, set `imageCropAndScaleOption = .centerCrop`, so it sees the centre square as it did in training.

## Training

| | |
|---|---|
| **PHOTOS** | Apple 30 · Beer 30 · Bowl 30 · Spoon 30 · Yogurt 30 · Handsoap 26 · Filtered 22 · Nothing 22 |
| **SPLIT** | 80% to train, 20% held out, at random within each label |
| **AUGMENTATION** | random crop, flip, brightness, contrast, saturation and hue |
| **STAGE 1** | a new 8-label head only, 6 epochs, learning rate 1e-3 |
| **STAGE 2** | the head and the last 5 of 19 backbone blocks, 6 epochs, learning rate 1e-4 |
| **KEPT** | the epoch that did best on the held-out photos |
| **INT8** | static quantization with ONNX Runtime, calibrated on 100 training photos |

The first 14 blocks are unchanged from ImageNet. The photos were taken at home and are not published.

## Acknowledgements

Thank you to my sister, lily-luna-tao, who helped sort the training photos.

## Credits and license

- Base model: MobileNetV2 ([Sandler et al., 2018](https://arxiv.org/abs/1801.04381)), with pretrained weights from [torchvision](https://github.com/pytorch/vision) (BSD 3-Clause, copy in `LICENSE-torchvision.txt`), trained on ImageNet.
- This model: Apache-2.0.

```bibtex
@misc{tao2026glaux,
  title  = {Glaux v0},
  author = {Tao, Charles},
  year   = {2026},
  url    = {https://huggingface.co/EchoForgeEF/Glaux-v0}
}
```
