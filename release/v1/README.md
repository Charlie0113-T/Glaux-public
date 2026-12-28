---
license: apache-2.0
pipeline_tag: image-classification
thumbnail: https://huggingface.co/EchoForgeEF/Glaux-v1/resolve/main/assets/glaux.jpg
tags:
- image-classification
- mobilenet-v2
- onnx
- coreml
- raspberry-pi
- ipad
- transfer-learning
---

<p align="center"><img src="https://huggingface.co/EchoForgeEF/Glaux-v1/resolve/main/assets/glaux.jpg" alt="Glaux: a statue of Athena with her owl, under a night sky" width="100%"></p>

# Glaux v1

Glaux is a small image model that looks through a camera and says which of 14 everyday things it sees, or that it sees nothing. It is MobileNetV2, pretrained on ImageNet and retrained on 508 photos, and it is built to run live on an iPad. *Glaux* (γλαῦξ) is the Ancient Greek word for the little owl, Athena's bird.

It was made to learn how training an image model works. It knows the things it was trained on, in the place they were photographed. It is not a general object recognizer.

| | |
|---|---|
| **SEES** | Apple · Beer · Book · Bowl · Calculator · Filtered (a water dispenser) · Handsoap · Keyboard · Lamp · Lily's Monkey · Macbook · Mouse · Spoon · Yogurt, and Nothing |
| **BASE** | MobileNetV2, torchvision's `IMAGENET1K_V2` weights |
| **SIZE** | 2.2 million weights; 224 × 224 RGB input |
| **DATA** | 508 photos: 408 to train, 100 held out |
| **FILES** | `GlauxModel.mlpackage` (Core ML, float16) · `model_int8.onnx` · `model_fp32.onnx` · `labels.txt` · `model_info.json` |
| **TRAINED** | 2026-12-28, Google Colab |
| **AUTHOR** | Charles Tao · [stickmancharles.com](https://stickmancharles.com) · [echoforgeef.com](https://echoforgeef.com) |

## What changed since v0

[Glaux v0](https://huggingface.co/EchoForgeEF/Glaux-v0) often gave one of its own labels to something it had never seen, and it had only 22 photos of Nothing. v1 has 90, including 30 varied ones from the COCO dataset, and seven new objects.

| | v0 | v1 |
|---|:-:|:-:|
| Objects, besides Nothing | 7 | 14 |
| Photos | 220 | 508 |
| Photos of Nothing | 22 | 90 |
| Held-out photos right | 43 of 43 | 99 of 100 |
| **Names an object that isn't there:** 1,000 flower photos | 11.3% | **0.3%** |
| **Names an object that isn't there:** 1,000 everyday photos from COCO | 11.0% | **0.7%** |

All scores are for the int8 model. "Names an object" means with at least 60% confidence, the level the app and the example below use. The COCO photos in this test were picked to leave out the training ones, and COCO lists no apple, bowl, spoon, book, keyboard, mouse or laptop in any of them.

**These two tests favour v1.** Its COCO training photos and both sets of test photos come from the internet, while every photo of an object was taken at home. So part of the gain may be that v1 learned what internet photos look like. How often it is wrong about unfamiliar things in front of a real camera has not been measured.

## Results

| File | Runs on | Size | Held-out photos right |
|---|---|:-:|:-:|
| `GlauxModel.mlpackage` | iPad, iPhone, Mac | 4.6 MB | 98 of 100 (measured before conversion) |
| `model_int8.onnx` | Raspberry Pi 4 and other CPUs | 2.7 MB | 99 of 100 |
| `model_fp32.onnx` | anything with ONNX Runtime | 9.1 MB | 98 of 100 |

The int8 model's one-photo lead is too small to mean anything.

**Don't read 99 of 100 as "99% accurate".** The held-out photos were picked at random from the same sessions as the training photos, so some are probably near-copies of photos the model studied. They were also used to choose the best epoch. Glaux v1 has not been tested on fresh photos from another day or another room, where it should be expected to do worse.

Speed has not been measured for v1. v0 has the same architecture and took about 6 ms per frame on an iPad Air (M2), including cropping the camera picture.

## What it gets wrong

- **Things that look like its objects.** On the 1,000 everyday photos it named an object seven times: four pictures of teddy bears and other soft toys were "Lily's Monkey", an orange was "Apple" (98% sure), and two phones were "Calculator" and "Book".
- **It learned these objects, not the categories.** In 109 COCO photos, someone else's bowl, laptop, book, keyboard, apple or spoon fills at least a third of the picture. v1 named the right kind of thing in 9 of them and said "Nothing" for 92.
- **It must pick one of its 15 labels.** Under 60% confidence, treat the answer as "not sure".

## Use it

**Python**, on a computer or a Raspberry Pi:

```python
# pip install huggingface_hub onnxruntime pillow numpy
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

REPO = "EchoForgeEF/Glaux-v1"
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
hf download EchoForgeEF/Glaux-v1 --include "GlauxModel.mlpackage/*" --local-dir .
```

It takes a 224 × 224 picture and returns `classLabel` and `classLabel_probs`. Normalizing and softmax happen inside the model. With Vision, set `imageCropAndScaleOption = .centerCrop`, so it sees the centre square as it did in training.

## Training

| | |
|---|---|
| **OBJECTS** | Lamp 37 · Macbook 33 · Lily's Monkey 32 · Keyboard 31 · Mouse 31 · Apple 30 · Beer 30 · Bowl 30 · Spoon 30 · Yogurt 30 · Book 29 · Calculator 27 · Handsoap 26 · Filtered 22 |
| **NOTHING** | 90: 60 taken at home and 30 from COCO val2017 |
| **SPLIT** | 80% to train, 20% held out, at random within each label |
| **AUGMENTATION** | random crop, flip, brightness, contrast, saturation and hue |
| **STAGE 1** | a new 15-label head only, 6 epochs, learning rate 1e-3 |
| **STAGE 2** | the head and the last 5 of 19 backbone blocks, 6 epochs, learning rate 1e-4 |
| **KEPT** | the epoch that did best on the held-out photos |
| **INT8** | static quantization with ONNX Runtime, calibrated on 100 training photos |

The first 14 blocks are unchanged from ImageNet. None of the training photos are published here: the ones taken at home are private, and the COCO ones belong to the people who took them.

## Acknowledgements

Thank you to my sister, lily-luna-tao, who helped sort the training photos.

## Credits and license

- Base model: MobileNetV2 ([Sandler et al., 2018](https://arxiv.org/abs/1801.04381)), with pretrained weights from [torchvision](https://github.com/pytorch/vision) (BSD 3-Clause, copy in `LICENSE-torchvision.txt`), trained on ImageNet.
- 30 of the Nothing photos: [COCO](https://cocodataset.org) val2017 ([Lin et al., 2014](https://arxiv.org/abs/1405.0312)). COCO's annotations are CC BY 4.0. Its photos come from Flickr, and each keeps its own license, some of them non-commercial.
- This model: Apache-2.0.

```bibtex
@misc{tao2026glauxv1,
  title  = {Glaux v1},
  author = {Tao, Charles},
  year   = {2026},
  url    = {https://huggingface.co/EchoForgeEF/Glaux-v1}
}
```
