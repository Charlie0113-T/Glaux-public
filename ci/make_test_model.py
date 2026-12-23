"""Makes ci/GlauxModel.mlpackage: a tiny, untrained stand-in for your model, so the Mac build check
can prove that Xcode compiles a model into the app. Same wrapper and convert() settings as notebook Part 13b.

    pip install torch coremltools
    python ci/make_test_model.py
"""
from pathlib import Path

import coremltools as ct
import torch
import torch.nn as nn

CLASSES = ["daisy", "dandelion", "roses", "tulips"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_SIZE = 224


class ForIPad(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).softmax(dim=1)


torch.manual_seed(0)
tiny = nn.Sequential(nn.Conv2d(3, 8, 3, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, len(CLASSES)))
example = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
graph = torch.export.export(ForIPad(tiny).eval(), (example,)).run_decompositions({})
mlmodel = ct.convert(
    graph,
    inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255, color_layout=ct.colorlayout.RGB)],
    classifier_config=ct.ClassifierConfig(CLASSES),
    compute_precision=ct.precision.FLOAT16,
    minimum_deployment_target=ct.target.iOS17,
)
mlmodel.short_description = "Glaux build-check model: untrained, not for use"
mlmodel.user_defined_metadata.update({"trained": "never (CI test model)", "exam_accuracy": "n/a", "arch": "tiny"})
out = Path(__file__).resolve().parent / "GlauxModel.mlpackage"
mlmodel.save(str(out))
print("wrote", out)
