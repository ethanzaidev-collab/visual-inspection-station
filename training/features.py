"""The frozen, pretrained feature extractor of the anomaly check, exported to ONNX.

Layers 2 and 3 of a ResNet-18 with timm's a1_in1k weights: 384 numbers per 8-pixel cell. DINOv2 ViT-S
was compared on the validation splits. It found slightly more, but its file is eight times as large.
"""

from __future__ import annotations

import hashlib

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from inspection.spec import PART, ROOT
from training.clean import strip_metadata

WEIGHTS = ROOT / "data" / "external" / "weights" / "resnet18.a1_in1k.safetensors"
SOURCE = {
    "network": "resnet18, stages 1 to 3",
    "weights": "https://huggingface.co/timm/resnet18.a1_in1k/resolve/main/model.safetensors",
    "sha256": "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612",
    "license": "Apache-2.0",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _weights():
    if not WEIGHTS.exists():
        raise SystemExit(f"{WEIGHTS} is missing.\nDownload it (47 MB) from {SOURCE['weights']}")
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SOURCE["sha256"]:
        raise SystemExit(f"{WEIGHTS} is not the expected file: its hash differs.")
    return load_file(WEIGHTS)


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=None)
        net.load_state_dict(_weights())
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, crop):
        x = (crop.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        a = self.layer2(self.layer1(self.stem(x)))
        b = self.layer3(a)
        a, b = (F.avg_pool2d(t, 3, 1, 1) for t in (a, b))
        b = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        out = torch.cat([F.normalize(a, dim=1), F.normalize(b, dim=1)], 1)
        return F.normalize(out, dim=1).permute(0, 2, 3, 1)


def export(path):
    w, h = PART.crop_px
    example = torch.zeros((2, h, w, 3), dtype=torch.uint8)
    torch.onnx.export(
        Features().eval(), (example,), str(path), input_names=["crop"], output_names=["features"],
        dynamic_shapes={"crop": {0: torch.export.Dim("n", min=1, max=256)}}, external_data=False, verbose=False,
    )  # fmt: skip
    strip_metadata(path)
