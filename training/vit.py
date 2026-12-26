"""DINOv2 ViT-S/14 (Oquab et al., 2023; code and weights Apache-2.0) as a feature extractor, written out in plain PyTorch.

Only what is needed to read features from an inner layer of the frozen network.
"""

from __future__ import annotations

import hashlib

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from inspection.spec import ROOT

WEIGHTS = ROOT / "data" / "external" / "weights" / "dinov2-small.safetensors"
SOURCE = {
    "network": "DINOv2 ViT-S/14",
    "weights": "https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors",
    "sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    "license": "Apache-2.0",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WIDTH, HEADS, DEPTH, PATCH = 384, 6, 12, 14


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6)
        self.qkv, self.out = nn.Linear(WIDTH, WIDTH * 3), nn.Linear(WIDTH, WIDTH)
        self.fc1, self.fc2 = nn.Linear(WIDTH, WIDTH * 4), nn.Linear(WIDTH * 4, WIDTH)
        self.scale1, self.scale2 = nn.Parameter(torch.ones(WIDTH)), nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        n, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(n, t, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, c)
        x = x + self.scale1 * self.out(a)
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


def _weights():
    if not WEIGHTS.exists():
        raise SystemExit(f"{WEIGHTS} is missing.\nDownload it (88 MB) from {SOURCE['weights']}")
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SOURCE["sha256"]:
        raise SystemExit(f"{WEIGHTS} is not the expected file: its hash differs.")
    return load_file(WEIGHTS)


class Tokens(nn.Module):
    """Pictures (bytes, N x H x W x 3, sides divisible by 14) -> the patch tokens after each wanted layer, N x L x T x 384."""

    def __init__(self, layers: tuple[int, ...]):
        super().__init__()
        self.layers = layers
        w = _weights()
        self.patch = nn.Conv2d(3, WIDTH, PATCH, PATCH)
        self.patch.load_state_dict({k: w[f"embeddings.patch_embeddings.projection.{k}"] for k in ("weight", "bias")})
        self.cls, self.position = nn.Parameter(w["embeddings.cls_token"]), nn.Parameter(w["embeddings.position_embeddings"])
        self.blocks = nn.ModuleList(Block() for _ in range(max(layers)))
        for i, b in enumerate(self.blocks):
            p = f"encoder.layer.{i}."
            state = {"scale1": w[p + "layer_scale1.lambda1"], "scale2": w[p + "layer_scale2.lambda1"]}
            for kind in ("weight", "bias"):
                state[f"qkv.{kind}"] = torch.cat([w[f"{p}attention.attention.{x}.{kind}"] for x in ("query", "key", "value")])
                state[f"out.{kind}"] = w[f"{p}attention.output.dense.{kind}"]
                state |= {f"{x}.{kind}": w[f"{p}mlp.{x}.{kind}"] for x in ("fc1", "fc2")}
                state |= {f"{x}.{kind}": w[f"{p}{x}.{kind}"] for x in ("norm1", "norm2")}
            b.load_state_dict(state)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def positions(self, h: int, w: int):
        side = int((self.position.shape[1] - 1) ** 0.5)
        grid = self.position[:, 1:].reshape(1, side, side, WIDTH).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
        return self.position[:, :1], grid.flatten(2).transpose(1, 2)

    def forward(self, picture):
        x = self.patch((picture.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std)
        first, rest = self.positions(*x.shape[2:])
        x = torch.cat([(self.cls + first).expand(len(x), -1, -1), x.flatten(2).transpose(1, 2) + rest], 1)
        out = []
        for i, b in enumerate(self.blocks, 1):
            x = b(x)
            if i in self.layers:
                out.append(F.normalize(x[:, 1:], dim=-1))
        return torch.stack(out, 1)
