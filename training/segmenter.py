"""A small encoder-decoder, trained from scratch, that marks where each known defect is.

Input: a straightened crop as raw bytes. Output: one probability map per class, at half size.
No pretrained weights, so there is no third-party weight license to carry.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.clean import strip_metadata


def _block(i, o, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )  # fmt: skip


class Segmenter(nn.Module):
    def __init__(self, classes: int, width: int = 16):
        super().__init__()
        c = [width, width * 2, width * 4, width * 6]
        self.d1, self.d2, self.d3, self.d4 = (
            _block(3, c[0], 2),
            _block(c[0], c[1], 2),
            _block(c[1], c[2], 2),
            _block(c[2], c[3], 2),
        )
        self.u3, self.u2, self.u1 = _block(c[3] + c[2], c[2]), _block(c[2] + c[1], c[1]), _block(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], classes, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(a)
        c = self.d3(b)
        d = self.d4(c)
        c = self.u3(torch.cat([F.interpolate(d, scale_factor=2.0, mode="nearest"), c], 1))
        b = self.u2(torch.cat([F.interpolate(c, scale_factor=2.0, mode="nearest"), b], 1))
        a = self.u1(torch.cat([F.interpolate(b, scale_factor=2.0, mode="nearest"), a], 1))
        return self.head(a)


class Deployed(nn.Module):
    """What is exported: bytes in, probabilities out, so that no caller can get the scaling wrong."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, crop):
        x = crop.permute(0, 3, 1, 2).float() / 255.0
        return torch.sigmoid(self.net((x - 0.45) / 0.22))


def _loss(logits, target):
    """Focal loss, with every class weighed by its own defective pixels.

    A chip covers one pixel in four thousand. Averaged over all pixels and classes, its loss is so
    small that the network settles for never reporting one: the first version of this did just that.
    """
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    miss = (p - target).abs()
    focal = (miss**2 * ce).sum((0, 2, 3)) / target.sum((0, 2, 3)).clamp(min=200)
    present = target.sum((0, 2, 3)) > 0
    inter, total = (p * target).sum((0, 2, 3)), (p + target).sum((0, 2, 3))
    dice = 1 - 2 * inter / total.clamp(min=1)
    return focal.sum() + (dice * present).sum() / present.sum().clamp(min=1)


def _epoch_order(rng, masks_present, n):
    """A third of each epoch are parts without any marked defect; the rest is split evenly over the classes."""
    groups = [
        np.flatnonzero(~masks_present.any(1)),
        *(np.flatnonzero(masks_present[:, c]) for c in range(masks_present.shape[1])),
    ]
    share = [1 / 3] + [2 / 3 / (len(groups) - 1)] * (len(groups) - 1)
    picks = [rng.choice(g, int(n * s), replace=int(n * s) > len(g)) for g, s in zip(groups, share, strict=True) if len(g)]
    return rng.permutation(np.concatenate(picks))


def train(crops, masks, *, epochs, batch=32, lr=3e-3, width=16, seed=0, log=print, start=None) -> tuple[Segmenter, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Segmenter(masks.shape[1], width).to(memory_format=torch.channels_last)
    if start is not None:
        net.load_state_dict(start)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = (len(crops) // batch + 1) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    history, present = [], masks.any((2, 3))
    for epoch in range(epochs):
        t0, losses, order = time.perf_counter(), [], _epoch_order(rng, present, len(crops))
        net.train()
        for k in range(0, len(order) - batch + 1, batch):
            idx = np.sort(order[k : k + batch])
            x = torch.from_numpy(crops[idx]).permute(0, 3, 1, 2).float().div_(255)
            # The station's light and sensor vary a little more than the renderer's do.
            gain = 1 + (torch.from_numpy(rng.random((batch, 1, 1, 1), np.float32)) - 0.5) * 0.24
            x = (x * gain + torch.from_numpy(rng.standard_normal(x.shape, np.float32)) * 0.006).clamp_(0, 1)
            x = ((x - 0.45) / 0.22).contiguous(memory_format=torch.channels_last)
            y = torch.from_numpy(masks[idx].astype(np.float32))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = net(x)
            loss = _loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        history.append(
            {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 5), "seconds": round(time.perf_counter() - t0, 1)}
        )
        log(history[-1])
    return net.eval(), history


def export(net: Segmenter, path, crop_hw):
    h, w = crop_hw
    example = torch.zeros((2, h, w, 3), dtype=torch.uint8)
    torch.onnx.export(
        Deployed(net).eval(), (example,), str(path), input_names=["crop"], output_names=["defects"],
        dynamic_shapes={"crop": {0: torch.export.Dim("n", min=1, max=256)}}, external_data=False, verbose=False,
    )  # fmt: skip
    strip_metadata(path)
