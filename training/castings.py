"""Two defect finders for real castings, taught by real defects (eval/castings.py says what the pictures are).

    python -m training.castings tokens        reads every training and validation picture with DINOv2 (an hour, 42 GB)
    python -m training.castings heads         trains three small heads on those tokens
    python -m training.castings net           trains a ResNet-18 end to end (an hour and a half)
    python -m training.castings limits        measures both on the validation parts and writes the limits

Everything goes to data/generated/castings/ except the limits. The published boxes lack their lower edge. So both are
taught the same way: inside the columns of a box, from its upper edge down, at least one spot has to look like that
defect; outside, none may.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from eval.castings import KINDS, LIMITS, Picture, combine, pictures
from inspection.spec import ROOT
from training.features import MEAN, STD
from training.features import _weights as resnet_weights
from training.vit import Tokens

OUT = ROOT / "data" / "generated" / "castings"
LAYERS, SIDE, GRID, WIDTH = (4, 10, 12), 770, 55, 256  # 770 / 14 = 55 tokens a side
NET_SIDE, NET_GRID = 640, 80
SPOTS = 3  # a picture's score for a defect: the mean of its three strongest spots
SEEDS = (0, 1, 2)


def pool(z: torch.Tensor) -> torch.Tensor:
    return z.flatten(2).topk(SPOTS, -1).values.mean(-1)


def picture_bytes(p: Picture, side: int) -> np.ndarray:
    with Image.open(p.path) as img:
        img = img.convert("RGB")
        return np.asarray(img if img.size == (side, side) else img.resize((side, side), Image.Resampling.BICUBIC))


def where_it_may_be(parts: list[Picture], grid: int) -> torch.Tensor:
    out = np.zeros((len(parts), len(KINDS), grid, grid), bool)
    for i, p in enumerate(parts):
        for d in p.defects() if p.kinds else ():
            left, right = int(max(0, d.left) * grid), int(np.ceil(min(1, d.right) * grid))
            top = int(max(0, min(0.99, d.top)) * grid)
            out[i, KINDS.index(d.kind), max(0, top - 1) :, max(0, left - 1) : right + 1] = True
    return torch.from_numpy(out)


class Head(nn.Module):
    """From the tokens of a frozen DINOv2 to one map per kind of defect."""

    def __init__(self, width: int = 96):
        super().__init__()
        self.a = nn.Conv2d(WIDTH, width, 1)
        self.b = nn.Conv2d(width, width, 3, padding=1)
        self.c = nn.Conv2d(width, len(KINDS), 1)
        self.d = nn.Dropout2d(0.2)
        self.n = nn.GroupNorm(8, width)
        nn.init.constant_(self.c.bias, -4.0)

    def forward(self, x):
        return self.c(F.gelu(self.n(self.b(F.gelu(self.a(self.d(x)))))))


class Net(nn.Module):
    """A ResNet-18 that learns in all its layers, with maps of 8-pixel cells: the smallest inclusions are 12 pixels wide."""

    def __init__(self, width: int = 96, pretrained: bool = True):
        super().__init__()
        n = resnet18(weights=None)
        if pretrained:
            n.load_state_dict(resnet_weights())
        self.stem = nn.Sequential(n.conv1, n.bn1, n.relu, n.maxpool)
        self.l1, self.l2, self.l3, self.l4 = n.layer1, n.layer2, n.layer3, n.layer4
        self.p2, self.p3, self.p4 = nn.Conv2d(128, width, 1), nn.Conv2d(256, width, 1), nn.Conv2d(512, width, 1)
        self.m = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU(), nn.Dropout2d(0.1))
        self.out = nn.Conv2d(width, len(KINDS), 1)
        nn.init.constant_(self.out.bias, -4.0)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        a = self.l2(self.l1(self.stem(x)))
        b = self.l3(a)
        c = self.l4(b)
        y = self.p3(b) + F.interpolate(self.p4(c), scale_factor=2.0)
        return self.out(self.m(self.p2(a) + F.interpolate(y, scale_factor=2.0)))


def taught(z, region, truth, weight):
    """Inside the region at least one spot has to fire, outside none."""
    inside, outside = pool(z.masked_fill(~region, -20.0)), pool(z.masked_fill(region, -20.0))
    return ((weight * truth * F.softplus(-inside)).sum() + F.softplus(outside).sum()) / len(z)


def truth_of(parts: list[Picture]) -> np.ndarray:
    return np.array([[k in p.kinds for k in KINDS] for p in parts], np.float32)


def rare_weight(truth: np.ndarray) -> torch.Tensor:
    rate = truth.mean(0)
    return torch.from_numpy(np.clip((1 - rate) / rate, None, 30) ** 0.5)


def read_tokens():
    OUT.mkdir(parents=True, exist_ok=True)
    parts, net = pictures("train", "val"), Tokens(LAYERS).eval()
    shape = (len(parts), GRID * GRID, 384)
    maps = [np.lib.format.open_memmap(OUT / f"L{n}.npy", mode="w+", dtype=np.float16, shape=shape) for n in LAYERS]
    for i, p in enumerate(parts):
        with torch.inference_mode():
            f = net(torch.from_numpy(picture_bytes(p, SIDE)[None].copy()))[0].numpy().astype(np.float16)
        for k, m in enumerate(maps):
            m[i] = f[k]
    compress(parts, maps)


def compress(parts, maps):
    """1,152 numbers per token to 256, by the main directions of the training pictures."""
    rng = np.random.default_rng(0)
    train = np.array([i for i, p in enumerate(parts) if p.split == "train"])
    pick = np.sort(rng.choice(train, 600, replace=False))
    x = [np.concatenate([m[i] for m in maps], 1)[rng.choice(GRID * GRID, 200, replace=False)] for i in pick]
    x = np.concatenate(x).astype(np.float32)
    mean = x.mean(0)
    w, v = np.linalg.eigh(np.cov((x - mean).T))
    w, v = w[::-1][:WIDTH], v[:, ::-1][:, :WIDTH]
    turn = (v / np.sqrt(w + 1e-4 * w[0])).astype(np.float32)
    np.savez(OUT / "compress.npz", mean=mean, T=turn)
    out = np.lib.format.open_memmap(OUT / "tokens.npy", mode="w+", dtype=np.float16, shape=(len(parts), GRID * GRID, WIDTH))
    for i in range(len(parts)):
        out[i] = (np.concatenate([m[i] for m in maps], 1).astype(np.float32) - mean) @ turn


def as_map(tokens) -> torch.Tensor:
    return torch.from_numpy(np.asarray(tokens, np.float32)).transpose(1, 2).reshape(len(tokens), WIDTH, GRID, GRID)


def train_heads(epochs: int = 14, lr: float = 2e-3, batch: int = 32):
    parts, x = pictures("train", "val"), np.load(OUT / "tokens.npy", mmap_mode="r")
    region, truth = where_it_may_be(parts, GRID), torch.from_numpy(truth_of(parts))
    train = np.array([i for i, p in enumerate(parts) if p.split == "train"])
    weight, n = rare_weight(truth_of(parts)[train]), len(train) // batch
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng, net = np.random.default_rng(seed), Head()
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n, pct_start=0.2)
        for _ in range(epochs):
            order = rng.permutation(train)
            for b in range(n):
                i = np.sort(order[b * batch : (b + 1) * batch])
                f, r = as_map(np.stack([x[j] for j in i])), region[i]
                if rng.random() < 0.5:
                    f, r = f.flip(3), r.flip(3)
                opt.zero_grad()
                taught(net(f), r, truth[i], weight).backward()
                opt.step()
                plan.step()
        torch.save(net.state_dict(), OUT / f"head{seed}.pt")


def train_net(epochs: int = 12, batch: int = 16):
    parts = pictures("train")
    region, truth = where_it_may_be(parts, NET_GRID), torch.from_numpy(truth_of(parts))
    weight, n = rare_weight(truth_of(parts)), len(parts) // batch
    torch.manual_seed(0)
    rng, net = np.random.default_rng(0), Net()
    old = [p for k, p in net.named_parameters() if k.split(".")[0] in ("stem", "l1", "l2", "l3", "l4")]
    new = [p for k, p in net.named_parameters() if k.split(".")[0] not in ("stem", "l1", "l2", "l3", "l4")]
    opt = torch.optim.AdamW([{"params": old, "lr": 2e-4}, {"params": new, "lr": 2e-3}], weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 2e-3], total_steps=epochs * n, pct_start=0.15)
    for _ in range(epochs):
        net.train()
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()  # its averages come from a million photographs, not from sixteen castings
        order = rng.permutation(len(parts))
        for b in range(n):
            i = np.sort(order[b * batch : (b + 1) * batch])
            x, r = torch.from_numpy(np.stack([picture_bytes(parts[j], NET_SIDE) for j in i])), region[i]
            if rng.random() < 0.5:
                x, r = x.flip(2), r.flip(3)
            x = (x.float() * float(rng.uniform(0.8, 1.2))).clamp(0, 255)
            if rng.random() < 0.5:
                x = x[..., torch.from_numpy(rng.permutation(3))]  # the colours only say from where the light came
            opt.zero_grad()
            taught(net(x), r, truth[i], weight).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            plan.step()
    torch.save(net.state_dict(), OUT / "net.pt")


class Finder:
    """Both finders side by side. ``maps`` gives one map per kind of defect, ``score`` one number per kind."""

    def __init__(self):
        self.tokens = Tokens(LAYERS).eval()
        with np.load(OUT / "compress.npz") as z:
            self.mean, self.turn = z["mean"], z["T"]
        self.heads = []
        for seed in SEEDS:
            head = Head()
            head.load_state_dict(torch.load(OUT / f"head{seed}.pt", weights_only=True))
            self.heads.append(head.eval())
        self.net = Net(pretrained=False)
        self.net.load_state_dict(torch.load(OUT / "net.pt", weights_only=True))
        self.net.eval()

    def read(self, p: Picture) -> np.ndarray:
        """The tokens of the wanted layers, layers x tokens x 384."""
        with torch.inference_mode():
            return self.tokens(torch.from_numpy(picture_bytes(p, SIDE)[None].copy()))[0].numpy()

    @torch.inference_mode()
    def look(self, p: Picture, tokens: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean map of the heads and the map of the network, each kinds x side x side."""
        f = self.read(p) if tokens is None else tokens
        f = (np.concatenate(list(f.astype(np.float16)), 1).astype(np.float32) - self.mean) @ self.turn
        f = as_map(f[None].astype(np.float16))
        heads = torch.stack([h(f)[0] for h in self.heads])
        return heads, self.net(torch.from_numpy(picture_bytes(p, NET_SIDE)[None].copy()))[0]


def write_limits():
    """The limits: so high that 2, 5 or 10 in 100 good validation pictures are above."""
    parts, finder = pictures("val"), Finder()
    rows = []
    for p in parts:
        heads, net = finder.look(p)
        rows.append((pool(heads).mean(0).numpy(), pool(net[None])[0].numpy()))
    score = combine(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
    bad = np.array([bool(p.kinds) for p in parts])
    out = {
        f"{share:.0%}": {"limit": float(np.quantile(score[~bad], 1 - share)), "found_on_validation": 0.0}
        for share in (0.02, 0.05, 0.1)
    }
    for v in out.values():
        v["found_on_validation"] = round(float((score[bad] > v["limit"]).mean()), 4)
    LIMITS.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    steps = {"tokens": read_tokens, "heads": train_heads, "net": train_net, "limits": write_limits}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
