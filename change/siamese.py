"""CHANGE-V2 Siamese U-Net (docs/gates/CHANGE-V2.md section 4). Shared encoder, |f(t1) - f(t2)| at every level."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CH = (16, 32, 64, 128)
BOTTLENECK = 256


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SiameseUNet(nn.Module):
    def __init__(self, in_ch=4):
        super().__init__()
        chans = (in_ch,) + CH
        self.enc = nn.ModuleList(block(chans[i], chans[i + 1]) for i in range(4))
        self.bottleneck = block(CH[-1], BOTTLENECK)
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip((BOTTLENECK,) + CH[::-1][:-1], CH[::-1]))
        self.dec = nn.ModuleList(block(2 * c, c) for c in CH[::-1])
        self.head = nn.Conv2d(CH[0], 1, 1)

    def features(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        return skips + [self.bottleneck(x)]

    def encode_pair(self, t1, t2):
        """One pass over the concatenated batch: BatchNorm statistics are symmetric in (t1, t2)."""
        f = self.features(torch.cat([t1, t2]))
        n = len(t1)
        return [torch.abs(a[:n] - a[n:]) for a in f]

    def forward(self, t1, t2):
        d = self.encode_pair(t1, t2)
        x = d[-1]
        for up, dec, skip in zip(self.up, self.dec, d[:-1][::-1]):
            x = dec(torch.cat([up(x), skip], 1))
        return self.head(x)[:, 0]  # logits


@torch.no_grad()
def predict_city(model, t1, t2, device):
    """Whole-city probabilities (H, W) as float32. Reflect-pad to a multiple of 16, crop back."""
    model.eval()
    h, w = t1.shape[1:]
    ph, pw = (-h) % 16, (-w) % 16
    pad = lambda a: F.pad(torch.from_numpy(a)[None].to(device), (0, pw, 0, ph), mode="reflect")
    return torch.sigmoid(model(pad(t1), pad(t2)))[0, :h, :w].float().cpu().numpy()


def random_batch(cities, rng, batch=16, size=96, p_identical=0.1):
    """cities: list of (t1, t2, label) normalised arrays. City chosen by pixel count, uniform location, flips and rot90."""
    w = np.array([c[2].size for c in cities], float)
    t1s, t2s, ys = [], [], []
    for _ in range(batch):
        a, b, y = cities[rng.choice(len(cities), p=w / w.sum())]
        i, j = rng.integers(0, y.shape[0] - size + 1), rng.integers(0, y.shape[1] - size + 1)
        a, b, y = a[:, i:i + size, j:j + size], b[:, i:i + size, j:j + size], y[i:i + size, j:j + size]
        if rng.random() < p_identical:
            b, y = a, np.zeros_like(y)
        k, fl = int(rng.integers(4)), bool(rng.integers(2))
        tf = lambda z: np.rot90(z[..., ::-1] if fl else z, k, axes=(-2, -1))
        t1s.append(tf(a).copy()); t2s.append(tf(b).copy()); ys.append(tf(y).copy())
    return tuple(torch.from_numpy(np.stack(z)) for z in (t1s, t2s)) + (torch.from_numpy(np.stack(ys)).float(),)


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice
