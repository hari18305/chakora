"""Runway corner detector: ResNet-18 features, a small top-down decoder, four heatmaps.

    image (3, H, W)
      -> ResNet-18 stages c2..c5 at strides 4, 8, 16, 32
      -> top-down decoder: start at c5, upsample x2 and add a 1x1 projection of the next
         finer stage, three times, back to stride 4 (a light feature pyramid)
      -> 1x1 conv to 4 heatmap logits (H/4, W/4), one per corner
      -> spatial softmax and soft-argmax -> (4, 2) corner coordinates in input pixels

Why soft-argmax and not the heatmap peak: the expected position under the softmax is
differentiable, so the loss can act on coordinates directly, and it is sub-pixel, which a
stride-4 argmax is not (it would be quantised to 4 px). Why a decoder with skip connections:
a runway 4 km out is about 12 px wide in the 960 px input, so the fine stride-4 and stride-8
features carry most of the detail.

Coordinates are continuous, pixel centres at +0.5, as in the labels. Heatmap cell j covers
input pixels [stride*j, stride*(j+1)), so its centre is stride*(j + 0.5).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

N_CORNERS = 4
STRIDE = 4


def soft_argmax(logits: torch.Tensor, stride: int = STRIDE) -> tuple[torch.Tensor, torch.Tensor]:
    """logits (B, K, h, w) -> (coords (B, K, 2) in input pixels, probabilities (B, K, h, w)).

    Computed in float32 even under mixed precision: a float16 softmax over ~33k cells loses
    the precision the sub-pixel coordinate depends on.
    """
    b, k, h, w = logits.shape
    prob = F.softmax(logits.float().reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
    xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) * stride
    ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) * stride
    x = (prob.sum(dim=2) * xs).sum(dim=-1)  # marginal over rows, then expectation over columns
    y = (prob.sum(dim=3) * ys).sum(dim=-1)
    return torch.stack([x, y], dim=-1), prob


class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CornerNet(nn.Module):
    def __init__(self, pretrained: bool = True, width: int = 128):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2  # 64 ch at /4, 128 at /8
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4  # 256 at /16, 512 at /32

        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (512, 256, 128, 64)])
        self.smooth = nn.ModuleList([ConvBNReLU(width, width) for _ in range(3)])
        self.head = nn.Sequential(ConvBNReLU(width, width), nn.Conv2d(width, N_CORNERS, 1))

    def backbone_parameters(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def head_parameters(self):
        for m in (self.lateral, self.smooth, self.head):
            yield from m.parameters()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x (B, 3, H, W) with H and W multiples of 32. Returns {"coords", "prob", "logits"}."""
        c2 = self.layer1(self.stem(x))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p = self.lateral[0](c5)
        for lateral, smooth, skip in zip(self.lateral[1:], self.smooth, (c4, c3, c2), strict=True):
            p = F.interpolate(p, size=skip.shape[-2:], mode="nearest") + lateral(skip)
            p = smooth(p)
        logits = self.head(p)
        coords, prob = soft_argmax(logits)
        return {"coords": coords, "prob": prob, "logits": logits}


def gaussian_targets(corners: torch.Tensor, shape: tuple[int, int], sigma_cells: float = 1.0,
                     stride: int = STRIDE) -> torch.Tensor:
    """Normalised Gaussian heatmaps (B, K, h, w) centred on corners (B, K, 2) in input pixels."""
    h, w = shape
    xs = (torch.arange(w, device=corners.device, dtype=torch.float32) + 0.5) * stride
    ys = (torch.arange(h, device=corners.device, dtype=torch.float32) + 0.5) * stride
    dx = (xs[None, None, None, :] - corners[..., 0, None, None]) / (sigma_cells * stride)
    dy = (ys[None, None, :, None] - corners[..., 1, None, None]) / (sigma_cells * stride)
    g = torch.exp(-0.5 * (dx**2 + dy**2))
    return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def corner_loss(out: dict[str, torch.Tensor], corners: torch.Tensor, heatmap_weight: float = 1.0,
                sigma_cells: float = 1.0) -> dict[str, torch.Tensor]:
    """Coordinate L1 (in heatmap cells) plus a heatmap term.

    The L1 term trains the sub-pixel position. On its own it lets the heatmap spread out or
    split into two blobs whose average is right; the heatmap term (cross-entropy against a
    Gaussian at the true corner) keeps it a single compact peak, which also makes the peak
    height usable as a confidence later.
    """
    coord = (out["coords"] - corners).abs().mean() / STRIDE
    target = gaussian_targets(corners, out["logits"].shape[-2:], sigma_cells)
    log_prob = F.log_softmax(out["logits"].float().flatten(2), dim=-1)
    heat = -(target.flatten(2) * log_prob).sum(-1).mean()
    return {"loss": coord + heatmap_weight * heat, "coord": coord.detach(), "heatmap": heat.detach()}
