#!/usr/bin/env python3
"""Export the ResNet18 feature extractor to ONNX (run once, on a PC with torch installed).

The Pi never needs torch: training and live inspection both run this ONNX file with
ONNX Runtime, so the features are identical in both places.

    python3 tools/export_backbone.py --weights resnet18_a1_0-d63eafa0.pth

Weights: timm "resnet18.a1_in1k" (ImageNet-1k, same architecture and layer names as
torchvision's resnet18). Download:
https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth
torchvision's own ImageNet weights (ResNet18_Weights.IMAGENET1K_V1) also work.

The graph: RGB 0..1 -> ImageNet normalisation -> conv1..layer3 -> layer2/layer3 upsampled
(nearest) to the 56 x 56 layer1 grid -> concatenated (448 channels) -> a fixed random subset
of N_FEATURES channels (seed 0), as in PaDiM.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.models import resnet18

MODEL_ROOT = Path(__file__).resolve().parents[1]
N_FEATURES = 100
SEED = 0


class Backbone(torch.nn.Module):
    def __init__(self, net, idx):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("idx", idx)

    def forward(self, x):
        n = self.net
        x = (x - self.mean) / self.std
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        f1 = n.layer1(x)
        f2 = n.layer2(f1)
        f3 = n.layer3(f2)
        size = f1.shape[-2:]
        f = torch.cat([f1, F.interpolate(f2, size=size, mode="nearest"),
                       F.interpolate(f3, size=size, mode="nearest")], dim=1)
        return torch.index_select(f, 1, self.idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help=".pth state dict; omit to use torchvision's download")
    ap.add_argument("--out", default=str(MODEL_ROOT / "backbone/resnet18_l123_f100.onnx"))
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()

    net = resnet18()
    if a.weights:
        net.load_state_dict(torch.load(a.weights, map_location="cpu"))
        src = Path(a.weights).name
        sha = hashlib.sha256(Path(a.weights).read_bytes()).hexdigest()
    else:
        from torchvision.models import ResNet18_Weights
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        src, sha = "torchvision ResNet18_Weights.IMAGENET1K_V1", None
    net.eval()
    g = torch.Generator().manual_seed(SEED)
    idx = torch.sort(torch.randperm(448, generator=g)[:N_FEATURES]).values
    model = Backbone(net, idx).eval()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 3, a.size, a.size)
    torch.onnx.export(model, x, str(out), input_names=["image"], output_names=["features"],
                      dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
                      opset_version=17, dynamo=False)
    info = {
        "file": out.name,
        "weights": src,
        "weights_sha256": sha,
        "layers": ["layer1", "layer2", "layer3"],
        "n_features": N_FEATURES,
        "feature_seed": SEED,
        "channel_index": idx.tolist(),
        "input": "RGB float32 0..1, N x 3 x H x W (normalisation is inside the graph)",
        "input_size": a.size,
        "grid": a.size // 4,
        "onnx_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
