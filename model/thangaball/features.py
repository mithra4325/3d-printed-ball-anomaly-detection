"""ResNet18 (layer1-3) patch features on ONNX Runtime.

The ONNX graph (models/backbone/*.onnx, made by tools/export_backbone.py) contains the ImageNet
normalisation and the PaDiM random channel selection, so this module only feeds RGB crops.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKBONE = MODEL_ROOT / "backbone" / "resnet18_l123_f100.onnx"


class FeatureExtractor:
    def __init__(self, onnx_path: str | Path = DEFAULT_BACKBONE, threads: int = 4) -> None:
        import onnxruntime as ort

        self.path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = self.path.with_suffix(".json")
        self.info = json.loads(meta.read_text()) if meta.exists() else {}

    def __call__(self, crops: np.ndarray | list[np.ndarray], batch: int = 8) -> np.ndarray:
        """crops: uint8 RGB, (N, H, W, 3) or a list of (H, W, 3). Returns float32 (N, C, h, w)."""
        if isinstance(crops, np.ndarray) and crops.ndim == 3:
            crops = crops[None]
        out = []
        for i in range(0, len(crops), batch):
            x = np.stack(crops[i:i + batch]).astype(np.float32) / 255.0
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            out.append(self.session.run(None, {self.input_name: x})[0])
        return np.concatenate(out).astype(np.float32)
