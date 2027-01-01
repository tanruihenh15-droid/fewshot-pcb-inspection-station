#!/usr/bin/env python3
"""Export EfficientNet-B4 up to its last stride-16 stage (ImageNet weights, frozen) for the Hailo-8.

Stage 2 of the backbone funnel (board_backbone_comparison.ipynb, 2026-10-29) ranked this backbone
2nd of 13 on the custom board (later-day image AUROC 0.951, WRN50 l3 0.899), with the same rule as
WRN: the output of the last stride-16 stage (torchvision `features.5`, 160 channels), 3x3 local
average and L2 per patch on the host. Exactly as wrn_export.py: only the convolutions run on the
chip, the graph ends at the raw stage output [1, 160, 48, 48], the ImageNet normalisation leaves the
graph (the DFC's `normalization()` does it), and the host post-processing is wrn_post.host_features.

Checks: onnxruntime output == torch output, and host post-processing == the notebook's features.
Run in the CPU torch venv (setup_torchcpu.sh), from ~/hailo_work:
    ~/torchcpu/bin/python effb4_export.py
"""
import glob

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchvision

from wrn_post import host_features  # the same host code the WRN backbone uses

OUT = "effb4_s16.onnx"


class UpToStride16(torch.nn.Module):
    """torchvision efficientnet_b4.features[0..5]: the last stage at stride 16 (`features.5`)"""

    def __init__(self, m):
        super().__init__()
        self.body = torch.nn.Sequential(*list(m.features.children())[:6])

    def forward(self, x):
        return self.body(x)


def main():
    m = torchvision.models.efficientnet_b4(weights="IMAGENET1K_V1").eval()
    net = UpToStride16(m).eval()
    x = torch.randn(1, 3, 768, 768)
    with torch.no_grad():
        shape = tuple(net(x).shape)
    assert shape == (1, 160, 48, 48), f"stride-16 output {shape}, expected (1, 160, 48, 48)"
    try:
        torch.onnx.export(net, x, OUT, input_names=["image"], output_names=["s16"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
    except TypeError:                      # an exporter without the `dynamo` switch
        torch.onnx.export(net, x, OUT, input_names=["image"], output_names=["s16"],
                          opset_version=17, do_constant_folding=True)
    import onnx
    g = onnx.load(OUT)
    ops = {}
    for n in g.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"wrote {OUT}: {len(g.graph.node)} nodes {dict(sorted(ops.items()))}")

    # 1. onnxruntime vs torch on a real registered frame
    p = sorted(glob.glob("backbone_inputs/v3_normal/*.png"))[0]
    rgb = cv2.imread(p)[:, :, ::-1].astype(np.float32) / 255.0
    xn = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32).transpose(2, 0, 1)[None]
    with torch.no_grad():
        t = net(torch.from_numpy(xn)).numpy()
    o = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"]).run(None, {"image": xn})[0]
    print(f"onnxruntime vs torch: shape {o.shape}, max|diff|/max|x| {np.abs(o - t).max() / np.abs(t).max():.2e}")

    # 2. host post-processing vs the notebook's definition (F.avg_pool2d(3,1,1) + F.normalize)
    with torch.no_grad():
        ref = F.normalize(F.avg_pool2d(torch.from_numpy(t), 3, 1, 1), dim=1)[0].permute(1, 2, 0).numpy()
    mine = host_features(o[0])
    cos = (ref * mine).sum(-1)
    print(f"host features vs notebook features: per-patch cosine min {cos.min():.7f}")
    print(f"activation range of the stage output: min {t.min():.2f} max {t.max():.2f} "
          f"(WRN layer3 is >= 0 after ReLU; this stage ends in a residual add, so it can be negative)")


if __name__ == "__main__":
    main()
