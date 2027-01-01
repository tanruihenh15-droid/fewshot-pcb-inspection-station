#!/usr/bin/env python3
"""Export WideResNet-50-2 up to layer3 (ImageNet weights, frozen) for the Hailo-8.

Step 0 (cnn_backbone_check.ipynb, Kaggle T4) found that this backbone, used PatchCore-style
(layer3 -> 3x3 local average -> L2 per patch), gives the deployed pipeline DINOv3's verdicts with no
training. On the chip only the convolutions run: the graph ends at layer3's raw output
[1, 1024, 48, 48]. The 3x3 average (count_include_pad, as torch's default) and the L2 normalisation
run on the host in fp32 - a few ms of numpy, and no question about how the chip pads a pooling
window. The ImageNet normalisation also leaves the graph (the DFC's `normalization()` does it on
raw 0-255 pixels), so the graph input is the already-normalised image.

Checks: onnxruntime output == torch output, and host post-processing == the notebook's features.
Run in the CPU torch venv (setup_torchcpu.sh): ~/torchcpu/bin/python wrn_export.py
"""
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchvision

OUT = "wrn50_l3.onnx"


class UpToLayer3(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1, self.layer2, self.layer3 = m.layer1, m.layer2, m.layer3

    def forward(self, x):
        return self.layer3(self.layer2(self.layer1(self.stem(x))))


from wrn_post import host_features  # noqa: E402  (the same code the evaluation uses)


def main():
    m = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1").eval()
    net = UpToLayer3(m).eval()
    x = torch.randn(1, 3, 768, 768)
    try:
        torch.onnx.export(net, x, OUT, input_names=["image"], output_names=["l3"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
    except TypeError:                      # an exporter without the `dynamo` switch
        torch.onnx.export(net, x, OUT, input_names=["image"], output_names=["l3"],
                          opset_version=17, do_constant_folding=True)
    import onnx
    g = onnx.load(OUT)
    ops = {}
    for n in g.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"wrote {OUT}: {len(g.graph.node)} nodes {dict(sorted(ops.items()))}")

    # 1. onnxruntime vs torch on a real registered frame
    import cv2, glob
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


if __name__ == "__main__":
    main()
