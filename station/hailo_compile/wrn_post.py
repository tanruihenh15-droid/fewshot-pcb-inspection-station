"""Host side of the WRN50-layer3 backbone: PatchCore's 3x3 local average + L2 per patch, in fp32.

Matches cnn_backbone_check.ipynb exactly: F.avg_pool2d(x, 3, 1, 1) (count_include_pad=True, so the
border divides by 9 with zero padding) then F.normalize(dim=channels).
"""
import numpy as np


def host_features(l3_chw):
    """[1024, 48, 48] raw layer3 -> [48, 48, 1024] features, L2-normalised per patch"""
    c, h, w = l3_chw.shape
    p = np.pad(l3_chw.astype(np.float32), ((0, 0), (1, 1), (1, 1)))
    s = sum(p[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) / 9.0
    f = s.transpose(1, 2, 0)
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
