# nv12.py: the camera's frame format, both ways. BT.601 full range (what the
# AX620E's ISP writes, measured: its stream signals bt470bg, pc range, and its
# luma spans 0-255).
import numpy as np


def rgb_to_nv12(rgb):
    """HxWx3 uint8 RGB -> NV12 bytes (H*3/2 x W), BT.601 full range."""
    f = rgb.astype(np.float64)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = (b - y) * 0.564 + 128
    v = (r - y) * 0.713 + 128
    h, w = y.shape
    uv = np.empty((h // 2, w), np.float64)
    uv[:, 0::2] = u.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    uv[:, 1::2] = v.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    q = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)
    return np.concatenate([q(y), q(uv)])


def nv12_to_rgb(nv12, h, w):
    """NV12 bytes -> HxWx3 float RGB 0-255, BT.601 full range."""
    y = nv12[:h].astype(np.float64)
    uv = nv12[h:h + h // 2].astype(np.float64)
    u = np.repeat(np.repeat(uv[:, 0::2], 2, 0), 2, 1) - 128
    v = np.repeat(np.repeat(uv[:, 1::2], 2, 0), 2, 1) - 128
    r = y + 1.402 * v
    g = y - 0.344136 * u - 0.714136 * v
    b = y + 1.772 * u
    return np.clip(np.stack([r, g, b], -1), 0, 255)
