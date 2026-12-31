"""Handcrafted directional gradient and spatial density descriptor for math glyphs."""
import cv2
import numpy as np

cv2.setNumThreads(1)


def unit(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=-1, keepdims=True))


def feature(ink):
    """Extract a 513-dim unit vector: 7x7x8 Root-Sobel orientations + 11x11 spatial density."""
    g, n = 7, 28
    h, w = ink.shape
    a = max(3, round(n * min(1.0, w / (0.65 * max(1, h))) ** 0.62))
    b = max(3, round(n * min(1.0, 1.12 * h / max(1, w)) ** 0.62))
    x, y = (5 * g - a) // 2, (5 * g - b) // 2
    tile = np.zeros((5 * g, 5 * g), dtype=np.float32)
    tile[y:y + b, x:x + a] = cv2.resize(ink.astype(np.float32), (a, b), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(tile, (5, 5), 0.75)
    dx, dy = cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    p, q = (dx + dy) * 0.70710678, (dx - dy) * 0.70710678
    grad = cv2.merge([dx, -dx, dy, -dy, p, -p, q, -q])
    edges = cv2.resize(np.maximum(grad, 0.0), (g, g), interpolation=cv2.INTER_AREA)
    density = cv2.resize(tile, (g + 4, g + 4), interpolation=cv2.INTER_AREA)
    return np.concatenate((0.88 * unit(np.sqrt(edges.ravel())), 0.4749737 * unit(density.ravel())))
