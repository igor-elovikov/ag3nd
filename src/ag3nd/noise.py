"""Vectorized gradient noise (Perlin-style) and fBm in numpy — for organic displacement and SDF detail."""
from __future__ import annotations

import numpy as np

_GRAD = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]],
                 dtype=np.float64)


def _perm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.permutation(256)
    return np.concatenate([p, p]).astype(np.int64)


_PERMS: dict[int, np.ndarray] = {}


def perlin(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """3D gradient noise in about [-1, 1] for (N,3) points (period 256)."""
    perm = _PERMS.get(seed)
    if perm is None:
        perm = _PERMS[seed] = _perm(seed)
    p = np.asarray(p, dtype=np.float64)
    pi = np.floor(p).astype(np.int64)
    pf = p - pi
    pi &= 255
    f = pf * pf * pf * (pf * (pf * 6 - 15) + 10)
    out = np.zeros(len(p))
    xs, ys, zs = pi[:, 0], pi[:, 1], pi[:, 2]
    acc = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = perm[perm[perm[xs + dx] + ys + dy] + zs + dz] & 15
                g = _GRAD[h]
                d = pf - np.array([dx, dy, dz], dtype=np.float64)
                acc.append(np.einsum("ij,ij->i", g, d))
    n000, n001, n010, n011, n100, n101, n110, n111 = acc
    u, v, w = f[:, 0], f[:, 1], f[:, 2]
    x00 = n000 + u * (n100 - n000)
    x01 = n001 + u * (n101 - n001)
    x10 = n010 + u * (n110 - n010)
    x11 = n011 + u * (n111 - n011)
    y0 = x00 + v * (x10 - x00)
    y1 = x01 + v * (x11 - x01)
    out = y0 + w * (y1 - y0)
    return out


def fbm(p: np.ndarray, *, octaves: int = 4, lacunarity: float = 2.0, gain: float = 0.5, seed: int = 0) -> np.ndarray:
    """Fractal sum of perlin octaves, roughly in [-1, 1]."""
    p = np.asarray(p, dtype=np.float64)
    amp, freq, total, norm = 1.0, 1.0, np.zeros(len(p)), 0.0
    for o in range(octaves):
        total += amp * perlin(p * freq + o * 17.31, seed + o)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def ridged(p: np.ndarray, *, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """Ridged multifractal-ish noise in [0, 1] (rock/mountain creases)."""
    return 1.0 - np.abs(fbm(p, octaves=octaves, seed=seed))


def voronoi(p: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Distance to nearest feature point (F1 cellular noise), ~[0, 1]. Good for cracks/cells/scales."""
    p = np.asarray(p, dtype=np.float64)
    cell = np.floor(p).astype(np.int64)
    best = np.full(len(p), 9.0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = cell + np.array([dx, dy, dz])
                h = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791) ^ (seed * 2654435761)
                h = h.astype(np.uint64)
                fx = ((h * np.uint64(2654435761)) % np.uint64(10007)) / 10007.0
                fy = ((h * np.uint64(40503)) % np.uint64(10009)) / 10009.0
                fz = ((h * np.uint64(97)) % np.uint64(10037)) / 10037.0
                fp = c + np.stack([fx, fy, fz], 1)
                best = np.minimum(best, np.linalg.norm(p - fp, axis=1))
    return best
