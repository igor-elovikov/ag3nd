"""Natural randomness: point processes, size/angle distributions, variation helpers, regularity metrics.

Uniform random numbers look artificial: real things cluster, keep their distance, come in many small and few
large sizes, and lean the way the wind/gravity/use pushes them. Use these instead of rng.uniform.

    pts = cluster_points(area, n=60, clusters=7, spread=0.6, min_dist=0.15, seed=3)   # clumps (plants, rocks)
    pts = poisson_disk(area, r=0.4, seed=1)                                            # even, never touching
    pts = density_points(area, n=200, density=noise_density(scale=3, seed=2))          # patches by a field
    s   = lognormal(len(pts), median=1.0, spread=0.25, seed=4)                          # sizes
    s   = power_law(40, xmin=0.05, xmax=0.6, alpha=2.3, seed=5)                         # debris / rocks
    yaw = von_mises(len(pts), mean=30, kappa=2, seed=6)                                 # preferred direction
    print(regularity(pts))     # Clark-Evans R: ~1 random, >1.3 too regular (grid-like), <0.8 clustered

Areas are (x0, y0, x1, y1) boxes or 2D Shapes. All functions are vectorized and seeded (deterministic).
"""
from __future__ import annotations

import math

import numpy as np

from ._util import GeomError


def _area(area):
    """-> (x0, y0, x1, y1, contains_fn)"""
    if hasattr(area, "contains") and hasattr(area, "bounds"):
        (x0, y0), (x1, y1) = area.bounds
        return x0, y0, x1, y1, area.contains
    x0, y0, x1, y1 = (float(v) for v in area)
    return x0, y0, x1, y1, None


def _clip(pts, area):
    x0, y0, x1, y1, inside = _area(area)
    m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    pts = pts[m]
    if inside is not None and len(pts):
        pts = pts[inside(pts)]
    return pts


def _thin(pts, min_dist, rng, priority=None):
    """Drop points closer than min_dist (greedy, random order or by priority)."""
    if min_dist <= 0 or len(pts) < 2:
        return pts
    from scipy.spatial import cKDTree
    order = rng.permutation(len(pts)) if priority is None else np.argsort(-priority)
    tree = cKDTree(pts)
    keep = np.zeros(len(pts), bool)
    removed = np.zeros(len(pts), bool)
    for i in order:
        if removed[i]:
            continue
        keep[i] = True
        for j in tree.query_ball_point(pts[i], min_dist):
            if j != i:
                removed[j] = True
    return pts[keep]


# ---------------------------------------------------------------- point processes (2D)

def poisson_disk(area, r: float, *, seed: int = 0, k: int = 30, max_points: int = 200_000) -> np.ndarray:
    """Blue-noise points at least r apart (Bridson). Even but not grid-like: crowds of trees, stones in a wall,
    rivets that were placed by hand. Returns (N, 2)."""
    rng = np.random.default_rng(abs(int(seed)))
    x0, y0, x1, y1, inside = _area(area)
    w, h = x1 - x0, y1 - y0
    cell = r / math.sqrt(2)
    gw, gh = int(math.ceil(w / cell)) + 1, int(math.ceil(h / cell)) + 1
    grid = -np.ones((gw, gh), int)
    pts = []
    p0 = np.array([x0 + rng.random() * w, y0 + rng.random() * h])
    pts.append(p0)
    grid[int((p0[0] - x0) / cell), int((p0[1] - y0) / cell)] = 0
    active = [0]
    while active and len(pts) < max_points:
        i = active[rng.integers(len(active))]
        base = pts[i]
        ang = rng.random(k) * 2 * math.pi
        rad = r * (1 + rng.random(k))
        cand = base + np.column_stack([np.cos(ang), np.sin(ang)]) * rad[:, None]
        placed = False
        for c in cand:
            if not (x0 <= c[0] < x1 and y0 <= c[1] < y1):
                continue
            gx, gy = int((c[0] - x0) / cell), int((c[1] - y0) / cell)
            ok = True
            for ix in range(max(gx - 2, 0), min(gx + 3, gw)):
                for iy in range(max(gy - 2, 0), min(gy + 3, gh)):
                    j = grid[ix, iy]
                    if j >= 0 and np.sum((pts[j] - c) ** 2) < r * r:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                pts.append(c)
                grid[gx, gy] = len(pts) - 1
                active.append(len(pts) - 1)
                placed = True
                break
        if not placed:
            active.remove(i)
    out = np.array(pts)
    return out[inside(out)] if inside is not None else out


def cluster_points(area, n: int, *, clusters: int | None = None, spread: float | None = None,
                   min_dist: float = 0.0, seed: int = 0, cluster_size_cv: float = 0.6) -> np.ndarray:
    """Thomas cluster process: parents scattered over the area, children Gaussian around them with
    uneven cluster sizes (some big clumps, some lone stragglers). The natural default for vegetation, rocks,
    mushrooms, debris. spread = cluster radius (default ~ area size / (2*sqrt(clusters))). Returns <= n points."""
    rng = np.random.default_rng(abs(int(seed)))
    x0, y0, x1, y1, inside = _area(area)
    w, h = x1 - x0, y1 - y0
    clusters = clusters or max(1, int(round(math.sqrt(n) / 1.5)))
    spread = spread if spread is not None else 0.22 * math.sqrt(w * h / clusters)
    parents = np.column_stack([x0 + rng.random(clusters) * w, y0 + rng.random(clusters) * h])
    # uneven cluster weights (lognormal): a few dominant clumps
    wts = rng.lognormal(0.0, cluster_size_cv, clusters)
    wts /= wts.sum()
    out = np.zeros((0, 2))
    stretch = 0.6 + 0.8 * rng.random((clusters, 2))  # per-cluster anisotropy so clumps are not perfect blobs
    for _ in range(40):
        if len(out) >= n:
            break
        need = (n - len(out)) * 2
        ci = rng.choice(len(parents), size=need, p=wts)
        off = rng.normal(0, 1, (need, 2)) * spread * stretch[ci]
        before = len(out)
        out = np.vstack([out, _clip(parents[ci] + off, area)])
        if min_dist > 0:
            out = _thin(out, min_dist, rng, priority=np.r_[np.full(before, 2.0), rng.random(len(out) - before)])
        if min_dist > 0 and len(out) - before < max(1, (n - before) // 8):
            # clumps are saturated by min_dist: seed new clumps elsewhere instead of returning too few points
            k = max(1, len(parents) // 2)
            parents = np.vstack([parents, np.column_stack([x0 + rng.random(k) * w, y0 + rng.random(k) * h])])
            stretch = np.vstack([stretch, 0.6 + 0.8 * rng.random((k, 2))])
            wts = np.r_[wts * len(wts), rng.lognormal(0.0, cluster_size_cv, k)]
            wts /= wts.sum()
    return out[:n]


def density_points(area, n: int, *, density, min_dist: float = 0.0, seed: int = 0) -> np.ndarray:
    """Inhomogeneous points by rejection against a density field density(x, y) -> 0..1 (vectorized).
    Use noise_density() for natural patches, or your own: slope, distance to a path, wetness, shade..."""
    rng = np.random.default_rng(abs(int(seed)))
    x0, y0, x1, y1, _ = _area(area)
    out = np.zeros((0, 2))
    for _ in range(40):
        m = max(256, (n - len(out)) * 6)
        c = np.column_stack([x0 + rng.random(m) * (x1 - x0), y0 + rng.random(m) * (y1 - y0)])
        c = _clip(c, area)
        keep = rng.random(len(c)) < np.clip(np.asarray(density(c[:, 0], c[:, 1]), float), 0, 1)
        out = np.vstack([out, c[keep]])
        if min_dist > 0:
            out = _thin(out, min_dist, rng)
        if len(out) >= n:
            break
    return out[:n]


def noise_density(*, scale: float = 2.0, seed: int = 0, contrast: float = 2.5, bias: float = 0.0):
    """Patchy density field from fBm noise: returns f(x, y) -> 0..1 (scale = patch size in m)."""
    from . import noise as nz

    def f(x, y):
        p = np.column_stack([np.asarray(x) / scale, np.asarray(y) / scale, np.full(np.size(x), seed * 7.13)])
        v = nz.fbm(p, octaves=3, seed=seed)
        return 1 / (1 + np.exp(-(v * contrast * 3 + bias)))
    return f


def jittered_grid(area, spacing, *, jitter: float = 0.25, drop: float = 0.0, seed: int = 0, angle: float = 0.0):
    """Planted / built arrangements (orchards, tiles, posts) with human imperfection: grid points moved by
    jitter*spacing (Gaussian), optionally dropping a fraction. Returns (N, 2)."""
    rng = np.random.default_rng(abs(int(seed)))
    x0, y0, x1, y1, _ = _area(area)
    sx, sy = (spacing, spacing) if np.isscalar(spacing) else spacing
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = max(x1 - x0, y1 - y0)
    xs = np.arange(-R, R + sx, sx)
    ys = np.arange(-R, R + sy, sy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    p = np.column_stack([X.ravel(), Y.ravel()])
    a = math.radians(angle)
    p = p @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + [cx, cy]
    p = p + rng.normal(0, 1, p.shape) * jitter * np.array([sx, sy])
    p = _clip(p, area)
    if drop > 0:
        p = p[rng.random(len(p)) >= drop]
    return p


def gaps_along(length: float, mean: float, *, cv: float = 0.25, seed: int = 0, start: float = 0.0) -> np.ndarray:
    """Positions along a line/curve with irregular spacing (gamma-distributed gaps, coefficient of variation cv):
    fence posts, stones along a path, planks of uneven width. Returns positions in [start, length]."""
    rng = np.random.default_rng(abs(int(seed)))
    k = 1 / max(cv, 1e-3) ** 2
    out = [start]
    while out[-1] < length:
        out.append(out[-1] + rng.gamma(k, mean / k))
    return np.array([o for o in out if o <= length])


# ---------------------------------------------------------------- value distributions

def lognormal(n: int, median: float = 1.0, spread: float = 0.25, *, seed: int = 0, clip=None) -> np.ndarray:
    """Positive sizes with a natural right skew (most near the median, some notably bigger).
    spread ~ relative std (0.25 = +-25%). clip=(lo, hi) to bound. The default for size variation."""
    rng = np.random.default_rng(abs(int(seed)))
    v = median * rng.lognormal(0.0, spread, n)
    return np.clip(v, *clip) if clip else v


def power_law(n: int, xmin: float, xmax: float, alpha: float = 2.3, *, seed: int = 0) -> np.ndarray:
    """Truncated power law (Pareto): many small, few large — rock fragments, debris, chips, craters, gravel.
    alpha ~ 2-3 (higher = more small ones)."""
    rng = np.random.default_rng(abs(int(seed)))
    u = rng.random(n)
    a1 = 1 - alpha
    return (xmin ** a1 + u * (xmax ** a1 - xmin ** a1)) ** (1 / a1)


def von_mises(n: int, mean: float = 0.0, kappa: float = 2.0, *, seed: int = 0) -> np.ndarray:
    """Angles in degrees clustered around `mean` (kappa 0 = no preference, 2 = loose, 10 = tight):
    wind-bent grass, fallen logs along a slope, brushed planks."""
    rng = np.random.default_rng(abs(int(seed)))
    return np.degrees(rng.vonmises(math.radians(mean), kappa, n))


def normal(n: int, mean: float = 0.0, sigma: float = 1.0, *, seed: int = 0, clip=None) -> np.ndarray:
    """Gaussian values (small tilts, positional jitter of hand-made things)."""
    v = np.random.default_rng(abs(int(seed))).normal(mean, sigma, n)
    return np.clip(v, *clip) if clip else v


# ---------------------------------------------------------------- variation helpers

def vary_material(mat, seed: int = 0, *, hue: float = 0.02, sat: float = 0.08, value: float = 0.08,
                  roughness: float = 0.05, name: str | None = None):
    """A tinted sibling of a material (per-instance/variant colour breakup: planks, stones, leaves).
    Variation is Gaussian in HSV, not uniform."""
    import colorsys
    from .material import material as _material
    m = _material(mat)
    rng = np.random.default_rng(abs(int(seed)))
    r, g, b, a = m.color
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + rng.normal(0, hue)) % 1.0
    s = float(np.clip(s * (1 + rng.normal(0, sat)), 0, 1))
    v = float(np.clip(v * (1 + rng.normal(0, value)), 0, 1))
    rr, gg, bb = colorsys.hsv_to_rgb(h, s, v)
    return m.with_(name=name or f"{m.name}_v{seed}", color=(rr, gg, bb, a),
                   roughness=float(np.clip(m.roughness + rng.normal(0, roughness), 0.02, 1)))


def variants(make, n: int, *, seed: int = 0) -> list:
    """Build n geometry variants make(seed) -> obj. Scatter a few variants instead of one mesh repeated
    (keeps instancing, kills the 'copy-paste' look). Typical n: 3-6."""
    return [make(seed * 1000 + i) for i in range(n)]


# ---------------------------------------------------------------- metrics

def regularity(points) -> dict:
    """Clark-Evans nearest-neighbour ratio R and spacing stats for (N,2|3) points.
    R ~ 1.0 complete spatial randomness (uniform rng), 1.2-1.6 even/blue-noise, > 1.6 grid-like, < 0.9
    clustered (natural clumping). cv = coefficient of variation of nearest-neighbour distances."""
    from scipy.spatial import cKDTree
    p = np.asarray(points, float)[:, :2]
    p = p[np.all(np.isfinite(p), axis=1)]
    n = len(p)
    if n < 4:
        return {"n": n, "R": float("nan"), "verdict": "too few points"}
    d, _ = cKDTree(p).query(p, k=2)
    nn = d[:, 1]
    lo, hi = p.min(0), p.max(0)
    ext = hi - lo
    if ext.min() < 0.05 * max(ext.max(), 1e-12) or nn.mean() < 1e-9:
        # points on a line (a course of stones, a row of posts) or stacked: the 2D test is meaningless
        return {"n": n, "R": float("nan"), "nn_mean": float(nn.mean()), "verdict": "linear/stacked layout (not judged)"}
    area = max(float(np.prod(ext)), 1e-12)
    expected = 0.5 / math.sqrt(n / area)
    R = float(nn.mean() / expected)
    cv = float(nn.std() / max(nn.mean(), 1e-12))
    verdict = ("grid-like (artificial unless it is a built pattern)" if R > 1.6 else
               "even / blue-noise (planted, managed or hand-placed look)" if R > 1.2 else
               "random like uniform rng (reads as artificial noise)" if R > 0.9 else
               "clustered (natural clumping)" if R > 0.45 else "very tightly clustered")
    return {"n": n, "R": round(R, 3), "nn_mean": float(nn.mean()), "nn_cv": round(cv, 3), "verdict": verdict}


def tints(n: int, *, value: float = 0.08, hue: float = 0.0, warm: float = 0.0, seed: int = 0) -> list:
    """Per-instance colour multipliers for Group.add(..., tint=rand.tints(n)): lognormal value variation
    (value ~ relative spread), optional random hue drift and a warm/cool bias — stones, planks, leaves and
    tiles stop looking stamped while sharing one mesh."""
    rng = np.random.default_rng(abs(int(seed)))
    v = np.exp(rng.normal(0.0, value, n))
    h = rng.normal(0.0, hue, n) if hue else np.zeros(n)
    out = []
    for i in range(n):
        r = v[i] * (1 + h[i] + warm)
        g = v[i] * (1 - 0.3 * h[i])
        b = v[i] * (1 - h[i] - warm)
        out.append((float(r), float(g), float(b)))
    return out
