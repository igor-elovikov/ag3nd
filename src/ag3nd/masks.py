"""Surface masks: scalar fields over surface points (position + normal) that drive paint() and tint().

A mask answers "how much does this effect apply here" (usually 0..1). Build them from causes, not from noise alone:
exposure to the sky (sun fade, rain wash, moss on tops), occlusion (grime, dust, damp in sheltered places),
curvature (wear on convex edges, dirt in creases), height above ground (mud splash, damp band), distance to a
source (rust around bolts, soot above a chimney), drips below sources (rust runs, water streaks), then break them
up with noise. Masks combine with arithmetic and shaping:

    from ag3nd import masks as mk
    grime = (mk.occlusion(scene) * 0.7 + mk.cavity(body) * 0.5) * mk.noise(0.15, seed=3).remap(0.3, 0.8)
    mud   = mk.ground(z=0, height=0.35, wobble=0.08) * mk.noise(0.06, seed=1).smoothstep(0.35, 0.6)
    worn  = mk.convex(body).smoothstep(0.2, 0.6) * mk.noise(0.03, seed=5).smoothstep(0.45, 0.55)
    body = tint(body, grime, (0.16, 0.13, 0.10), strength=0.6)     # soft vertex-colour layer
    body = paint(body, worn, "bare_steel")                          # hard material region, clean border
    mk.show(body, grime, "build/grime.png")                         # look at a mask before using it

All positions are WORLD coordinates of the object being painted: pass the same space you paint in (paint a placed
part, or give scene-based masks the part in its local frame).
"""
from __future__ import annotations

import math

import numpy as np

from ._util import GeomError, normalize_rows, unit, vec3


class Field:
    """Scalar field f(P (N,3), N (N,3)) -> (N,). Combine with + - * / , ~f (= 1 - f), min/max, and shape with
    clip, smoothstep, remap, pow, invert."""

    __slots__ = ("fn", "name")

    def __init__(self, fn, name: str = "field"):
        self.fn = fn
        self.name = name

    def __call__(self, P, N=None) -> np.ndarray:
        P = np.asarray(P, float).reshape(-1, 3)
        N = np.tile([0.0, 0.0, 1.0], (len(P), 1)) if N is None else np.asarray(N, float).reshape(-1, 3)
        v = np.asarray(self.fn(P, N), float)
        if v.ndim == 0:
            v = np.full(len(P), float(v))
        return v.reshape(len(P))

    def __repr__(self):
        return f"<Field {self.name}>"

    # ---------------------------------------------------------------- algebra
    def _bin(self, o, f, sym):
        o = as_field(o)
        return Field(lambda P, N: f(self(P, N), o(P, N)), f"({self.name} {sym} {o.name})")

    def __add__(self, o):
        return self._bin(o, np.add, "+")

    def __radd__(self, o):
        return as_field(o)._bin(self, np.add, "+")

    def __sub__(self, o):
        return self._bin(o, np.subtract, "-")

    def __rsub__(self, o):
        return as_field(o)._bin(self, np.subtract, "-")

    def __mul__(self, o):
        return self._bin(o, np.multiply, "*")

    def __rmul__(self, o):
        return as_field(o)._bin(self, np.multiply, "*")

    def __truediv__(self, o):
        return self._bin(o, lambda a, b: a / np.where(np.abs(b) < 1e-12, 1e-12, b), "/")

    def __neg__(self):
        return Field(lambda P, N: -self(P, N), f"-{self.name}")

    def __invert__(self):
        return self.invert()

    def invert(self) -> "Field":
        """1 - f."""
        return Field(lambda P, N: 1.0 - self(P, N), f"~{self.name}")

    def max(self, o) -> "Field":
        return self._bin(o, np.maximum, "max")

    def min(self, o) -> "Field":
        return self._bin(o, np.minimum, "min")

    # ---------------------------------------------------------------- shaping
    def clip(self, lo: float = 0.0, hi: float = 1.0) -> "Field":
        return Field(lambda P, N: np.clip(self(P, N), lo, hi), f"clip({self.name})")

    def smoothstep(self, a: float, b: float) -> "Field":
        """0 below a, 1 above b, smooth in between (a > b inverts). The main tool to turn a soft mask into a
        region with a controlled border width."""
        def f(P, N):
            t = np.clip((self(P, N) - a) / (b - a if b != a else 1e-12), 0.0, 1.0)
            return t * t * (3 - 2 * t)
        return Field(f, f"smoothstep({self.name},{a},{b})")

    def remap(self, a: float, b: float, c: float = 0.0, d: float = 1.0, clamp: bool = True) -> "Field":
        """Linear map [a, b] -> [c, d] (clamped)."""
        def f(P, N):
            t = (self(P, N) - a) / (b - a if b != a else 1e-12)
            if clamp:
                t = np.clip(t, 0.0, 1.0)
            return c + (d - c) * t
        return Field(f, f"remap({self.name})")

    def pow(self, k: float) -> "Field":
        return Field(lambda P, N: np.power(np.clip(self(P, N), 0.0, None), k), f"{self.name}^{k}")

    def threshold(self, t: float = 0.5) -> "Field":
        return Field(lambda P, N: (self(P, N) > t).astype(float), f"({self.name}>{t})")

    def warp(self, amount: float, scale: float, seed: int = 0) -> "Field":
        """Domain warp: sample this field at positions displaced by noise (irregular, organic borders)."""
        from .noise import fbm

        def f(P, N):
            q = P / scale
            d = np.column_stack([fbm(q + o, octaves=3, seed=seed) for o in ((0, 0, 0), (5.2, 1.3, 7.1), (2.9, 8.4, 3.3))])
            return self(P + amount * d, N)
        return Field(f, f"warp({self.name})")


def as_field(x) -> Field:
    """Number | Field | sdf.SDF (inside -> 1, smooth over 0) | fn(points) or fn(points, normals) -> Field."""
    if isinstance(x, Field):
        return x
    if isinstance(x, (int, float, np.floating, np.integer)):
        c = float(x)
        return Field(lambda P, N: np.full(len(P), c), f"{c:g}")
    from . import sdf as _sdf
    if isinstance(x, _sdf.SDF):
        return region(x)
    if callable(x):
        import inspect
        try:
            npar = len(inspect.signature(x).parameters)
        except (TypeError, ValueError):
            npar = 1
        if npar >= 2:
            return Field(lambda P, N: np.asarray(x(P, N), float), getattr(x, "__name__", "fn"))
        return Field(lambda P, N: np.asarray(x(P), float), getattr(x, "__name__", "fn"))
    raise GeomError(f"cannot use {type(x).__name__} as a mask", "pass a Field, number, SDF or function of points")


# ---------------------------------------------------------------- basic fields

def const(v: float) -> Field:
    return as_field(float(v))


def coord(axis: str = "z", a: float = 0.0, b: float = 1.0) -> Field:
    """Linear ramp along a world axis: 0 at a, 1 at b (clamped)."""
    i = "xyz".index(axis.lstrip("+-"))
    return Field(lambda P, N: np.clip((P[:, i] - a) / (b - a), 0.0, 1.0), f"coord({axis})")


def height(z0: float, z1: float) -> Field:
    """0 at z0 -> 1 at z1 (use (top, bottom) to get 1 low down)."""
    return Field(lambda P, N: np.clip((P[:, 2] - z0) / (z1 - z0), 0.0, 1.0), "height")


def facing(direction="+z", *, power: float = 1.0) -> Field:
    """How much the surface faces a direction: max(0, n.d)^power. '+z' = tops (snow, moss, dust, sun fade),
    '-z' = undersides, a sun vector for one-sided bleaching, '-y' for the front."""
    d = _dir(direction)
    return Field(lambda P, N: np.clip(N @ d, 0.0, 1.0) ** power, f"facing({direction})")


def noise(scale: float, *, octaves: int = 4, seed: int = 0, stretch=(1.0, 1.0, 1.0)) -> Field:
    """Fractal noise ~0..1 (mean 0.5) with features about `scale` metres. stretch=(1,1,4) makes vertical streaks
    (scale z features longer). Shape it with smoothstep/remap — never use raw noise as a mask."""
    from .noise import fbm
    st = np.asarray(stretch, float)
    return Field(lambda P, N: np.clip(0.5 + 0.75 * fbm(P / (scale * st), octaves=octaves, seed=seed), 0.0, 1.0),
                 f"noise({scale})")


def cells(scale: float, *, seed: int = 0) -> Field:
    """Voronoi distance to the nearest cell point, ~0 at cell centres -> 1 at borders (patches, rosettes,
    flagstones, scales). ~cells() gives round blobs."""
    from .noise import voronoi
    return Field(lambda P, N: np.clip(voronoi(P / scale, seed=seed) / 0.9, 0.0, 1.0), f"cells({scale})")


def spots(scale: float, coverage: float = 0.3, *, softness: float = 0.08, seed: int = 0) -> Field:
    """Irregular blotches covering about `coverage` of the surface (lichen, stains, paint loss)."""
    n = noise(scale, seed=seed)
    t = 0.5 + 0.38 * (0.5 - coverage) / 0.5
    return n.smoothstep(t - softness, t + softness)


def ground(z: float = 0.0, height: float = 0.3, *, wobble: float = 0.0, scale: float | None = None,
           seed: int = 0) -> Field:
    """1 at ground level z fading to 0 at z + height (mud splash, damp, dirt kicked up); wobble (m) adds a noisy,
    uneven top edge — a straight 'bathtub ring' reads fake."""
    from .noise import fbm
    sc = scale or max(height, 1e-3)

    def f(P, N):
        top = z + height + (wobble * fbm(P / sc, octaves=3, seed=seed) if wobble else 0.0)
        return np.clip((top - P[:, 2]) / np.maximum(top - z, 1e-9), 0.0, 1.0)
    return Field(f, "ground")


def near(target, radius: float, *, power: float = 1.0) -> Field:
    """1 at the target, fading to 0 at `radius` (m). target: points (M,3) or a Solid/Mesh/Group surface.
    Rust around bolts, soot above a vent, wear around a handle."""
    from scipy.spatial import cKDTree
    if hasattr(target, "bbox") and not isinstance(target, np.ndarray):
        from .surfq import closest_point

        def f(P, N):
            d = np.linalg.norm(closest_point(target, P)["point"] - P, axis=1)
            return np.clip(1 - d / radius, 0, 1) ** power
        return Field(f, "near(obj)")
    pts = np.atleast_2d(np.asarray(target, float))
    tree = cKDTree(pts)

    def g(P, N):
        d, _ = tree.query(P, k=1)
        return np.clip(1 - d / radius, 0, 1) ** power
    return Field(g, "near(points)")


_PROFILES = {
    "smooth": lambda x: x * x * (3 - 2 * x),               # x = 1 - d/radius  (Blender-style falloff curves)
    "sphere": lambda x: np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1)),
    "root": lambda x: np.sqrt(x),
    "sharp": lambda x: x * x,
    "linear": lambda x: x,
    "constant": lambda x: (x > 0).astype(float),
}


def _profile(name):
    if callable(name):
        return name
    if name not in _PROFILES:
        raise GeomError(f"falloff profile {name!r}", f"one of {', '.join(_PROFILES)} or a function of x=1-d/r")
    return _PROFILES[name]


def falloff(target, radius: float, *, profile: str = "smooth") -> Field:
    """Soft-selection weight: 1 at the target, falling to 0 at `radius` (m) with a profile ('smooth' (default),
    'sphere', 'root', 'sharp', 'linear', 'constant' or f(x), x = 1 - d/radius). target: a point, points (M,3), a
    Curve or polyline (distance to the curve: a soft strip), or a Solid/Mesh (distance to its surface).
    Straight-line distance — use geodesic() when the falloff must not jump across gaps (lips, fingers, folds)."""
    from scipy.spatial import cKDTree
    prof = _profile(profile)
    r = float(radius)
    if hasattr(target, "bbox") and not isinstance(target, np.ndarray) and not hasattr(target, "resample"):
        from .surfq import closest_point

        def f(P, N):
            d = closest_point(target, P)["dist"]
            return prof(np.clip(1 - d / r, 0, 1))
        return Field(f, "falloff(obj)")
    if hasattr(target, "resample"):                        # Curve: dense polyline
        pts = np.asarray(target.resample(spacing=r / 20).pts, float)
    else:
        pts = np.atleast_2d(np.asarray(target, float))
    if len(pts) >= 2 and hasattr(target, "resample"):
        A, B = pts[:-1], pts[1:]
        tree = cKDTree((A + B) / 2)
        seg_len = float(np.linalg.norm(B - A, axis=1).max())

        def g(P, N):
            k = min(6, len(A))
            _, j = tree.query(P, k=k)
            j = np.asarray(j).reshape(len(P), k)
            a, b = A[j], B[j]
            e = b - a
            tt = np.clip(((P[:, None] - a) * e).sum(2) / np.maximum((e * e).sum(2), 1e-30), 0, 1)
            d = np.linalg.norm(a + e * tt[..., None] - P[:, None], axis=2).min(1)
            return prof(np.clip(1 - d / r, 0, 1))
        return Field(g, "falloff(curve)")
    tree = cKDTree(pts)

    def h(P, N):
        d, _ = tree.query(P, k=1)
        return prof(np.clip(1 - d / r, 0, 1))
    return Field(h, "falloff(points)")


def geodesic(obj, sources, radius: float, *, profile: str = "smooth", detail: float | None = None) -> Field:
    """Soft-selection weight by distance ALONG the surface of obj (shortest paths over a refined mesh): 1 at the
    sources (points snapped to the surface), 0 at `radius`. Unlike falloff(), it does not leak across gaps — the
    upper lip without the lower one, one finger without its neighbour, the outside of a fold."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from .group import Group
    from .mesh import Mesh
    prof = _profile(profile)
    r = float(radius)
    det = detail or r / 12
    parts = [o for _, o in obj.leaves()] if isinstance(obj, Group) else [obj]
    Ms = []
    for o in parts:
        s = o.refine_to_length(det) if hasattr(o, "refine_to_length") else o
        Ms.append(s.to_mesh(180.0) if not isinstance(s, Mesh) else s)
    m = Mesh.concat(Ms).weld(1e-9) if len(Ms) > 1 else Ms[0].weld(1e-9)
    v, t = m.verts, m.tris
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    G = coo_matrix((L, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    G = G.maximum(G.T)
    src = np.atleast_2d(np.asarray(sources, float))
    _, si = cKDTree(v).query(src, k=1)
    dist = dijkstra(G, directed=False, indices=np.unique(si), limit=r * 1.05, min_only=True)
    vals = prof(np.clip(1 - np.where(np.isfinite(dist), dist, 1e9) / r, 0, 1))
    return _vertex_lookup(v, vals, "geodesic")


def region(shape, *, soft: float = 0.0) -> Field:
    """1 inside an sdf.SDF (or a Solid), 0 outside, with a border `soft` metres wide."""
    from . import sdf as _sdf
    from .solid import Solid
    if isinstance(shape, Solid):
        return _solid_region(shape, soft)
    if not isinstance(shape, _sdf.SDF):
        raise GeomError("region() needs an sdf.SDF or a Solid")
    if soft <= 0:
        return Field(lambda P, N: (np.asarray(shape(P)) < 0).astype(float), "region")

    def f(P, N):
        t = np.clip(0.5 - np.asarray(shape(P)) / soft, 0, 1)
        return t * t * (3 - 2 * t)
    return Field(f, "region")


def _solid_region(s, soft):
    m = s.to_mesh(180.0)
    v, t = m.verts, m.tris
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]

    def winding(P):
        out = np.zeros(len(P))
        step = max(1, int(2_000_000 // max(len(t), 1)))
        for s0 in range(0, len(P), step):
            p = P[s0:s0 + step, None, :]
            A, B, C = a[None] - p, b[None] - p, c[None] - p
            la, lb, lc = (np.linalg.norm(X, axis=2) for X in (A, B, C))
            num = np.einsum("ijk,ijk->ij", A, np.cross(B, C))
            den = la * lb * lc + np.einsum("ijk,ijk->ij", A, B) * lc + np.einsum("ijk,ijk->ij", B, C) * la \
                + np.einsum("ijk,ijk->ij", C, A) * lb
            out[s0:s0 + step] = np.arctan2(num, den).sum(1) / (2 * np.pi)
        return out

    if soft <= 0:
        return Field(lambda P, N: (winding(P) > 0.5).astype(float), "region(solid)")
    from .surfq import closest_point

    def f(P, N):
        inside = winding(P) > 0.5
        d = np.linalg.norm(closest_point(s, P)["point"] - P, axis=1)
        sd = np.where(inside, -d, d)
        tt = np.clip(0.5 - sd / soft, 0, 1)
        return tt * tt * (3 - 2 * tt)
    return Field(f, "region(solid)")


def drips(sources, *, length: float, width: float, seed: int = 0, taper: float = 1.5) -> Field:
    """Streaks running DOWN from source points (rust under bolts/rivets/cracks, water stains under sills and
    ledges, oil below a leaking gasket): each streak is width wide at the source, narrows and fades over
    length (both jittered per source). sources: (M,3) points (e.g. bolt positions, points sampled where
    another mask is high: mk.sample_where(obj, mask, n))."""
    S = np.atleast_2d(np.asarray(sources, float))
    rng = np.random.default_rng(seed)
    L = length * np.exp(rng.normal(0, 0.35, len(S)))
    W = width * np.exp(rng.normal(0, 0.25, len(S)))
    from scipy.spatial import cKDTree
    tree = cKDTree(S[:, :2])
    rmax = float(W.max()) * 1.5

    def f(P, N):
        out = np.zeros(len(P))
        for i, js in enumerate(tree.query_ball_point(P[:, :2], rmax)):
            if not js:
                continue
            js = np.asarray(js)
            dz = S[js, 2] - P[i, 2]
            ok = (dz >= -0.15 * W[js]) & (dz <= L[js])
            if not ok.any():
                continue
            js, dz = js[ok], np.maximum(dz[ok], 0.0)
            prog = dz / L[js]
            w = W[js] * (1 - 0.6 * prog) * 0.5
            dxy = np.linalg.norm(P[i, :2] - S[js, :2], axis=1)
            v = np.clip(1 - dxy / np.maximum(w, 1e-9), 0, 1) * (1 - prog) ** taper
            out[i] = v.max()
        return out
    return Field(f, "drips")


def sample_where(obj, mask, n: int, *, threshold: float = 0.5, seed: int = 0) -> np.ndarray:
    """Up to n surface points of obj where mask > threshold (sources for drips(), spots for decals)."""
    from .surfq import surface_sample
    pts, nrm = surface_sample(obj, max(n * 12, 200), seed=seed)[:2]
    m = as_field(mask)(pts, nrm)
    keep = pts[m > threshold]
    rng = np.random.default_rng(seed)
    return keep[rng.permutation(len(keep))[:n]]


# ---------------------------------------------------------------- shape-aware fields (need the object)

def _vertex_lookup(verts, values, name):
    from scipy.spatial import cKDTree
    tree = cKDTree(verts)
    k = min(4, len(verts))

    def f(P, N):
        d, j = tree.query(P, k=k)
        if k == 1:
            return values[j]
        w = 1.0 / np.maximum(d, 1e-9)
        return (values[j] * w).sum(1) / w.sum(1)
    return Field(f, name)


def _mean_curvature(v, t, vn):
    """Signed mean curvature per vertex (+ convex): cotangent Laplacian with barycentric areas — robust to
    anisotropic triangulations (revolves, extrusions, lofts, hulls), unlike the umbrella operator."""
    P = v[t]
    lap = np.zeros((len(v), 3))
    for k in range(3):
        j, l = (k + 1) % 3, (k + 2) % 3
        a, b = P[:, j] - P[:, k], P[:, l] - P[:, k]
        cot = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-18)
        cot = np.clip(cot, -20.0, 20.0)                  # slivers: keep the operator bounded
        d = cot[:, None] * (P[:, l] - P[:, j])
        np.add.at(lap, t[:, j], d)
        np.add.at(lap, t[:, l], -d)
    tri_a = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    area = np.bincount(t.reshape(-1), weights=np.repeat(tri_a / 3, 3), minlength=len(v))
    lap /= 2 * np.maximum(area, 1e-18)[:, None]          # = Laplace-Beltrami of the position = -2 H n
    return -0.5 * np.einsum("ij,ij->i", lap, vn), area


def _curvature_values(o, r, step):
    """(verts, values in -1..1) of one part measured at radius r."""
    from .solid import Solid
    m = (o.refine_to_length(step).to_mesh(180.0) if isinstance(o, Solid) else o).weld(1e-7)
    v, t = m.verts, m.tris
    if not len(t):
        return v, np.zeros(len(v))
    vn = m.vertex_normals()
    H, area = _mean_curvature(v, t, vn)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    from scipy.sparse import coo_matrix
    ee = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(len(v), len(v))).tocsr()
    A.data[:] = 1.0
    elen = np.linalg.norm(v[ee[:, 0]] - v[ee[:, 1]], axis=1)
    el = float(np.median(elen)) or r
    it = int(np.clip((r / el) ** 2, 1, 60))
    for _ in range(it):      # area-weighted average over the measuring radius (kills triangulation noise)
        HA = H * area
        H = (HA + A @ HA) / np.maximum(area + A @ area, 1e-18)
    # dimensionless: 1 = as sharp as (or sharper than) the measuring radius, ~0 = flat or gently curved
    return v, np.clip(2.0 * H * r, -1, 1)


def curvature(obj, *, radius: float | None = None) -> Field:
    """Signed curvature: +1 = a convex edge/corner as sharp as `radius` or sharper, -1 = a crease/cavity that
    sharp, ~0 on flat and gently curved surfaces (a 0.5 m sphere measured at 2.5 cm reads ~0.1). radius = the
    measuring scale (default ~1.5% of the object's size — of EACH part in a Group): bigger radius -> broader,
    rounder features count as edges. Thin parts (spindles, wires) are convex all round at radii above their own
    radius: pass a smaller radius= or paint them along their profile. Use convex()/cavity() for one-sided versions."""
    from .group import Group
    if isinstance(obj, Group):
        V, X = [], []
        for _, o in obj.leaves():
            size = float(np.linalg.norm(o.bbox.size)) or 1.0
            r = radius or 0.015 * size
            v, x = _curvature_values(o, r, max(r * 0.5, size / 160))
            V.append(v); X.append(x)
        return _vertex_lookup(np.vstack(V), np.concatenate(X), "curvature")
    size = float(np.linalg.norm(obj.bbox.size)) or 1.0
    r = radius or 0.015 * size
    v, x = _curvature_values(obj, r, max(r * 0.5, size / 160))
    return _vertex_lookup(v, x, "curvature")


def convex(obj, *, radius: float | None = None) -> Field:
    """0..1 on convex edges/corners — where things get knocked, rubbed and chipped (edge wear, paint loss)."""
    c = curvature(obj, radius=radius)
    return Field(lambda P, N: np.clip(c(P, N), 0, 1), "convex")


def cavity(obj, *, radius: float | None = None) -> Field:
    """0..1 in creases and concave corners — where dirt, dust, moss and damp collect."""
    c = curvature(obj, radius=radius)
    return Field(lambda P, N: np.clip(-c(P, N), 0, 1), "cavity")


# ---------------------------------------------------------------- exposure / occlusion (GPU depth maps)

_DEPTH_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
void main(){ gl_Position = mvp * vec4(in_pos, 1.0); }
"""
_DEPTH_FS = """
#version 330
out vec4 c;
void main(){ c = vec4(1.0); }
"""


def _directions(kind, samples, seed=0):
    """Unit vectors pointing from the surface TOWARDS the light/sky."""
    if not isinstance(kind, str):
        d = np.atleast_2d(np.asarray(kind, float))
        return normalize_rows(d), np.ones(len(d))
    i = np.arange(samples) + 0.5
    if kind == "sky":   # uniform upper hemisphere (overcast sky of even radiance)
        z = 1 - i / samples
    elif kind in ("all", "sphere"):
        z = 1 - 2 * i / samples
    else:
        raise GeomError(f"unknown direction set {kind!r}", "'sky', 'all' or explicit direction vectors")
    phi = i * math.pi * (3 - math.sqrt(5)) + seed
    rr = np.sqrt(np.clip(1 - z * z, 0, 1))
    d = np.column_stack([rr * np.cos(phi), rr * np.sin(phi), z])
    return d, np.ones(len(d))


class _DepthMaps:
    def __init__(self, scene, dirs, resolution):
        from .render import _ctx
        from .surfq import soup
        S = soup(scene)
        self.v = S.v
        self.t = S.t
        lo, hi = self.v.min(0), self.v.max(0)
        self.center = (lo + hi) / 2
        self.radius = float(np.linalg.norm(hi - lo)) / 2 * 1.02 + 1e-9
        self.res = resolution
        self.texel = 2 * self.radius / resolution
        ctx, _ = _ctx()
        prog = ctx.program(vertex_shader=_DEPTH_VS, fragment_shader=_DEPTH_FS)
        vbo = ctx.buffer(self.v.astype(np.float32).tobytes())
        ibo = ctx.buffer(self.t.astype(np.uint32).tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "3f", "in_pos")], index_buffer=ibo)
        col = ctx.renderbuffer((resolution, resolution), 4)
        dep = ctx.depth_texture((resolution, resolution))
        fbo = ctx.framebuffer([col], dep)
        self.dirs = dirs
        self.mats = []
        self.maps = []
        try:
            fbo.use()
            ctx.enable(ctx.DEPTH_TEST)
            ctx.disable(ctx.CULL_FACE)
            for d in dirs:
                M = self._matrix(d)
                prog["mvp"].write(M.T.astype("f4").tobytes())
                fbo.clear(0, 0, 0, 0, depth=1.0)
                vao.render()
                z = np.frombuffer(dep.read(), np.float32).reshape(resolution, resolution)
                self.mats.append(M)
                self.maps.append(z.copy())
        finally:
            for r in (fbo, dep, col, vao, ibo, vbo, prog):
                r.release()

    def _matrix(self, d):
        d = unit(d)
        up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.95 else np.array([0, 1.0, 0])
        x = unit(np.cross(up, d))
        y = np.cross(d, x)
        r = self.radius
        # camera looks along -d (from the light towards the scene); ndc z in [-1, 1] over [center+r*d, center-r*d]
        R = np.eye(4)
        R[0, :3], R[1, :3], R[2, :3] = x / r, y / r, -d / r
        R[:3, 3] = -R[:3, :3] @ self.center
        return R

    def visible(self, P, N, k):
        """(len(P),) bool: point visible from direction k (normal offset + slope-scaled depth bias against acne)."""
        M = self.mats[k]
        d = self.dirs[k]
        cos = np.clip(N @ d, 0.05, 1.0)
        tan = np.sqrt(1 - cos * cos) / cos
        q = P + N * (2.0 * self.texel)
        ndc = (q @ M[:3, :3].T) + M[:3, 3]
        fx = (ndc[:, 0] * 0.5 + 0.5) * self.res - 0.5
        fy = (ndc[:, 1] * 0.5 + 0.5) * self.res - 0.5
        zd = ndc[:, 2] * 0.5 + 0.5
        zmap = self.maps[k]
        eps = (2.0 + 2.0 * np.minimum(tan, 8.0)) * self.texel / (2 * self.radius)
        # percentage-closer filtering over the 4 nearest texels: soft, acne-free visibility
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - x0, fy - y0
        vis = np.zeros(len(P))
        for dx, dy, wgt in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)), (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
            xi = np.clip(x0 + dx, 0, self.res - 1)
            yi = np.clip(y0 + dy, 0, self.res - 1)
            vis += wgt * (zd <= zmap[yi, xi] + eps)
        return vis


def exposure(scene, directions="sky", *, samples: int = 48, resolution: int = 1024, cosine: bool = True) -> Field:
    """How much light/weather reaches a surface point from `directions` (0 = fully sheltered).
    'sky': sky light / rain received, relative to an open horizontal top (open top 1, open wall ~0.5, underside 0)
    — sun fade, rain wash, dust, snow, moss on what the sky sees. 'all': ambient openness (fraction of the
    hemisphere around the normal that is open; 1 anywhere unoccluded). Explicit vectors (a sun direction):
    lit (Lambert-weighted) vs shadowed. cosine=True weights each direction by how directly the surface faces it. scene: everything that can shelter the part (Group/Solid/Mesh),
    in the same coordinates as the painted object. Uses GPU depth maps: cheap per query once built."""
    dirs, w0 = _directions(directions, samples)
    state = {}
    up_norm = float(np.clip(dirs[:, 2], 0, 1).sum()) if directions == "sky" else None

    def f(P, N):
        if "dm" not in state:
            state["dm"] = _DepthMaps(scene, dirs, resolution)
        dm = state["dm"]
        acc = np.zeros(len(P))
        wsum = np.zeros(len(P))
        for k, d in enumerate(dirs):
            w = np.clip(N @ d, 0, 1) if cosine else (N @ d > -0.05).astype(float)
            w = w * w0[k]
            m = w > 0
            if not m.any():
                continue
            vis = np.zeros(len(P))
            vis[m] = dm.visible(P[m], N[m], k)
            acc += w * vis
            wsum += w
        if up_norm is not None:
            return np.clip(acc / max(up_norm, 1e-12), 0.0, 1.0)
        if not isinstance(directions, str):
            return acc / max(len(dirs), 1)
        return np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), 0.0)
    return Field(f, f"exposure({directions if isinstance(directions, str) else 'dir'})")


def occlusion(scene, *, samples: int = 64, resolution: int = 1024) -> Field:
    """Ambient occlusion 0 (open) .. 1 (enclosed): crevices, undersides close to other parts, the inside of
    a corner, the ground contact. Grime, dust, damp, darker colour, moss and rust start here."""
    e = exposure(scene, "all", samples=samples, resolution=resolution)
    return Field(lambda P, N: 1.0 - e(P, N), "occlusion")


# ---------------------------------------------------------------- inspection

def show(obj, mask, path=None, *, views=None, size: int = 512, title: str | None = None):
    """Render a mask on the object (black 0 -> white 1, red > 1) — look at a mask before painting with it."""
    from .surfpaint import tint
    from .render import render
    from .material import material
    from .group import Group
    m = as_field(mask)
    base = obj.material(material("mask_base", color=(0.0, 0.0, 0.0))) if not isinstance(obj, Group) else obj
    shown = tint(base, m.clip(0, 1), (1.0, 1.0, 1.0), detail=None)
    return render(shown, path, views=views or ["iso", {"azimuth": 150, "elevation": 25}], size=size,
                  title=title or f"mask: {m.name}", legend=False)


def _dir(d) -> np.ndarray:
    if isinstance(d, str):
        s = d.strip()
        sign = -1.0 if s.startswith("-") else 1.0
        ax = s.lstrip("+-")
        if ax not in ("x", "y", "z"):
            raise GeomError(f"bad direction {d!r}", "'+z', '-y', ... or a vector")
        v = np.zeros(3)
        v["xyz".index(ax)] = sign
        return v
    return unit(vec3(d))
