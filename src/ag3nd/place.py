"""Placing things on surfaces: height queries, dropping objects onto terrain, scattering instances.

    z = height_at(terrain, x, y)                          # vectorized
    rock = drop(rock, terrain, x=1.2, y=-0.4, sink=0.02)  # rests on the ground at (x, y)
    mats = scatter(terrain, 40, seed=3, min_dist=0.3, align=0.5, scale=(0.8, 1.3))
    g.add("tuft", tuft, at=mats)                          # instanced
"""
from __future__ import annotations

import math

import numpy as np

from ._util import GeomError, normalize_rows, vec3
from .group import Group
from .mesh import Mesh
from .solid import Solid
from . import xf


class _Surf:
    """Cached triangle grid for fast vertical ray queries."""

    def __init__(self, obj):
        if isinstance(obj, Group):
            obj = obj.to_mesh()
        if isinstance(obj, Solid):
            obj = obj.to_mesh()
        if not isinstance(obj, Mesh):
            raise GeomError(f"surface must be a Mesh/Solid/Group, got {type(obj).__name__}")
        v, t = obj.verts, obj.tris
        self.v0, self.v1, self.v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        n = np.cross(self.v1 - self.v0, self.v2 - self.v0)
        self.n = normalize_rows(n)
        lo = np.minimum(np.minimum(self.v0, self.v1), self.v2)[:, :2]
        hi = np.maximum(np.maximum(self.v0, self.v1), self.v2)[:, :2]
        self.lo2, self.hi2 = lo.min(0), hi.max(0)
        G = int(np.clip(math.sqrt(len(t)) / 2, 1, 256))
        self.G = G
        span = np.maximum(self.hi2 - self.lo2, 1e-12)
        self.cell = span / G
        i0 = np.clip(((lo - self.lo2) / self.cell).astype(int), 0, G - 1)
        i1 = np.clip(((hi - self.lo2) / self.cell).astype(int), 0, G - 1)
        nx = i1[:, 0] - i0[:, 0] + 1
        ny = i1[:, 1] - i0[:, 1] + 1
        cnt = nx * ny
        tri = np.repeat(np.arange(len(t)), cnt)
        local = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = np.repeat(i0[:, 0], cnt) + local // np.repeat(ny, cnt)
        cy = np.repeat(i0[:, 1], cnt) + local % np.repeat(ny, cnt)
        cid = cx * G + cy
        order = np.argsort(cid, kind="stable")
        cid, tri = cid[order], tri[order]
        uniq, start = np.unique(cid, return_index=True)
        ends = np.append(start[1:], len(cid))
        self.cells = {int(c): tri[a:b] for c, a, b in zip(uniq, start, ends)}

    def query(self, x, y, mode: str = "top"):
        """Top-most (or bottom-most) surface hit straight down/up at (x, y). Returns z (nan if none), normal."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        z = np.full(len(x), np.nan)
        nrm = np.zeros((len(x), 3))
        ci = np.clip(((np.column_stack([x, y]) - self.lo2) / self.cell).astype(int), 0, self.G - 1)
        cid = ci[:, 0] * self.G + ci[:, 1]
        for c in np.unique(cid):
            ks = self.cells.get(int(c))
            if ks is None:
                continue
            q = np.nonzero(cid == c)[0]
            px, py = x[q][:, None], y[q][:, None]
            a, b, cc = self.v0[ks], self.v1[ks], self.v2[ks]
            # barycentric in xy
            d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
            d = np.where(np.abs(d) < 1e-300, 1e-300, d)
            l1 = ((b[:, 1] - cc[:, 1]) * (px - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (py - cc[:, 1])) / d
            l2 = ((cc[:, 1] - a[:, 1]) * (px - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (py - cc[:, 1])) / d
            l3 = 1 - l1 - l2
            inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
            zz = l1 * a[:, 2] + l2 * b[:, 2] + l3 * cc[:, 2]
            zz = np.where(inside, zz, -np.inf if mode == "top" else np.inf)
            j = np.argmax(zz, axis=1) if mode == "top" else np.argmin(zz, axis=1)
            best = zz[np.arange(len(q)), j]
            good = np.isfinite(best)
            z[q[good]] = best[good]
            nn = self.n[ks][j]
            nn = np.where((nn[:, 2:3] < 0), -nn, nn)
            nrm[q[good]] = nn[good]
        return z, nrm


_CACHE: dict[int, _Surf] = {}


def _surf(obj) -> _Surf:
    s = _CACHE.get(id(obj))
    if s is None or s is not getattr(obj, "_surf_cache", None):
        s = _Surf(obj)
        try:
            obj._surf_cache = s
        except Exception:
            pass
        _CACHE[id(obj)] = s
    return s


def height_at(surface, x, y, *, normals: bool = False):
    """Surface height z at (x, y) (top-most hit). Vectorized over arrays; nan outside the surface.
    normals=True also returns upward unit normals (N,3)."""
    z, n = _surf(surface).query(x, y)
    if np.any(~np.isfinite(z)):
        from . import diag
        diag.warn(f"height_at: {int(np.sum(~np.isfinite(z)))} point(s) are outside the surface (nan returned)",
                  "keep x/y inside the surface bbox, or filter with np.isfinite before placing")
    if np.ndim(x) == 0:
        return (float(z[0]), n[0]) if normals else float(z[0])
    return (z, n) if normals else z


def drop(obj, surface, *, x: float | None = None, y: float | None = None, sink: float = 0.0, align: float = 0.0,
         spin: float = 0.0, footprint: str = "auto", pivot="bbox", warn_unstable: bool = True):
    """Place obj so it rests on `surface` with its bbox-bottom center at (x, y) (default: where it is).

    footprint='auto' samples the lowest band of the object's vertices and lowers it until its highest
    contact touches (nothing floats on slopes); 'center' uses the single point below the bbox center.
    pivot: which point of the object goes to (x, y): 'bbox' (bbox centre), 'origin' (the object's own origin,
    e.g. a barrel axis when a tap sticks out), or an anchor name.
    Warns when the object would rest on a single small contact far from its centre (unstable / balancing on a knob).
    sink: push this much into the ground (hide gaps on bumpy terrain). align 0..1: tilt the object's up
    towards the surface normal. spin: rotate about Z first (deg).
    """
    bb = obj.bbox
    if pivot == "bbox":
        pv = bb.center.copy()
    elif pivot == "origin":
        pv = np.zeros(3)
    else:
        pv = obj.anchor(pivot).pos.copy()
    cx = pv[0] if x is None else x
    cy = pv[1] if y is None else y
    o = obj
    if spin:
        o = o.rotate(z=spin, about=(pv[0], pv[1], bb.min[2]))
    o = o.move(cx - pv[0], cy - pv[1], 0)
    if align:
        _, n = height_at(surface, cx, cy, normals=True)
        target = (1 - align) * np.array([0, 0, 1.0]) + align * n
        o = o.align("z", target, about=(cx, cy, o.bbox.min[2]))
    b2 = o.bbox
    if footprint == "center":
        z0 = height_at(surface, cx, cy)
        dz = z0 - b2.min[2]
    else:
        pts = _bottom_points(o)
        zs = height_at(surface, pts[:, 0], pts[:, 1])
        ok = np.isfinite(zs)
        if not ok.any():
            raise GeomError(f"drop: no surface under ({cx:.3g}, {cy:.3g})", "is (x, y) inside the terrain?")
        dz = float(np.max(zs[ok] - pts[ok, 2]))
        if warn_unstable:
            gapz = (pts[ok, 2] + dz) - zs[ok]
            h = max(float(o.bbox.size[2]), 1e-9)
            contact = pts[ok][gapz <= 0.01 * h]
            com = o.bbox.center[:2]
            span = max(float(np.max(o.bbox.size[:2])), 1e-9)
            if len(contact):
                c2 = contact[:, :2]
                ext = np.ptp(c2, axis=0).max() if len(c2) > 1 else 0.0
                dist = float(np.min(np.linalg.norm(c2 - com, axis=1)))
                if ext < 0.1 * span and dist > 0.15 * span:
                    from . import diag
                    diag.warn(f"drop: object rests on a small contact {dist:.3g} m from its centre (would tip over)",
                              "check the footprint (a knob/bung/tap touching first?) or use pivot=/sink=")
    if not np.isfinite(dz):
        raise GeomError(f"drop: no surface under ({cx:.3g}, {cy:.3g})", "is (x, y) inside the terrain?")
    return o.move(0, 0, dz - sink)


def _bottom_points(o, band: float = 0.02, max_pts: int = 400) -> np.ndarray:
    if isinstance(o, Group):
        m = o.to_mesh()
        v = m.verts
    elif isinstance(o, Solid):
        v = np.asarray(o.m.to_mesh64().vert_properties)[:, :3]
    else:
        v = o.verts
    zmin = v[:, 2].min()
    h = max(v[:, 2].max() - zmin, 1e-9)
    sel = v[v[:, 2] <= zmin + band * h]
    if len(sel) > max_pts:
        sel = sel[np.linspace(0, len(sel) - 1, max_pts).astype(int)]
    return sel


def scatter(surface, count: int, *, seed: int = 0, area=None, process: str = "cluster", clusters: int | None = None,
            spread: float | None = None, min_dist: float = 0.0, density=None, grid_spacing=None, align: float = 0.0,
            scale=1.0, scale_spread: float | None = None, tilt: float = 4.0, spin: bool = True, spin_mean: float = 0.0,
            spin_kappa: float = 0.0, avoid=None, avoid_margin: float = 0.0, sink: float = 0.0,
            max_slope: float | None = None, max_tilt: float | None = None, return_info: bool = False):
    """Natural instance placement on a surface -> list of 4x4 matrices (use with Group.add(name, obj, at=mats)).

    process (how points are distributed — never plain uniform):
      'cluster' (default): Thomas cluster process — uneven clumps + stragglers (plants, rocks, mushrooms, debris).
                 clusters= number of clumps, spread= clump radius (m).
      'poisson': blue noise, at least min_dist apart (trees in a managed forest, stones in a wall, hand-placed props).
      'density': rejection against density(x, y) -> 0..1 (e.g. rand.noise_density(), slope, distance to a path).
      'grid':    jittered grid (orchards, planted rows, tiles) — grid_spacing=, still imperfect.
      'uniform': plain uniform random (discouraged: reads as artificial; a warning is printed).
    min_dist: minimum spacing (combine with any process). area: (x0, y0, x1, y1) or Shape (default: surface bbox).
    scale: median scale (number) -> lognormal variation (scale_spread, default 0.15), or (lo, hi) -> lognormal
      covering that range. tilt: Gaussian random tilt in degrees (default 4). align 0..1: lean towards the normal.
    spin: random yaw; spin_kappa > 0 biases yaw around spin_mean (deg) with a von Mises distribution (wind, slope).
    avoid: objects whose XY bbox (+avoid_margin) is excluded. max_slope: reject steeper spots (deg).
    max_tilt: cap the final tilt from vertical (deg) — flat debris (leaves, bark, paper) lies down, never stands up.
    return_info=True -> (matrices, dict(points, scales, normals)).
    """
    from . import rand
    rng = np.random.default_rng(seed)
    S = _surf(surface)
    if area is None:
        area = (S.lo2[0], S.lo2[1], S.hi2[0], S.hi2[1])
    over = int(count * 1.6) + 8
    if process == "cluster":
        pts = rand.cluster_points(area, over, clusters=clusters, spread=spread, min_dist=min_dist, seed=seed)
    elif process == "poisson":
        x0, y0, x1, y1, _ = rand._area(area)
        r = min_dist if min_dist > 0 else 0.7 * math.sqrt((x1 - x0) * (y1 - y0) / max(count, 1))
        pts = rand.poisson_disk(area, r, seed=seed)
    elif process == "density":
        if density is None:
            density = rand.noise_density(seed=seed)
        pts = rand.density_points(area, over, density=density, min_dist=min_dist, seed=seed)
    elif process == "grid":
        x0, y0, x1, y1, _ = rand._area(area)
        sp = grid_spacing or math.sqrt((x1 - x0) * (y1 - y0) / max(count, 1))
        pts = rand.jittered_grid(area, sp, seed=seed)
    elif process == "uniform":
        from . import diag
        diag.warn("scatter(process='uniform') looks artificial", "use 'cluster', 'poisson' or 'density'")
        x0, y0, x1, y1, _ = rand._area(area)
        pts = rand._clip(np.column_stack([rng.uniform(x0, x1, over), rng.uniform(y0, y1, over)]), area)
        pts = rand._thin(pts, min_dist, rng)
    else:
        raise GeomError(f"unknown scatter process {process!r}", "cluster | poisson | density | grid | uniform")
    for o in (avoid or []):
        lo, hi = o.bbox.min[:2] - avoid_margin, o.bbox.max[:2] + avoid_margin
        pts = pts[~np.all((pts >= lo) & (pts <= hi), axis=1)] if len(pts) else pts
    if len(pts):
        z, nn = S.query(pts[:, 0], pts[:, 1])
        ok = np.isfinite(z)
        if max_slope is not None:
            ok &= nn[:, 2] >= math.cos(math.radians(max_slope))
        pts, z, nn = pts[ok], z[ok], nn[ok]
    else:
        z, nn = np.zeros(0), np.zeros((0, 3))
    if process == "poisson":
        sel = rng.permutation(len(pts))[:count]
        pts, z, nn = pts[sel], z[sel], nn[sel]
    else:
        pts, z, nn = pts[:count], z[:count], nn[:count]
    n = len(pts)
    if n < count:
        from . import diag
        diag.warn(f"scatter placed {n}/{count} instances", "reduce min_dist or count, enlarge the area, or relax max_slope")
    if np.isscalar(scale):
        sc = rand.lognormal(n, float(scale), scale_spread if scale_spread is not None else 0.15, seed=seed + 11)
    else:
        lo, hi = scale
        sig = scale_spread if scale_spread is not None else max(math.log(hi / lo) / 4, 1e-3)
        sc = rand.lognormal(n, math.sqrt(lo * hi), sig, seed=seed + 11, clip=(lo, hi))
    if spin:
        yaw = rand.von_mises(n, spin_mean, spin_kappa, seed=seed + 13) if spin_kappa > 0 else rng.random(n) * 360.0
    else:
        yaw = np.zeros(n)
    tilt_amt = np.abs(rand.normal(n, 0.0, tilt, seed=seed + 17)) if tilt else np.zeros(n)
    tilt_dir = rng.random(n) * 2 * math.pi
    mats = []
    for i in range(n):
        up = (1 - align) * np.array([0, 0, 1.0]) + align * nn[i]
        up = up / np.linalg.norm(up)
        if tilt_amt[i] > 0:
            t = math.radians(tilt_amt[i])
            side = np.array([math.cos(tilt_dir[i]), math.sin(tilt_dir[i]), 0.0])
            side = side - np.dot(side, up) * up
            if np.linalg.norm(side) > 1e-9:
                side /= np.linalg.norm(side)
                up = math.cos(t) * up + math.sin(t) * side
        if max_tilt is not None:
            ang = math.degrees(math.acos(np.clip(up[2], -1, 1)))
            if ang > max_tilt:
                h = np.array([up[0], up[1], 0.0])
                hn = np.linalg.norm(h)
                if hn > 1e-12:
                    t = math.radians(max_tilt)
                    up = np.array([0, 0, math.cos(t)]) + h / hn * math.sin(t)
        p = np.array([pts[i, 0], pts[i, 1], z[i] - sink * sc[i]])
        mats.append(xf.frame(p, z=up, spin=float(yaw[i]), scale=float(sc[i])))
    if return_info:
        return mats, {"points": np.column_stack([pts, z]) if n else np.zeros((0, 3)), "scales": sc, "normals": nn}
    return mats
