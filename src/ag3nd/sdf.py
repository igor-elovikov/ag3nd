"""Signed distance fields (negative inside, Inigo Quilez conventions), vectorized in numpy, meshed to Solids.

from ag3nd import sdf
body = sdf.sphere(0.3).smooth_union(sdf.capsule((0,0,0), (0,0,0.5), 0.1), k=0.08)
solid = body.mesh(voxel=0.01, material="skin")

Fields are callables over (N,3) points. Bounds are tracked automatically so mesh() knows where to sample.
"""
from __future__ import annotations

import math

import numpy as np

from . import diag
from ._util import GeomError, m_rotate, normalize_rows, unit, vec3
from .solid import Solid, solid_from_arrays


class SDF:
    """A signed distance field. Custom fields: SDF(f, bounds) with f((N,3) float array) -> (N,) float array,
    NEGATIVE inside, roughly a true distance (|gradient| ~ 1) near the surface; bounds=((x0,y0,z0),(x1,y1,z1))
    must contain the whole surface (meshing samples only inside them). Compose them with everything below."""

    def __init__(self, f, bounds=None, pad: float = 0.0):
        self.f = f
        self.bounds = None if bounds is None else (np.asarray(bounds[0], float), np.asarray(bounds[1], float))
        self.pad = float(pad)  # extra margin from smooth blends (applied once at meshing)

    def __call__(self, p) -> np.ndarray:
        return self.f(np.asarray(p, dtype=np.float64).reshape(-1, 3))

    # ---------------------------------------------------------------- booleans
    def __or__(self, o):
        return union(self, o)

    def __sub__(self, o):
        return difference(self, o)

    def __and__(self, o):
        return intersection(self, o)

    def smooth_union(self, o, k: float = 0.05):
        return smooth_union(self, o, k=k)

    def smooth_difference(self, o, k: float = 0.05):
        return smooth_difference(self, o, k=k)

    def smooth_intersection(self, o, k: float = 0.05):
        return smooth_intersection(self, o, k=k)

    # ---------------------------------------------------------------- modifiers
    def round(self, r: float) -> "SDF":
        """Inflate by r (rounds edges of boxes etc.; shrink the primitive by r first to keep size)."""
        return SDF(lambda p: self.f(p) - r, _grow(self.bounds, r), self.pad)

    def offset(self, d: float) -> "SDF":
        return self.round(d)

    def shell(self, thickness: float) -> "SDF":
        """Hollow surface of given wall thickness (centered on the original surface)."""
        return SDF(lambda p: np.abs(self.f(p)) - thickness / 2, _grow(self.bounds, thickness), self.pad)

    def move(self, x=0.0, y=0.0, z=0.0) -> "SDF":
        o = vec3(x) if not np.isscalar(x) else np.array([x, y, z], float)
        b = None if self.bounds is None else (self.bounds[0] + o, self.bounds[1] + o)
        return SDF(lambda p: self.f(p - o), b, self.pad)

    def rotate(self, x=0.0, y=0.0, z=0.0, *, axis=None, angle=None, about=None) -> "SDF":
        m = m_rotate(x, y, z, axis=axis, angle=angle, about=about)
        inv = np.linalg.inv(m)
        R, t = inv[:3, :3], inv[:3, 3]
        b = None
        if self.bounds is not None:
            lo, hi = self.bounds
            c = np.array([[a, b_, c_] for a in (lo[0], hi[0]) for b_ in (lo[1], hi[1]) for c_ in (lo[2], hi[2])])
            c = c @ m[:3, :3].T + m[:3, 3]
            b = (c.min(0), c.max(0))
        return SDF(lambda p: self.f(p @ R.T + t), b, self.pad)

    def align(self, src, dst) -> "SDF":
        from ._util import rot_align
        R = rot_align(src, dst)
        m = np.eye(4)
        m[:3, :3] = R
        a = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        if a < 1e-9:
            return self
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.linalg.norm(ax) < 1e-9:
            from ._util import any_perp
            ax = any_perp(unit(src))
        return self.rotate(axis=ax, angle=a)

    def scale(self, s) -> "SDF":
        """Uniform scale is exact; per-axis scale is approximate (distance underestimates — fine for meshing)."""
        sv = np.array([s, s, s], float) if np.isscalar(s) else vec3(s)
        k = float(sv.min())
        b = None if self.bounds is None else (self.bounds[0] * sv, self.bounds[1] * sv)
        if b is not None:
            b = (np.minimum(b[0], b[1]), np.maximum(b[0], b[1]))
        return SDF(lambda p: self.f(p / sv) * k, b, self.pad)

    def mirror(self, axis: str = "x") -> "SDF":
        """Make symmetric across the plane axis=0 (uses the +axis half)."""
        k = "xyz".index(axis)

        def f(p):
            q = p.copy()
            q[:, k] = np.abs(q[:, k])
            return self.f(q)
        b = None
        if self.bounds is not None:
            lo, hi = self.bounds[0].copy(), self.bounds[1].copy()
            m = max(abs(lo[k]), abs(hi[k]))
            lo[k], hi[k] = -m, m
            b = (lo, hi)
        return SDF(f, b, self.pad)

    def elongate(self, h) -> "SDF":
        """Stretch the shape by inserting length h=(hx,hy,hz) at its center (capsule from sphere etc.)."""
        hv = vec3(h) / 2

        def f(p):
            q = p - np.clip(p, -hv, hv)
            return self.f(q)
        return SDF(f, None if self.bounds is None else (self.bounds[0] - hv, self.bounds[1] + hv), self.pad)

    def twist(self, degrees_per_meter: float, axis: str = "z") -> "SDF":
        k = math.radians(degrees_per_meter)

        def f(p):
            z = p[:, 2]
            c, s = np.cos(k * z), np.sin(k * z)
            q = np.column_stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], z])
            return self.f(q) * 0.8
        b = self.bounds
        if b is not None:
            r = max(np.abs(b[0][:2]).max(), np.abs(b[1][:2]).max()) * 1.42
            b = (np.array([-r, -r, b[0][2]]), np.array([r, r, b[1][2]]))
        return SDF(f, b, self.pad)

    def bend(self, k: float) -> "SDF":
        """Approximate bend in the XZ plane with curvature k (1/m): rotates (x, z) by angle k*z."""
        def f(p):
            c, sn = np.cos(k * p[:, 2]), np.sin(k * p[:, 2])
            q = np.column_stack([c * p[:, 0] - sn * p[:, 2], p[:, 1], sn * p[:, 0] + c * p[:, 2]])
            return self.f(q) * 0.8
        return SDF(f, _grow(self.bounds, float((self.bounds[1] - self.bounds[0]).max()) * 0.5) if self.bounds else None, self.pad)

    def displace(self, amount: float, *, freq: float = 4.0, octaves: int = 4, seed: int = 0, kind: str = "fbm",
                 fn=None) -> "SDF":
        """Add noise to the surface (amount in meters). fn(p)->(N,) overrides the noise."""
        from . import noise as nz

        def g(p):
            if fn is not None:
                return np.asarray(fn(p), float)
            q = p * freq
            if kind == "fbm":
                return nz.fbm(q, octaves=octaves, seed=seed)
            if kind == "ridged":
                return nz.ridged(q, octaves=octaves, seed=seed) - 0.5
            if kind == "voronoi":
                return nz.voronoi(q, seed=seed) - 0.5
            return nz.perlin(q, seed=seed)
        return SDF(lambda p: self.f(p) + amount * g(p), _grow(self.bounds, abs(amount) * 1.5), self.pad)

    def repeat(self, spacing, count) -> "SDF":
        """Finite grid repetition: spacing (sx,sy,sz), count (nx,ny,nz) copies centered at the origin.
        Use 0 spacing / count 1 for axes without repetition."""
        sp = vec3(spacing)
        cnt = np.array((count, 1, 1) if np.isscalar(count) else count, float)
        half = (cnt - 1) / 2
        use = (sp > 0) & (cnt > 1)
        spd = np.where(use, sp, 1.0)

        def f(p):
            idx = np.clip(np.round(p / spd + half), 0, cnt - 1)
            off = np.where(use, (idx - half) * sp, 0.0)
            return self.f(p - off)
        b = None
        if self.bounds is not None:
            ext = np.where(use, half * sp, 0)
            b = (self.bounds[0] - ext, self.bounds[1] + ext)
        return SDF(f, b, self.pad)

    # ---------------------------------------------------------------- meshing
    def mesh(self, *, voxel: float | None = None, resolution: int = 128, bounds=None, material=None,
             relax: int = 3, reduce: float = 0.15, simplify: float | None = None, clean: bool = True,
             smooth_angle: float = 70.0, max_cells: int = 600 ** 3, lipschitz: float = 1.5,
             target_tris: int | None = None, project: bool | None = None) -> Solid:
        """Mesh the zero level set into a Solid (narrow-band marching cubes).

        voxel: cell size in meters (default: largest bound extent / resolution). Keep round()/k radii
          >= 2-3 voxels to avoid staircases.
        relax: Taubin smoothing passes after meshing (removes voxel stepping; 0 = off).
        reduce: simplification tolerance as a fraction of the voxel (0.25 typically halves triangles,
          0 = off); simplify= overrides it with an absolute tolerance in meters.
        clean: drop tiny crumbs. smooth_angle: normal split angle for render/export (smooth by default).
        target_tris: game meshes of smooth organic forms — mesh FINE (small voxel), decimate to this many triangles,
          relax, then project every vertex back onto the field (project=True by default here): evenly spread,
          exactly-on-surface vertices shade without the lumps/facets of coarse-voxel meshing.
        Only blocks near the surface are evaluated (cost ~ surface area), assuming the field is roughly a
        distance (|gradient| <= lipschitz); raise lipschitz for heavy displacement if holes appear.
        """
        import time as _time
        from skimage.measure import marching_cubes
        b = bounds if bounds is not None else self.bounds
        if b is None:
            raise GeomError("SDF has no bounds (infinite shape)", "pass bounds=((x0,y0,z0),(x1,y1,z1)) to mesh()")
        lo, hi = (np.asarray(v, float) for v in b)
        ext = hi - lo
        if voxel is None:
            voxel = float(ext.max()) / resolution
        t0 = _time.time()
        for attempt in range(3):
            glo = lo - 2 * voxel - self.pad
            ghi = hi + 2 * voxel + self.pad
            vol, n = self._sample(glo, ghi, voxel, max_cells, lipschitz)
            if not (vol < 0).any():
                raise GeomError("SDF is empty inside the bounds (no negative values)", "check signs/sizes/positions")
            border = min(vol[0].min(), vol[-1].min(), vol[:, 0].min(), vol[:, -1].min(), vol[:, :, 0].min(),
                         vol[:, :, -1].min())
            if border >= 0 or bounds is not None:
                break
            grow = 0.25 * float(np.max(ext)) + 4 * voxel   # surface touches the grid border: expand and retry
            lo, hi = lo - grow, hi + grow
        vol = np.pad(vol, 1, constant_values=max(float(vol.max()), voxel))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            verts, faces, _, _ = marching_cubes(vol, 0.0, spacing=(voxel, voxel, voxel))
        verts = verts + (glo - voxel)
        try:
            s = solid_from_arrays(verts, faces[:, ::-1], material=material)
        except GeomError:
            s = solid_from_arrays(verts, faces[:, ::-1], material=material, weld_tol=voxel * 1e-4)
        if clean:
            s = s.clean(min_volume=(2 * voxel) ** 3)
        if relax:
            from .deform import relax as _relax
            s = _relax(s, int(relax))
        if target_tris:
            s = self._decimate_project(s, int(target_tris), voxel, material, True if project is None else project)
        else:
            tol = simplify if simplify is not None else reduce * voxel
            if tol:
                s = s.simplify(tol)
            if project:
                s = s.warp(lambda q: self._project(q, voxel))
        from .primitives import _with_box_uv
        out = _with_box_uv(s)
        out.shade = smooth_angle
        dt = _time.time() - t0
        if dt > 5:
            from . import diag
            diag.warn(f"sdf.mesh took {dt:.1f}s for a {n.tolist()} grid", "use a larger voxel or tighter bounds")
        return out

    def _project(self, pts, voxel, iters: int = 4):
        """Newton steps onto the zero level set (numeric gradient), each step clamped to 2 voxels."""
        p = np.asarray(pts, float).copy()
        eps = voxel * 0.05
        E = np.eye(3) * eps
        for _ in range(iters):
            d = self._eval_chunked(p)
            g = np.column_stack([(self._eval_chunked(p + E[k]) - self._eval_chunked(p - E[k])) / (2 * eps)
                                 for k in range(3)])
            gn2 = np.maximum((g * g).sum(1, keepdims=True), 1e-12)
            p -= np.clip(d, -2 * voxel, 2 * voxel)[:, None] * g / gn2
        return p

    def _decimate_project(self, s, target, voxel, material, project):
        from .deform import relax as _relax
        if s.num_tris > target:
            try:
                m = s.to_mesh().weld(voxel * 1e-3).decimate(target_tris=target)
                s2 = m.to_solid()
                s = s2.material(material) if material is not None else s2
            except GeomError:
                from . import diag
                diag.warn("sdf.mesh(target_tris=): decimation broke the surface, using simplify() instead",
                          "try a slightly larger target_tris")
                s = s.simplify(voxel * 0.5)
        s = _relax(s, 2)
        if project:
            s = s.warp(lambda q: self._project(q, voxel))
        return s

    def _sample(self, glo, ghi, voxel, max_cells, lipschitz, B: int = 8):
        n = np.ceil((ghi - glo) / voxel).astype(int) + 1
        if np.prod(n.astype(float)) > max_cells:
            raise GeomError(f"SDF grid {n.tolist()} is too large ({np.prod(n.astype(float)):.3g} cells)",
                            "increase voxel= (coarser) or tighten bounds")
        nb = (n + B - 1) // B
        # coarse pass: block centres
        cidx = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing="ij"), -1).reshape(-1, 3)
        centers = glo + (cidx * B + (B - 1) / 2) * voxel
        dc = self._eval_chunked(centers)
        half = B * voxel * np.sqrt(3) / 2
        active = np.abs(dc) <= half * lipschitz + 2 * voxel
        vol = np.repeat(np.repeat(np.repeat(dc.reshape(tuple(nb)).astype(np.float32), B, 0), B, 1), B, 2)
        vol = vol[:n[0], :n[1], :n[2]].copy()
        act = cidx[active]
        if len(act):
            off = np.stack(np.meshgrid(np.arange(B), np.arange(B), np.arange(B), indexing="ij"), -1).reshape(-1, 3)
            per = max(1, 64)
            for i in range(0, len(act), per):
                blk = act[i:i + per]
                idx = (blk[:, None, :] * B + off[None]).reshape(-1, 3)
                keep = np.all(idx < n, axis=1)
                idx = idx[keep]
                vals = self.f(glo + idx * voxel)
                vol[idx[:, 0], idx[:, 1], idx[:, 2]] = vals
        return vol, n

    def _eval_chunked(self, pts, chunk: int = 2_000_000):
        out = np.empty(len(pts))
        for i in range(0, len(pts), chunk):
            out[i:i + chunk] = self.f(pts[i:i + chunk])
        return out


def _grow(b, r):
    if b is None:
        return None
    return (b[0] - abs(r), b[1] + abs(r))


def _ub(a, b):
    if a.bounds is None or b.bounds is None:
        return None
    return (np.minimum(a.bounds[0], b.bounds[0]), np.maximum(a.bounds[1], b.bounds[1]))


def _ib(a, b):
    if a.bounds is None:
        return b.bounds
    if b.bounds is None:
        return a.bounds
    return (np.maximum(a.bounds[0], b.bounds[0]), np.minimum(a.bounds[1], b.bounds[1]))


# ---------------------------------------------------------------- combinators

class _UnionN(SDF):
    """Flat n-ary (smooth) union with bounding-box culling: each child is only evaluated near its bounds,
    so many small primitives (branches, capsule chains, blobs) cost ~ what is near each point."""

    def __init__(self, children, k: float = 0.0):
        self.children = list(children)
        self.k = float(k)
        bs = [c.bounds for c in self.children]
        if any(b is None for b in bs):
            bounds = None
        else:
            bounds = (np.min([b[0] for b in bs], axis=0), np.max([b[1] for b in bs], axis=0))
        pad = max([c.pad for c in self.children] + [0.25 * self.k])
        super().__init__(self._eval, bounds, pad)

    def _eval(self, p):
        out = np.empty(len(p))
        step = 32768
        for i in range(0, len(p), step):
            out[i:i + step] = self._eval_chunk(p[i:i + step])
        return out

    def _eval_chunk(self, p):
        d = np.full(len(p), np.inf)
        margin = self.k
        if not len(p):
            return d
        plo, phi = p.min(0), p.max(0)
        # visit children nearest to this (spatially coherent) chunk first, so d shrinks fast and culls the rest
        order = []
        for i, c in enumerate(self.children):
            if c.bounds is None:
                order.append((-1.0, i))
                continue
            lo, hi = c.bounds[0] - c.pad, c.bounds[1] + c.pad
            gap = np.maximum(np.maximum(lo - phi, plo - hi), 0)
            order.append((float(np.linalg.norm(gap)), i))
        order.sort()
        for gapd, i in order:
            c = self.children[i]
            if c.bounds is None:
                v = c.f(p)
                d = _smin(d, v, self.k) if self.k > 0 else np.minimum(d, v)
                continue
            if gapd >= float(d.max()) + margin:
                continue  # this child is farther than every current distance in the chunk
            lo, hi = c.bounds[0] - c.pad, c.bounds[1] + c.pad
            q = np.maximum(lo - p, 0) + np.maximum(p - hi, 0)
            lb = np.linalg.norm(q, axis=1)
            sel = lb < d + margin
            if not sel.any():
                continue
            v = c.f(p[sel])
            ds = d[sel]
            d[sel] = _smin(ds, v, self.k) if self.k > 0 else np.minimum(ds, v)
        return d


def _flat(fs, k):
    out = []
    for f in fs:
        if isinstance(f, _UnionN) and abs(f.k - k) < 1e-15:
            out.extend(f.children)
        else:
            out.append(f)
    return out


def union(*fs: SDF) -> SDF:
    return _UnionN(_flat(fs, 0.0), 0.0)


def intersection(a: SDF, b: SDF) -> SDF:
    return SDF(lambda p: np.maximum(a.f(p), b.f(p)), _ib(a, b), max(a.pad, b.pad))


def difference(a: SDF, b: SDF) -> SDF:
    return SDF(lambda p: np.maximum(a.f(p), -b.f(p)), a.bounds, a.pad)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smooth_union(*fs: SDF, k: float = 0.05) -> SDF:
    """Blobby union with blend radius k (meters). n-ary, bbox-culled, tight bounds (+k/4 pad)."""
    return _UnionN(_flat(fs, k), k)


def smooth_difference(a: SDF, b: SDF, k: float = 0.05) -> SDF:
    return SDF(lambda p: -_smin(-a.f(p), b.f(p), k), a.bounds, a.pad)


def smooth_intersection(a: SDF, b: SDF, k: float = 0.05) -> SDF:
    return SDF(lambda p: -_smin(-a.f(p), -b.f(p), k), _ib(a, b), max(a.pad, b.pad))


# ---------------------------------------------------------------- primitives

def sphere(r: float, center=(0, 0, 0)) -> SDF:
    c = vec3(center)
    return SDF(lambda p: np.linalg.norm(p - c, axis=1) - r, (c - r, c + r))


def box(size, center=(0, 0, 0), *, round: float = 0.0) -> SDF:
    """Box of full size (sx,sy,sz); round > 0 rounds edges without changing the outer size."""
    s = vec3(size) if not np.isscalar(size) else np.array([size] * 3, float)
    c = vec3(center)
    h = s / 2 - round

    def f(p):
        q = np.abs(p - c) - h
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - round
    return SDF(f, (c - s / 2, c + s / 2))


def capsule(a, b, r: float, r_b: float | None = None) -> SDF:
    """Segment a->b with radius r (or tapered from r at a to r_b at b — a 'round cone')."""
    A, B = vec3(a), vec3(b)
    rb = r if r_b is None else r_b
    ba = B - A
    L2 = max(float(ba @ ba), 1e-300)

    def f(p):
        pa = p - A
        h = np.clip(pa @ ba / L2, 0, 1)
        rr = r + (rb - r) * h
        return np.linalg.norm(pa - h[:, None] * ba, axis=1) - rr
    R = max(r, rb)
    return SDF(f, (np.minimum(A, B) - R, np.maximum(A, B) + R))


def cylinder(r: float, h: float, center=(0, 0, 0), *, round: float = 0.0) -> SDF:
    """Capped cylinder along Z, height h centered at `center`."""
    c = vec3(center)

    def f(p):
        q = p - c
        d = np.column_stack([np.hypot(q[:, 0], q[:, 1]) - (r - round), np.abs(q[:, 2]) - (h / 2 - round)])
        return np.minimum(d.max(1), 0) + np.linalg.norm(np.maximum(d, 0), axis=1) - round
    return SDF(f, (c - np.array([r, r, h / 2]), c + np.array([r, r, h / 2])))


def cone(r1: float, r2: float, h: float, center=(0, 0, 0)) -> SDF:
    """Capped cone along Z: radius r1 at z=-h/2, r2 at z=+h/2 (around center). Exact (IQ sdCappedCone)."""
    c = vec3(center)
    hh = h / 2

    def f(p):
        q = p - c
        qx = np.hypot(q[:, 0], q[:, 1])
        qy = q[:, 2]
        k1 = np.array([r2, hh])
        k2 = np.array([r2 - r1, 2 * hh])
        ca = np.column_stack([qx - np.minimum(qx, np.where(qy < 0, r1, r2)), np.abs(qy) - hh])
        diff = np.column_stack([k1[0] - qx, k1[1] - qy])
        t = np.clip((diff @ k2) / (k2 @ k2), 0, 1)
        cb = np.column_stack([qx - k1[0], qy - k1[1]]) + t[:, None] * k2
        s = np.where((cb[:, 0] < 0) & (ca[:, 1] < 0), -1.0, 1.0)
        return s * np.sqrt(np.minimum((ca ** 2).sum(1), (cb ** 2).sum(1)))
    R = max(r1, r2)
    return SDF(f, (c - np.array([R, R, hh]), c + np.array([R, R, hh])))


def torus(R: float, r: float, center=(0, 0, 0)) -> SDF:
    c = vec3(center)

    def f(p):
        q = p - c
        return np.hypot(np.hypot(q[:, 0], q[:, 1]) - R, q[:, 2]) - r
    return SDF(f, (c - np.array([R + r, R + r, r]), c + np.array([R + r, R + r, r])))


def ellipsoid(radii, center=(0, 0, 0)) -> SDF:
    """Approximate ellipsoid distance (IQ) — good for meshing."""
    rv = vec3(radii)
    c = vec3(center)

    def f(p):
        q = p - c
        k0 = np.linalg.norm(q / rv, axis=1)
        k1 = np.linalg.norm(q / (rv * rv), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)
    return SDF(f, (c - rv, c + rv))


def plane(normal="z", offset: float = 0.0) -> SDF:
    """Half-space below the plane n.p = offset (infinite; intersect with something bounded)."""
    n = unit(normal)
    return SDF(lambda p: p @ n - offset, None)


def tube(points, radius, *, closed: bool = False) -> SDF:
    """Union of round segments along a polyline with per-point radius (branches, roots, tentacles, horns).
    points: (N,3); radius: number or (N,) values."""
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2:
        raise GeomError("sdf.tube needs (N,3) points with N >= 2")
    R = np.full(len(P), float(radius)) if np.isscalar(radius) else np.asarray(radius, float)
    if closed:
        P = np.vstack([P, P[:1]])
        R = np.append(R, R[0])
    A, B = P[:-1], P[1:]
    rA, rB = R[:-1], R[1:]
    BA = B - A
    L2 = np.maximum((BA * BA).sum(1), 1e-300)

    def f(p):
        out = np.full(len(p), np.inf)
        step = max(1, int(2_000_000 // max(len(A), 1)))
        for i in range(0, len(p), step):
            q = p[i:i + step]
            pa = q[:, None, :] - A[None]
            h = np.clip((pa * BA[None]).sum(2) / L2[None], 0, 1)
            d = np.linalg.norm(pa - h[..., None] * BA[None], axis=2) - (rA[None] + (rB - rA)[None] * h)
            out[i:i + step] = d.min(1)
        return out
    m = R.max()
    return SDF(f, (P.min(0) - m, P.max(0) + m))


def from_curve(curve, radius, *, count: int | None = None) -> SDF:
    """sdf.tube along a Curve; radius may be a number, (start, end), keys or f(t)."""
    from ._util import ramp
    c3 = curve if curve.dim == 3 else curve.to3d()
    n = count or max(16, c3.auto_count(5.0))
    u = c3.resample_u(count=n)
    pts = c3._eval(u)
    t = np.linspace(0, 1, len(pts))
    r = ramp(radius, t)
    return tube(pts, r, closed=c3.closed)


def blobs(centers, radii, k: float = 0.05) -> SDF:
    """Smooth union of spheres (metaballs), vectorized."""
    C = np.asarray(centers, float).reshape(-1, 3)
    Rr = np.broadcast_to(np.asarray(radii, float), (len(C),)).copy()

    def f(p):
        out = None
        step = max(1, 4_000_000 // max(len(C), 1))
        res = np.empty(len(p))
        for i in range(0, len(p), step):
            q = p[i:i + step]
            d = np.linalg.norm(q[:, None, :] - C[None], axis=2) - Rr[None]
            acc = d[:, 0]
            for j in range(1, len(C)):
                acc = _smin(acc, d[:, j], k)
            res[i:i + step] = acc
        return res
    R = Rr.max()
    return SDF(f, (C.min(0) - R, C.max(0) + R), k * 0.25)


def from_shape(shape) -> SDF:
    """2D signed distance of a Shape in the XY plane, extruded infinitely along Z (use & or extrude())."""
    polys = [np.asarray(p, float) for p in shape.polygons()]
    A = np.vstack([p for p in polys])
    B = np.vstack([np.roll(p, -1, axis=0) for p in polys])
    lo, hi = A.min(0), A.max(0)

    def d2(xy):
        out = np.empty(len(xy))
        step = max(1, 2_000_000 // max(len(A), 1))
        for i in range(0, len(xy), step):
            q = xy[i:i + step]
            ab = B - A
            t = np.clip(((q[:, None, :] - A[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-300)[None], 0, 1)
            proj = A[None] + t[..., None] * ab[None]
            out[i:i + step] = np.sqrt(((q[:, None, :] - proj) ** 2).sum(2).min(1))
        inside = shape.contains(xy)
        return np.where(inside, -out, out)

    big = 1e6
    return SDF(lambda p: d2(p[:, :2]), (np.array([lo[0], lo[1], -big]), np.array([hi[0], hi[1], big])))


def extrude(shape, height: float, *, round: float = 0.0, z0: float = 0.0, top=None, bottom=None) -> SDF:
    """Rounded extrusion of a 2D Shape (IQ opExtrusion) from z0 to z0+height; round > 0 rounds ALL edges (pillowy
    product shapes, soap-bar bodies, controller shells). top/bottom: optional height fields f(x, y) -> z replacing
    the flat caps (domed tops, sculpted undersides)."""
    base = from_shape(shape)
    lo2, hi2 = base.bounds[0][:2], base.bounds[1][:2]

    def f(p):
        dxy = base.f(p) + round
        if top is not None or bottom is not None:
            zt = np.asarray(top(p[:, 0], p[:, 1]), float) if top is not None else np.full(len(p), z0 + height)
            zb = np.asarray(bottom(p[:, 0], p[:, 1]), float) if bottom is not None else np.full(len(p), z0)
            mid, half = (zt + zb) / 2, (zt - zb) / 2
        else:
            mid, half = z0 + height / 2, height / 2
        dz = np.abs(p[:, 2] - mid) - half + round
        w = np.stack([dxy, dz], -1)
        return np.minimum(np.max(w, axis=1), 0) + np.linalg.norm(np.maximum(w, 0), axis=1) - round
    zlo, zhi = z0, z0 + height
    if top is not None or bottom is not None:
        zlo, zhi = z0 - height, z0 + 2 * height
    return SDF(f, (np.array([lo2[0], lo2[1], zlo]), np.array([hi2[0], hi2[1], zhi])))
