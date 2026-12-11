"""Open surfaces (Mesh): planes/grids, heightfields, Delaunay & constrained triangulation, surface
revolve/sweep/loft for open profiles (lampshades, ribbons, roads, cloth, leaves/cards)."""
from __future__ import annotations

import math

import manifold3d as m3
import numpy as np

from ._util import GeomError, normalize_rows, ramp, segments_for, vec3
from .curves import Curve, Polyline
from .mesh import Mesh
from .shape2d import Shape


def grid(sx: float, sy: float, *, nx: int = 10, ny: int = 10, center=True, material=None) -> Mesh:
    """Flat subdivided rectangle in the XY plane facing +Z (good base for deformation/terrain)."""
    xs = np.linspace(-sx / 2, sx / 2, nx + 1)
    ys = np.linspace(-sy / 2, sy / 2, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    v = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    a = (i * (ny + 1) + j).ravel()
    b = ((i + 1) * (ny + 1) + j).ravel()
    c = ((i + 1) * (ny + 1) + j + 1).ravel()
    d = (i * (ny + 1) + j + 1).ravel()
    t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    uv = v[:, :2] - v[:, :2].min(0)
    m = Mesh(v, t, uv=uv, material=material)
    return m if center else m.move(sx / 2, sy / 2, 0)


def plane(sx: float, sy: float, *, center=True, material=None) -> Mesh:
    """Single quad (2 triangles) in XY facing +Z."""
    return grid(sx, sy, nx=1, ny=1, center=center, material=material)


def heightfield(fn, *, size=(10.0, 10.0), res: int | tuple = 128, center=True, material=None) -> Mesh:
    """Terrain: z = fn(x, y) (vectorized over arrays) on a grid of size (sx, sy) with res cells per side."""
    nx, ny = (res, res) if np.isscalar(res) else res
    g = grid(size[0], size[1], nx=nx, ny=ny, center=center, material=material)
    z = np.asarray(fn(g.verts[:, 0], g.verts[:, 1]), float)
    v = g.verts.copy()
    v[:, 2] = z
    return g.copy(verts=v)


def delaunay(points, *, heights=None, material=None) -> Mesh:
    """Unconstrained 2D Delaunay of (N,2) points (z from `heights` or 0). For scattered terrain samples."""
    from scipy.spatial import Delaunay
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] < 2:
        raise GeomError("delaunay needs (N,2) or (N,3) points")
    tri = Delaunay(p[:, :2])
    z = p[:, 2] if p.shape[1] == 3 else (np.zeros(len(p)) if heights is None else np.asarray(heights, float))
    v = np.column_stack([p[:, :2], z])
    t = tri.simplices.astype(np.int64)
    # orient up (+Z)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    flip = n[:, 2] < 0
    t[flip] = t[flip][:, ::-1]
    return Mesh(v, t, uv=v[:, :2] - v[:, :2].min(0), material=material)


def triangulate(shape: Shape, *, spacing: float | None = None, material=None, jitter: float = 0.0,
                seed: int = 0) -> Mesh:
    """Triangulate a 2D region (with holes) into a flat Mesh at z=0 facing +Z.

    spacing=None : boundary-only triangulation (fast ear clipping, few triangles).
    spacing=d    : quality conforming Delaunay with interior points every ~d (deformable / terrain-ready).
    """
    if not isinstance(shape, Shape):
        raise GeomError("triangulate needs a Shape")
    polys = shape.polygons()
    if spacing is None:
        t = np.asarray(m3.triangulate([np.ascontiguousarray(p) for p in polys]), np.int64).reshape(-1, 3)
        v2 = np.vstack(polys)
        v = np.column_stack([v2, np.zeros(len(v2))])
        return Mesh(v, t, uv=v2 - v2.min(0), material=material)
    from scipy.spatial import Delaunay
    bnd = [Polyline(p, closed=True).resample(spacing=spacing).pts for p in polys]
    segs = []
    pts = []
    off = 0
    for b in bnd:
        n = len(b)
        pts.append(b)
        segs.append(np.column_stack([np.arange(n) + off, (np.arange(n) + 1) % n + off]))
        off += n
    B = np.vstack(pts)
    S = np.vstack(segs)
    lo, hi = B.min(0), B.max(0)
    # hex-ish interior grid
    dy = spacing * math.sqrt(3) / 2
    ys = np.arange(lo[1] + dy / 2, hi[1], dy)
    rows = []
    for k, y in enumerate(ys):
        xs = np.arange(lo[0] + (spacing / 2 if k % 2 else 0) + spacing / 2, hi[0], spacing)
        rows.append(np.column_stack([xs, np.full(len(xs), y)]))
    I = np.vstack(rows) if rows else np.zeros((0, 2))
    if jitter and len(I):
        I = I + np.random.default_rng(seed).uniform(-jitter, jitter, I.shape) * spacing
    if len(I):
        inside = shape.contains(I)
        I = I[inside]
        # keep away from the boundary
        from scipy.spatial import cKDTree
        if len(I):
            d, _ = cKDTree(B).query(I)
            I = I[d > spacing * 0.55]
    P = np.vstack([B, I])
    # conforming: split boundary segments missing from the triangulation
    for _ in range(12):
        tri = Delaunay(P)
        e = np.sort(np.concatenate([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [2, 0]]]), 1)
        es = set(map(tuple, e.tolist()))
        miss = [i for i, (a, b) in enumerate(S) if (min(a, b), max(a, b)) not in es]
        if not miss:
            break
        newS = []
        for i, (a, b) in enumerate(S):
            if i in set(miss):
                P = np.vstack([P, (P[a] + P[b]) / 2])
                m = len(P) - 1
                newS += [(a, m), (m, b)]
            else:
                newS.append((a, b))
        S = np.array(newS)
    t = tri.simplices.astype(np.int64)
    cen = P[t].mean(1)
    keep = shape.contains(cen)
    t = t[keep]
    v = np.column_stack([P, np.zeros(len(P))])
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ok = np.abs(n[:, 2]) > 1e-9 * spacing * spacing       # Delaunay leaves flat slivers on collinear hull points
    t, n = t[ok], n[ok]
    flip = n[:, 2] < 0
    t[flip] = t[flip][:, ::-1]
    used, inv = np.unique(t, return_inverse=True)
    v = v[used]
    return Mesh(v, inv.reshape(-1, 3), uv=v[:, :2] - v[:, :2].min(0), material=material)


def _curve_pts(c, spacing=None, count=None) -> tuple[np.ndarray, bool]:
    if isinstance(c, Curve):
        if spacing is None and count is None:
            if isinstance(c, Polyline):
                return c.pts, c.closed
            count = c.auto_count()
        return c.resample(spacing=spacing, count=count).pts, c.closed
    p = np.asarray(c, float)
    return p, False


def _grid_mesh(rings: np.ndarray, wrap_k: bool, wrap_r: bool, u: np.ndarray, v: np.ndarray, material,
               u_end: float | None = None, v_end: float | None = None) -> Mesh:
    """Quad grid over rings (R, K, 3). Wrapping directions reuse vertices but get a UV seam."""
    from .mesh import _from_corners
    R, K, _ = rings.shape
    verts = rings.reshape(-1, 3)
    rr = np.arange(R if wrap_r else R - 1)
    kk = np.arange(K if wrap_k else K - 1)
    RI, KI = np.meshgrid(rr, kk, indexing="ij")
    RI, KI = RI.ravel(), KI.ravel()
    corners = {"A": (RI, KI), "B": (RI + 1, KI), "C": (RI + 1, KI + 1), "D": (RI, KI + 1)}
    ue = np.append(u, u_end if u_end is not None else (u[-1] + (u[-1] - u[-2] if R > 1 else 1.0)))
    ve = np.append(v, v_end if v_end is not None else (v[-1] + (v[-1] - v[-2] if K > 1 else 1.0)))

    def vid(c):
        r, k = corners[c]
        return (r % R) * K + (k % K)

    def cuv(c):
        r, k = corners[c]
        return np.stack([ue[r], ve[k]], -1)

    t = np.concatenate([np.stack([vid("A"), vid("B"), vid("C")], 1), np.stack([vid("A"), vid("C"), vid("D")], 1)])
    cu = np.concatenate([np.stack([cuv("A"), cuv("B"), cuv("C")], 1), np.stack([cuv("A"), cuv("C"), cuv("D")], 1)])
    m = Mesh(verts, t, material=material)
    return _from_corners(m, None, cu)


def revolve_surface(profile, *, angle: float = 360.0, start: float = 0.0, segments: int | None = None,
                    spacing: float | None = None, material=None) -> Mesh:
    """Revolve an open (or closed) 2D curve in (x=radius, y=height) around Z into a surface Mesh
    (lampshades, bells, cloth, thin shells). Use revolve(Shape) for solids."""
    pts, closed = _curve_pts(profile, spacing)
    pts = np.asarray(pts, float)[:, :2]
    rmax = float(np.max(pts[:, 0]))
    full = abs(abs(angle) - 360) < 1e-9
    n = segments or segments_for(rmax)
    n = n if full else max(2, int(round(n * abs(angle) / 360)))
    nr = n if full else n + 1
    a = np.radians(start + angle * np.arange(nr) / n)
    rings = np.stack([np.cos(a)[:, None] * pts[None, :, 0], np.sin(a)[:, None] * pts[None, :, 0],
                      np.broadcast_to(pts[None, :, 1], (nr, len(pts)))], -1)
    u = np.radians(angle * np.arange(nr) / n) * rmax
    v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return _grid_mesh(rings, closed, full, u, v, material)


def sweep_surface(profile, path: Curve, *, spacing: float | None = None, count: int | None = None, up="z",
                  mode: str = "up", twist=0.0, scale=1.0, samples=None, interp: str | None = None,
                  match: str = "segments", material=None) -> Mesh:
    """Sweep an open 2D curve/polyline (x right, y up) along a path into a surface Mesh (roads, ribbons,
    awnings, cloth strips, blades of grass, body panels). For a flat ribbon use profile=[(-w/2,0),(w/2,0)].
    Like sweep(), the profile may be a Path2D, keyframes [(t, profile), ...] or f(t) -> curve with exact matched
    vertices (samples=, interp=, match=); a closed curve gives a tube without caps."""
    from .curves import Frames, Path2D
    from .ops import _keys, _map_rings, _profile_kind, _refine_stations, _ring_sampler, _station_u
    p3 = path if path.dim == 3 else path.to3d()
    kind = _profile_kind(profile)
    if kind in ("shape", "shape_keys"):
        raise GeomError("sweep_surface takes curve profiles", "sweep(...) for Shapes (solids)")
    if kind != "curve" or samples is not None or isinstance(profile, Path2D):
        ring_at, closed_p = _ring_sampler(profile, kind, samples, match, interp, False, p3.closed)
        poly = isinstance(p3, Polyline)
        ca = 0.5 if poly else 20.0
        if spacing is None and count is None:
            u = p3.resample_u(spacing=p3.length / 32, corner_angle=ca) if poly else \
                p3.resample_u(count=p3.auto_count(), corner_angle=ca)
        else:
            u = p3.resample_u(spacing=spacing, count=count, corner_angle=ca)
        if kind == "curve_keys":
            u = _station_u(p3, u, _keys(profile)[0], ca)
        if kind != "curve" and spacing is None and count is None:
            u = _refine_stations(p3, u, ring_at)
        fr = Frames.from_curve(p3, u, up=up, mode=mode, twist=twist, corner_angle=ca)
        xy = ring_at(fr.tnorm)
        v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy[0], axis=0), axis=1))])
        v_end = v[-1] + float(np.linalg.norm(xy[0][0] - xy[0][-1])) if closed_p else None
        if not (np.isscalar(scale) and scale == 1):
            sc = ramp(scale, fr.tnorm)
            xy = xy * (sc if sc.ndim == 2 else np.stack([sc, sc], -1))[:, None, :]
        return _grid_mesh(_map_rings(fr, xy), closed_p, fr.closed, fr.s, v, material, u_end=fr.length,
                          v_end=v_end)
    pts, closed_p = _curve_pts(profile)
    pts = np.asarray(pts, float)[:, :2]
    if spacing is None and count is None:
        count = p3.auto_count() if not isinstance(p3, Polyline) else None
        fr = p3.frames(count=count, up=up, mode=mode, twist=twist) if count else p3.frames(
            spacing=p3.length / 32, up=up, mode=mode, twist=twist)
    else:
        fr = p3.frames(spacing=spacing, count=count, up=up, mode=mode, twist=twist)
    sc = ramp(scale, fr.tnorm) if not (np.isscalar(scale) and scale == 1) else None
    rings = fr.map_profile(pts, sc)
    v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return _grid_mesh(rings, closed_p, fr.closed, fr.s, v, material, u_end=fr.length)


def loft_surface(curves, *, count: int = 32, material=None, closed: bool = False) -> Mesh:
    """Skin a surface through 3D curves (each resampled to `count` points)."""
    rings = []
    for c in curves:
        if not isinstance(c, Curve):
            c = Polyline(np.asarray(c, float))
        c3 = c if c.dim == 3 else c.to3d()
        rings.append(c3.resample(count=count).pts)
    rings = np.stack(rings)
    cl = bool(getattr(curves[0], "closed", False))
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rings.mean(1), axis=0), axis=1))])
    v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rings[0], axis=0), axis=1))])
    return _grid_mesh(rings, cl, closed, u, v, material)


def card(width: float, height: float, *, material="foliage", pivot: str = "bottom") -> Mesh:
    """Double-sided vertical quad in the XZ plane (foliage/billboard card). pivot: 'bottom' or 'center'."""
    m = plane(width, height).rotate(x=90)
    m = m.at(z_min=0) if pivot == "bottom" else m
    return m.material(material).double_sided()


def thicken(mesh: Mesh, thickness: float, *, material=None):
    """Turn an open surface into a closed Solid by offsetting along vertex normals (shells, cloth, leaves).
    Works best on smooth, non-self-intersecting surfaces. Keeps per-triangle materials and the tint layer
    (unless material= replaces them)."""
    from .solid import solid_from_arrays
    m = mesh.weld(1e-9)
    n = m.vertex_normals()
    V = len(m.verts)
    top = m.verts + n * thickness / 2
    bot = m.verts - n * thickness / 2
    t = m.tris
    tris = [t, t[:, ::-1] + V]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    dir_e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    u, idx, cnt = np.unique(e, axis=0, return_index=True, return_counts=True)
    bd = dir_e[idx[cnt == 1]]
    tm = [m.tri_mat, m.tri_mat]
    if len(bd):
        a, b = bd[:, 0], bd[:, 1]
        tris += [np.stack([b, a, a + V], 1), np.stack([b, a + V, b + V], 1)]
        side = m.tri_mat[idx[cnt == 1] % len(t)]
        tm += [side, side]
    verts, tris = np.vstack([top, bot]), np.vstack(tris)
    tint = None if m.tint is None else np.vstack([m.tint, m.tint])
    if tint is None and (material is not None or len(m.mats) <= 1):
        mat = material if material is not None else (mesh.mats[0] if mesh.mats else None)
        return solid_from_arrays(verts, tris, material=mat)
    if material is not None:
        return Mesh(verts, tris, material=material, tint=tint, name=mesh.name).to_solid()
    return Mesh(verts, tris, tri_mat=np.concatenate(tm), mats=m.mats, tint=tint, name=mesh.name).to_solid()


def thicken_down(mesh: Mesh, thickness: float | None = None):
    """Closed thin slab whose top is the given open surface (offset along -normals). Used to let open
    surfaces (terrain) take part in booleans/contacts. Default thickness: 1% of the surface size."""
    from .solid import solid_from_arrays
    m = mesh.weld(1e-9)
    t = thickness if thickness is not None else 0.01 * float(np.max(m.bbox.size))
    n = m.vertex_normals()
    V = len(m.verts)
    top = m.verts
    bot = m.verts - n * t
    tr = m.tris
    tris = [tr, tr[:, ::-1] + V]
    e = np.sort(np.concatenate([tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]]), 1)
    dir_e = np.concatenate([tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]])
    _, idx, cnt = np.unique(e, axis=0, return_index=True, return_counts=True)
    bd = dir_e[idx[cnt == 1]]
    if len(bd):
        a, b = bd[:, 0], bd[:, 1]
        tris += [np.stack([b, a, a + V], 1), np.stack([b, a + V, b + V], 1)]
    return solid_from_arrays(np.vstack([top, bot]), np.vstack(tris), material=mesh.mats[0] if mesh.mats else None)
