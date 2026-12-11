"""3D primitives with sensible UVs (meters), manifold by construction.

Conventions: Z-up. Primitives are centered on the origin unless noted (cylinders/cones/prisms sit on
z=0 with center=False). Sizes in meters, angles in degrees.
"""
from __future__ import annotations

import math

import manifold3d as m3
import numpy as np

from ._util import GeomError, segments_for
from .solid import Solid, Tag, hull, solid_from_arrays, union
from .material import material as _material


def _seg(r: float, segments: int | None, lo: int = 8, hi: int = 128) -> int:
    return segments_for(r, segments, lo, hi)


def box(sx: float, sy: float | None = None, sz: float | None = None, *, center=True, material=None) -> Solid:
    """Box sx * sy * sz (meters). box(1) is a unit cube. center=False puts the min corner at the origin."""
    if sy is None and sz is None and not np.isscalar(sx):
        sx, sy, sz = sx
    sy = sx if sy is None else sy
    sz = sx if sz is None else sz
    if min(sx, sy, sz) <= 0:
        raise GeomError(f"box needs positive size, got {sx} x {sy} x {sz}")
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    v = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    # faces (outward CCW) as quads of vertex indices: index = 4*ix + 2*iy + iz
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris, cuv = [], []
    for q in quads:
        p = v[list(q)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        ax = int(np.argmax(np.abs(nrm)))
        s = np.sign(nrm[ax])
        if ax == 0:
            uvq = np.column_stack([p[:, 1] * s, p[:, 2]])
        elif ax == 1:
            uvq = np.column_stack([-p[:, 0] * s, p[:, 2]])
        else:
            uvq = np.column_stack([p[:, 0], p[:, 1] * s])
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tris.append((q[a], q[b], q[c]))
            cuv.append((uvq[a], uvq[b], uvq[c]))
    out = solid_from_arrays(v, np.array(tris), corner_uv=np.array(cuv), material=material)
    return out if center else out.move(hx, hy, hz)


def _ring_grid(rings: np.ndarray, closed_v: bool, u_coord, v_coord, cap_start=None, cap_end=None):
    """Helper: rings (R, K, 3) of K points each, connected ring to ring (quads). Returns verts, tris, corner uv.
    Rings wrap around (each ring closed). u along rings index (R), v around ring (K)."""
    R, K, _ = rings.shape
    verts = rings.reshape(-1, 3)
    i = np.arange(R - 1)[:, None]
    j = np.arange(K)[None, :]
    jn = (j + 1) % K
    a = i * K + j
    b = (i + 1) * K + j
    c = (i + 1) * K + jn
    d = i * K + jn
    t1 = np.stack([a, b, c], -1).reshape(-1, 3)
    t2 = np.stack([a, c, d], -1).reshape(-1, 3)
    tris = np.concatenate([t1, t2])
    U = np.broadcast_to(u_coord[:, None], (R, K))
    V = np.concatenate([v_coord, [v_coord[-1] + (v_coord[-1] - v_coord[-2]) if K > 1 else 1]])
    ui, uin = U[:-1], U[1:]
    vj = np.broadcast_to(V[None, :K], (R - 1, K))
    vjn = np.broadcast_to(V[None, 1:K + 1], (R - 1, K))
    uva = np.stack([ui, vj], -1)
    uvb = np.stack([uin, vj], -1)
    uvc = np.stack([uin, vjn], -1)
    uvd = np.stack([ui, vjn], -1)
    c1 = np.stack([uva, uvb, uvc], 2).reshape(-1, 3, 2)
    c2 = np.stack([uva, uvc, uvd], 2).reshape(-1, 3, 2)
    return verts, tris, np.concatenate([c1, c2])


def cylinder(r: float, h: float, *, r_top: float | None = None, segments: int | None = None, center=False,
             material=None) -> Solid:
    """Cylinder (or truncated cone with r_top) along +Z from z=0 to z=h (center=True: -h/2..h/2)."""
    rt = r if r_top is None else r_top
    if r <= 0 or h <= 0 or rt < 0:
        raise GeomError(f"cylinder needs r>0, h>0, r_top>=0 (got r={r}, h={h}, r_top={rt})")
    n = _seg(max(r, rt), segments)
    if rt == 0:
        return cone(r, h, segments=n, center=center, material=material)
    from .ops import revolve_profile
    prof = np.array([[0, 0], [r, 0], [rt, h], [0, h]], dtype=float)
    s = revolve_profile(prof, segments=n, material=material)
    return s.move(0, 0, -h / 2) if center else s


def cone(r: float, h: float, *, segments: int | None = None, center=False, material=None) -> Solid:
    """Cone with base radius r at z=0 and apex at z=h."""
    from .ops import revolve_profile
    n = _seg(r, segments)
    s = revolve_profile(np.array([[0, 0], [r, 0], [0, h]], dtype=float), segments=n, material=material)
    return s.move(0, 0, -h / 2) if center else s


def sphere(r: float, *, segments: int | None = None, material=None) -> Solid:
    """UV sphere centered at origin (u around, v pole to pole)."""
    from .ops import revolve_profile
    n = _seg(r, segments, lo=16)
    k = max(6, n // 2)
    t = np.linspace(-math.pi / 2, math.pi / 2, k + 1)
    prof = np.column_stack([r * np.cos(t), r * np.sin(t)])
    prof[0, 0] = prof[-1, 0] = 0.0
    return revolve_profile(prof, segments=n, material=material)


def ellipsoid(rx: float, ry: float, rz: float, *, segments: int | None = None, material=None) -> Solid:
    return sphere(1.0, segments=segments or _seg(max(rx, ry, rz), None, lo=16), material=material).scale((rx, ry, rz))


def torus(R: float, r: float, *, segments: int | None = None, minor_segments: int | None = None,
          material=None) -> Solid:
    """Torus around +Z: major radius R (to tube center), minor radius r."""
    if r >= R:
        raise GeomError("torus needs r < R", "for a spindle torus use a revolve of a circle crossing the axis")
    from .ops import revolve
    from .shape2d import circle
    return revolve(circle(r, segments=minor_segments or _seg(r, None, lo=12, hi=48)).move(R, 0),
                   segments=segments or _seg(R + r, None), material=material)


def capsule(r: float, h: float, *, segments: int | None = None, center=False, material=None) -> Solid:
    """Capsule along +Z, total height h (including hemispherical caps)."""
    if h < 2 * r:
        raise GeomError("capsule height must be >= 2*r")
    from .ops import revolve_profile
    n = _seg(r, segments, lo=16)
    k = max(4, n // 4)
    t = np.linspace(-math.pi / 2, 0, k + 1)
    bot = np.column_stack([r * np.cos(t), r + r * np.sin(t)])
    top = np.column_stack([r * np.cos(-t[::-1]), h - r + r * np.sin(-t[::-1])])
    prof = np.vstack([bot, top])
    prof[0, 0] = prof[-1, 0] = 0
    s = revolve_profile(prof, segments=n, material=material)
    return s.move(0, 0, -h / 2) if center else s


def tube(r_outer: float, r_inner: float, h: float, *, segments: int | None = None, center=False,
         material=None) -> Solid:
    """Hollow cylinder (pipe section) along +Z."""
    if r_inner >= r_outer:
        raise GeomError("tube needs r_inner < r_outer")
    from .ops import revolve_profile
    prof = np.array([[r_inner, 0], [r_outer, 0], [r_outer, h], [r_inner, h]], dtype=float)
    s = revolve_profile(prof, segments=_seg(r_outer, segments), material=material)
    return s.move(0, 0, -h / 2) if center else s


def prism(n: int, r: float, h: float, *, center=False, material=None) -> Solid:
    """Regular n-sided prism along +Z (circumradius r)."""
    from .ops import extrude
    from .shape2d import ngon
    s = extrude(ngon(n, r), height=h, material=material)
    return s.move(0, 0, -h / 2) if center else s


def wedge(sx: float, sy: float, sz: float, *, material=None) -> Solid:
    """Ramp: right-triangle prism, width sx along X. Full height sz at the front (y=-sy/2), sloping down to
    zero at the back (y=+sy/2). Base on z=0, centered in X/Y."""
    return _wedge_direct(sx, sy, sz, material)


def _wedge_direct(sx, sy, sz, material):
    hx, hy = sx / 2, sy / 2
    v = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0], [-hx, -hy, sz], [hx, -hy, sz]], float)
    t = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [3, 4, 5], [3, 5, 2], [0, 4, 3], [1, 2, 5]])
    from .mesh import box_uv_corners
    from ._util import normalize_rows
    fn = normalize_rows(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]))
    return solid_from_arrays(v, t, corner_uv=box_uv_corners(v, t, fn), material=material)


def pyramid(base: float, h: float, *, sides: int = 4, material=None) -> Solid:
    """Pyramid with a regular n-gon base of circumradius base/2*sqrt(2) for sides=4 (square of width base)."""
    r = base / math.sqrt(2) if sides == 4 else base / 2
    from .ops import extrude
    from .shape2d import ngon
    return extrude(ngon(sides, r, rotation=45 if sides == 4 else 90), height=h, scale_top=0.0, material=material)


def rounded_box(sx: float, sy: float, sz: float, r: float, *, segments: int | None = None, center=True,
                material=None) -> Solid:
    """Box with all edges and corners rounded by radius r (hull of 8 spheres)."""
    r = min(r, sx / 2 - 1e-9, sy / 2 - 1e-9, sz / 2 - 1e-9)
    if r <= 0:
        return box(sx, sy, sz, center=center, material=material)
    n = _seg(r, segments, lo=12, hi=48)
    n = max(4, int(math.ceil(n / 4)) * 4)
    sp = m3.Manifold.sphere(r, n)
    hx, hy, hz = sx / 2 - r, sy / 2 - r, sz / 2 - r
    ms = [sp.translate((x, y, z)) for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)]
    s = Solid.from_manifold(m3.Manifold.batch_hull(ms), material)
    s = _with_box_uv(s)
    return s if center else s.move(sx / 2, sy / 2, sz / 2)


def chamfer_box(sx: float, sy: float, sz: float, c: float, *, center=True, material=None) -> Solid:
    """Box with all edges chamfered by c."""
    c = min(c, sx / 2 - 1e-9, sy / 2 - 1e-9, sz / 2 - 1e-9)
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    pts = []
    for x in (-1, 1):
        for y in (-1, 1):
            for z in (-1, 1):
                pts += [(x * (hx - c), y * hy, z * (hz - c)), (x * hx, y * (hy - c), z * (hz - c)),
                        (x * (hx - c), y * (hy - c), z * hz)]
    s = Solid.from_manifold(m3.Manifold.hull_points(np.array(pts, float)), material)
    s = _with_box_uv(s)
    return s if center else s.move(hx, hy, hz)


def rounded_cylinder(r: float, h: float, edge: float, *, segments: int | None = None, center=False,
                     material=None) -> Solid:
    """Cylinder with rounded top and bottom rims (fillet radius `edge`)."""
    from .ops import revolve_profile
    e = min(edge, r - 1e-9, h / 2 - 1e-9)
    k = 6
    a = np.linspace(-math.pi / 2, 0, k + 1)
    bot = np.column_stack([r - e + e * np.cos(a), e + e * np.sin(a)])
    top = np.column_stack([r - e + e * np.cos(-a[::-1]), h - e + e * np.sin(-a[::-1])])
    prof = np.vstack([[[0, 0]], bot, top, [[0, h]]])
    s = revolve_profile(prof, segments=_seg(r, segments), material=material)
    return s.move(0, 0, -h / 2) if center else s


def _with_box_uv(s: Solid) -> Solid:
    """Re-mesh a UV-less solid with box-projected UVs."""
    from .mesh import box_uv_corners
    from .solid import mesh_arrays
    pos, tv, nrm, uv, ids, ok, _tint = mesh_arrays(s, 180)
    from ._util import normalize_rows
    fn = normalize_rows(np.cross(pos[tv[:, 1]] - pos[tv[:, 0]], pos[tv[:, 2]] - pos[tv[:, 0]]))
    mat = s.materials[0] if s.materials else None
    return solid_from_arrays(pos, tv, corner_uv=box_uv_corners(pos, tv, fn), material=mat, weld_tol=1e-9)


def polyhedron(verts, faces, *, material=None) -> Solid:
    """Solid from vertices and polygonal faces (lists of indices, CCW seen from outside)."""
    tris = []
    for f in faces:
        f = list(f)
        for i in range(1, len(f) - 1):
            tris.append((f[0], f[i], f[i + 1]))
    return solid_from_arrays(np.asarray(verts, float), np.array(tris), material=material)


def icosphere(r: float, *, subdivisions: int = 2, material=None) -> Solid:
    """Geodesic sphere (even triangles; nicer for deformation/noise than a UV sphere)."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(subdivisions):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        mid = v[ue[:, 0]] + v[ue[:, 1]]
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        base = len(v)
        v = np.vstack([v, mid])
        inv = inv.reshape(3, -1).T + base  # edges ab, bc, ca per face
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = inv[:, 0], inv[:, 1], inv[:, 2]
        f = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1),
                            np.stack([ab, bc, ca], 1)])
    s = solid_from_arrays(v * r, f, material=material)
    return _with_box_uv(s)
