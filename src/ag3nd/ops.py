"""Solid-building operations: extrude (with profile-level bevels), revolve, sweep, loft, pipe, arrays.

All builders generate indexed rings of points and stitch them, so results are manifold by construction
and carry UVs in meters (u along the path/height, v along the profile perimeter).
"""
from __future__ import annotations

import copy
import math
from typing import Sequence

import manifold3d as m3
import numpy as np

from . import diag
from ._util import GeomError, segments_for, Z, fmt, fmt_vec, m_rotate, m_translate, normalize_rows, ramp, unit, vec3
from .curves import Curve, Frames, Polyline
from .shape2d import Shape
from .solid import Solid, solid_from_arrays, union

# ====================================================================== ring-stack builder


def _perimeter_coord(c: np.ndarray, closed: bool = True) -> np.ndarray:
    """Cumulative length along a contour (K+1 values for closed: includes the wrap-around)."""
    q = np.vstack([c, c[:1]]) if closed else c
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])


def _stack(rings: list[np.ndarray], *, closed_path: bool, wrap: bool, u_coord: np.ndarray,
           v_coords: list[np.ndarray], cap_polys: tuple | None, cap_uv=None):
    """Stitch ring stacks into a triangle soup with per-corner UVs.

    rings: per contour an (R, K, 3) array. wrap: contour closed (connect last->first point).
    u_coord: R values (R+1 for closed_path: last = total length back to ring 0).
    closed_path: connect ring R-1 -> ring 0. cap_polys: (start_polys2d, end_polys2d) lists aligned
    with contours (for triangulation) or None. Rings that collapse to a point become apex vertices.
    Returns verts, tris, corner_uv.
    """
    verts, tris, cuv = [], [], []
    base = 0
    contour_ids = []  # per contour: (R, K) vertex index grid
    for ci, rg in enumerate(rings):
        R, K, _ = rg.shape
        vc = v_coords[ci]
        # collapsed rings -> single vertex
        rad = np.linalg.norm(rg - rg.mean(axis=1, keepdims=True), axis=2).max(axis=1)
        scale = max(np.abs(rg).max(), 1e-9)
        collapsed = rad < 1e-9 * scale
        ids = np.zeros((R, K), dtype=np.int64)
        vlist = []
        n = base
        for r in range(R):
            if collapsed[r]:
                vlist.append(rg[r].mean(axis=0, keepdims=True))
                ids[r] = n
                n += 1
            else:
                vlist.append(rg[r])
                ids[r] = n + np.arange(K)
                n += K
        verts.append(np.vstack(vlist))
        base = n
        contour_ids.append(ids)
        rr = np.arange(R if closed_path else R - 1)
        rn = (rr + 1) % R
        jj = np.arange(K if wrap else K - 1)
        jn = (jj + 1) % K
        A = ids[rr][:, jj]
        B = ids[rn][:, jj]
        C = ids[rn][:, jn]
        D = ids[rr][:, jn]
        U0 = u_coord[rr][:, None] * np.ones((1, len(jj)))
        U1 = u_coord[rr + 1][:, None] * np.ones((1, len(jj)))
        V0 = np.ones((len(rr), 1)) * vc[jj][None, :]
        V1 = np.ones((len(rr), 1)) * vc[jj + 1][None, :]
        # right-handed convention: (a, c, b) and (a, d, c)
        t1 = np.stack([A, C, B], -1).reshape(-1, 3)
        t2 = np.stack([A, D, C], -1).reshape(-1, 3)
        uvA = np.stack([U0, V0], -1)
        uvB = np.stack([U1, V0], -1)
        uvC = np.stack([U1, V1], -1)
        uvD = np.stack([U0, V1], -1)
        tris += [t1, t2]
        cuv += [np.stack([uvA, uvC, uvB], 2).reshape(-1, 3, 2), np.stack([uvA, uvD, uvC], 2).reshape(-1, 3, 2)]
    if cap_polys is not None and not closed_path:
        for which, polys in ((0, cap_polys[0]), (1, cap_polys[1])):
            r = 0 if which == 0 else -1
            # skip caps for collapsed rings
            if all(len(np.unique(ids[r])) == 1 for ids in contour_ids):
                continue
            if polys is None:
                continue
            tri_local = m3.triangulate([np.ascontiguousarray(p, dtype=float) for p in polys])
            tri_local = np.asarray(tri_local, dtype=np.int64).reshape(-1, 3)
            if len(tri_local) == 0:
                continue
            gid = np.concatenate([ids[r] for ids in contour_ids])
            t = gid[tri_local]
            if which == 0:
                t = t[:, ::-1]
            allp = np.vstack(polys)
            uvc = allp[tri_local]
            if which == 0:
                uvc = uvc[:, ::-1]
                uvc = uvc * np.array([-1.0, 1.0])
            tris.append(t)
            cuv.append(uvc + (cap_uv[which] if cap_uv is not None else 0.0))
    return np.vstack(verts), np.vstack(tris), np.concatenate(cuv)


def _signed_volume(v, t) -> float:
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _build(verts, tris, cuv, material, name=None) -> Solid:
    if len(tris) == 0 or abs(_signed_volume(verts, tris)) < 1e-18:
        raise GeomError("operation produced an empty/degenerate solid (zero volume)",
                        "check the profile size, the path sampling (spacing/count) and scale ramps (not all 0)")
    if _signed_volume(verts, tris) < 0:
        tris = tris[:, ::-1]
        cuv = cuv[:, ::-1]
    s = solid_from_arrays(verts, tris, corner_uv=cuv, material=material, name=name)
    if s.is_empty():
        raise GeomError("operation produced an empty solid", "check profile/path sizes and sampling")
    return s


_PLANES = {
    "xy": np.eye(4),
    # drawn as seen from the front (x right, y = up = Z), extruded backwards (+Y)
    "xz": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]),
    # drawn as seen from the right side (x = +Y, y = up = Z), extruded towards -X (into the object)
    "yz": np.array([[0, 0, -1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]),
}


def plane_matrix(plane) -> np.ndarray:
    """4x4 mapping a profile drawn in local (x, y) with extrusion along local +z onto `plane`:
    'xy' (z up), 'xz' (front view: x->X, y->Z, extrude +Y), 'yz' (right view: x->Y, y->Z, extrude -X),
    or an Anchor/face (x->right, y->up, extrude along the outward normal)."""
    from .base import Anchor
    if plane is None:
        return np.eye(4)
    if isinstance(plane, Anchor):
        return plane.frame()
    if isinstance(plane, str) and plane.lower() in _PLANES:
        return _PLANES[plane.lower()]
    m = np.asarray(plane, float)
    if m.shape == (4, 4):
        return m
    raise GeomError(f"unknown plane {plane!r}", "use 'xy', 'xz', 'yz', an Anchor (obj.face('front')) or a 4x4 matrix")


def _on_plane(s: Solid, plane, flip: bool) -> Solid:
    if flip:
        s = s.transform(np.diag([1.0, 1.0, -1.0, 1.0]))
    if plane is None or (isinstance(plane, str) and plane.lower() == "xy"):
        return s
    return s.transform(plane_matrix(plane))


def _contours(shape: Shape) -> list[np.ndarray]:
    if not isinstance(shape, Shape):
        raise GeomError(f"expected a Shape profile, got {type(shape).__name__}",
                        "make one with rect(), circle(), polygon(), Shape.from_curve(...)")
    polys = shape.polygons()
    if not polys:
        raise GeomError("profile shape is empty", "check the 2D booleans/offsets that produced it")
    return polys


# ====================================================================== extrude


def _miter_vectors(c: np.ndarray, limit: float = 4.0) -> np.ndarray:
    """Per-vertex inward offset vectors (moving each adjacent edge inward by 1)."""
    e = np.roll(c, -1, axis=0) - c
    L = np.linalg.norm(e, axis=1, keepdims=True)
    n = np.column_stack([-e[:, 1], e[:, 0]]) / np.maximum(L, 1e-300)  # left normal (into material)
    n_prev = np.roll(n, 1, axis=0)
    d = 1.0 + np.einsum("ij,ij->i", n_prev, n)
    m = (n_prev + n) / np.maximum(d, 1e-9)[:, None]
    ml = np.linalg.norm(m, axis=1, keepdims=True)
    m = np.where(ml > limit, m / ml * limit, m)
    return m


def _clean_contour(c: np.ndarray, min_len: float) -> np.ndarray:
    """Merge vertices closer than min_len (micro-edges left by fillets/offsets/2D booleans)."""
    if min_len <= 0 or len(c) < 4:
        return c
    keep = [c[0]]
    for p in c[1:]:
        if np.linalg.norm(p - keep[-1]) >= min_len:
            keep.append(p)
    while len(keep) > 3 and np.linalg.norm(keep[-1] - keep[0]) < min_len:
        keep.pop()
    return np.array(keep) if len(keep) >= 3 else c


def _max_inset(c: np.ndarray, m: np.ndarray, where: bool = False):
    """Largest inset before some edge collapses; where=True also returns (edge start, edge end, edge length)."""
    e = np.roll(c, -1, axis=0) - c
    dm = np.roll(m, -1, axis=0) - m
    shrink = -np.einsum("ij,ij->i", dm, e)  # rate at which edge length (projected) shrinks
    L2 = np.einsum("ij,ij->i", e, e)
    with np.errstate(divide="ignore"):
        lim = np.where(shrink > 1e-15, 0.98 * L2 / shrink, np.inf)
    if not len(lim):
        return (np.inf, None) if where else np.inf
    i = int(np.argmin(lim))
    if where:
        return float(lim[i]), (c[i], c[(i + 1) % len(c)], float(np.sqrt(L2[i])))
    return float(lim[i])


def extrude(shape: Shape, *, height: float, bevel: float = 0.0, bevel_segments: int | None = None,
            bevel_type: str = "round", bevel_top: bool = True, bevel_bottom: bool = True, twist: float = 0.0,
            scale_top=1.0, divisions: int = 0, center: bool = False, plane=None, flip: bool = False,
            material=None) -> Solid:
    """Extrude a 2D Shape from local z=0 to z=height (default plane 'xy': along +Z).

    bevel: profile-level bevel size (m) on the top/bottom rims; bevel_type 'round' | 'chamfer'.
    twist: degrees of rotation at the top; scale_top: number or (sx, sy) at the top (0 = point/cone);
    divisions: extra intermediate layers (use with twist). center=True centers along the extrusion.
    plane: 'xy' | 'xz' (draw as seen from the front: x->X, y->Z; extrudes +Y = backwards) |
           'yz' (draw as seen from the right: x->Y, y->Z; extrudes -X) | Anchor/face (x->right, y->up,
           extrudes along the outward normal) | 4x4 matrix. flip=True extrudes the other way.
    """
    if height <= 0:
        raise GeomError(f"extrude height must be > 0, got {height}")
    contours = _contours(shape)
    b = float(bevel)
    layers: list[tuple[float, float]] = []  # (z, inset)
    if b > 0:
        nb = (bevel_top + bevel_bottom)
        if nb and b * nb > height + 1e-12:
            diag.warn(f"extrude: bevel {b} too large for height {height}; clamped", "use bevel <= height/2")
            b = height / nb * 0.999
        k = bevel_segments if bevel_segments else (1 if bevel_type == "chamfer" else 4)
        phis = np.linspace(0, math.pi / 2, k + 1)
        if bevel_bottom:
            if bevel_type == "chamfer":
                layers += [(0.0, b), (b, 0.0)]
            else:
                layers += [(b * (1 - math.cos(p)), b * (1 - math.sin(p))) for p in phis]
        else:
            layers.append((0.0, 0.0))
        if bevel_top:
            if bevel_type == "chamfer":
                layers += [(height - b, 0.0), (height, b)]
            else:
                layers += [(height - b + b * math.sin(p), b * (1 - math.cos(p))) for p in phis]
        else:
            layers.append((height, 0.0))
        # remove duplicated z between bottom end and top start (when b*2 == height)
        clean = [layers[0]]
        for z_, i_ in layers[1:]:
            if abs(z_ - clean[-1][0]) > 1e-12 or abs(i_ - clean[-1][1]) > 1e-12:
                clean.append((z_, i_))
        layers = clean
    else:
        layers = [(0.0, 0.0), (height, 0.0)]
    if divisions or twist or not (np.isscalar(scale_top) and scale_top == 1):
        # insert intermediate layers uniformly in z for twist/scale
        nd = max(int(divisions), int(abs(twist) / 10) if twist else 0)
        if nd:
            zs = np.linspace(0, height, nd + 2)[1:-1]
            extra = [(float(z), 0.0) for z in zs if all(abs(z - l[0]) > 1e-9 for l in layers)]
            layers = sorted(layers + extra, key=lambda l: l[0])
    s = offset_stack(shape, layers, twist=twist, scale_top=scale_top, center_z=height / 2 if center else 0.0,
                     material=material, _contours_pre=contours)
    return _on_plane(s, plane, flip)


def offset_stack(shape: Shape, layers: Sequence[tuple[float, float]], *, twist: float = 0.0, scale_top=1.0,
                 center_z: float = 0.0, plane=None, flip: bool = False, material=None, _contours_pre=None) -> Solid:
    """Generalized extrude: stack of (z, inset) layers. inset > 0 shrinks the outline, < 0 grows it (moulding
    profiles, stepped plinths, bevels, button caps, flared pocket cutters). plane/flip as in extrude().

    e.g. offset_stack(rect(1,1), [(0,0.05), (0.05,0), (0.3,0), (0.32,0.02), (0.34,0.02)])
    """
    contours = _contours_pre if _contours_pre is not None else _contours(shape)
    layers = [(float(z), float(i)) for z, i in layers]
    if len(layers) < 2:
        raise GeomError("offset_stack needs at least 2 layers")
    zs = np.array([l[0] for l in layers])
    if np.any(np.diff(zs) < -1e-12):
        raise GeomError("offset_stack layers must be in increasing z order")
    insets = np.array([l[1] for l in layers])
    zmax = zs.max() - zs.min() if zs.max() > zs.min() else 1.0
    tz = (zs - zs.min()) / zmax
    rings, vco, starts, ends = [], [], [], []
    maxin = float(insets.max())
    minin = float(insets.min())
    if maxin > 0 or minin < 0:  # micro-edges (< 5% of the bevel) would collapse first: merge them
        tol = 0.05 * max(maxin, -minin)
        contours = [_clean_contour(c, tol) for c in contours]
    for c in contours:
        mv = _miter_vectors(c)
        if maxin > 0:
            lim, (a, b, ln) = _max_inset(c, mv, where=True)
            if maxin > lim:
                raise GeomError(f"inset/bevel {maxin:g} m is too large for this profile (the edge "
                                f"({a[0]:.5g}, {a[1]:.5g})-({b[0]:.5g}, {b[1]:.5g}), {ln:.3g} m long, collapses at "
                                f"~{lim:.4g} m)", f"use bevel <= {lim * 0.9:.4g}; narrow parts/short edges limit it — round "
                                f"convex corners with shape.fillet(r >= bevel) and keep features wider than 2x bevel")
        if minin < 0:
            lim = _max_inset(c, -mv)
            if -minin > lim:
                raise GeomError(f"outset {-minin:g} m too large for this profile (an edge collapses)",
                                f"keep outsets below {lim * 0.9:.4g}")
        R = len(layers)
        pts = c[None, :, :] + insets[:, None, None] * mv[None, :, :]
        # twist / scale
        if twist:
            ang = np.radians(twist * tz)
            ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
            x, y = pts[..., 0].copy(), pts[..., 1].copy()
            pts[..., 0], pts[..., 1] = ca * x - sa * y, sa * x + ca * y
        if not (np.isscalar(scale_top) and scale_top == 1):
            st = np.array([scale_top, scale_top] if np.isscalar(scale_top) else scale_top, dtype=float)
            sc = 1 + (st[None, :] - 1) * tz[:, None]
            pts = pts * sc[:, None, :]
        ring = np.concatenate([pts, np.broadcast_to((zs - center_z)[:, None, None], (R, len(c), 1))], axis=2)
        rings.append(ring)
        vco.append(_perimeter_coord(c))
        starts.append(pts[0])
        ends.append(pts[-1])
    # validity: inset contours must not self-overlap
    for polys in (starts, ends):
        signed = sum(0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
                     for p in polys)
        cs_area = m3.CrossSection([np.ascontiguousarray(p) for p in polys], m3.FillRule.Positive).area()
        if signed > 1e-14 and abs(cs_area - signed) > 0.02 * abs(signed) + 1e-12:
            raise GeomError("the inset profile self-intersects (bevel/inset too large for narrow parts)",
                            "reduce bevel/inset or simplify the shape")
    # u coordinate: slant length along the side
    side_len = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(zs), np.diff(insets)))])
    v, t, cuv = _stack(rings, closed_path=False, wrap=True, u_coord=side_len, v_coords=vco,
                       cap_polys=(starts, ends))
    # swap uv so u runs around the perimeter (horizontal) and v up the side
    s = _build(v, t, cuv[..., ::-1], material)
    return _on_plane(s, plane, flip) if (plane is not None or flip) else s


# ====================================================================== revolve


def revolve_profile(profile2d: np.ndarray | list, *, angle: float = 360.0, start: float = 0.0,
                    segments: int | None = None, material=None, _extra_contours=None) -> Solid:
    """Revolve closed 2D contour(s) given as (x=radius, y=height) around the Z axis."""
    contours = [np.asarray(profile2d, dtype=float)] + list(_extra_contours or [])
    return _revolve_contours(contours, angle=angle, start=start, segments=segments, material=material)


def _revolve_contours(contours, *, angle, start, segments, material) -> Solid:
    full = abs(abs(angle) - 360.0) < 1e-9
    rmax = max(float(np.max(c[:, 0])) for c in contours)
    if rmax <= 0:
        raise GeomError("revolve profile has no area at x > 0", "profile x is the radius; draw it at x >= 0")
    if segments is None:
        segments = segments_for(rmax)
    n = max(3, int(round(segments * abs(angle) / 360.0))) if not full else max(3, int(segments))
    nring = n if full else n + 1
    angs = np.radians(start + angle * np.arange(nring) / n)
    ca, sa = np.cos(angs), np.sin(angs)
    verts, tris, cuv = [], [], []
    base = 0
    cap_ids = [[], []]
    for c in contours:
        K = len(c)
        x = np.maximum(c[:, 0], 0.0)
        on_axis = x <= 1e-12 * max(rmax, 1e-9)
        # vertex ids: grid (nring, K); axis vertices shared across rings
        ids = np.zeros((nring, K), np.int64)
        nv = base
        axis_id = {}
        vl = []
        for k in np.nonzero(on_axis)[0]:
            axis_id[k] = nv
            vl.append([[0.0, 0.0, c[k, 1]]])
            nv += 1
        off = np.nonzero(~on_axis)[0]
        grid = np.zeros((nring, len(off), 3))
        grid[:, :, 0] = ca[:, None] * x[off][None, :]
        grid[:, :, 1] = sa[:, None] * x[off][None, :]
        grid[:, :, 2] = c[off, 1][None, :]
        if len(off):
            vl.append(grid.reshape(-1, 3))
            ids[:, off] = nv + np.arange(nring * len(off)).reshape(nring, len(off))
            nv += nring * len(off)
        for k, i in axis_id.items():
            ids[:, k] = i
        verts.append(np.vstack(vl))
        base = nv
        per = _perimeter_coord(c)
        rr = np.arange(n)
        rn = (rr + 1) % nring
        jj = np.arange(K)
        jn = (jj + 1) % K
        A, B, C, D = ids[rr][:, jj], ids[rn][:, jj], ids[rn][:, jn], ids[rr][:, jn]
        uang = np.radians(angle * np.arange(n + 1) / n) * rmax
        U0 = uang[rr][:, None] * np.ones((1, K))
        U1 = uang[rr + 1][:, None] * np.ones((1, K))
        V0 = np.ones((n, 1)) * per[jj][None, :]
        V1 = np.ones((n, 1)) * per[jj + 1][None, :]
        t1 = np.stack([A, B, C], -1).reshape(-1, 3)
        t2 = np.stack([A, C, D], -1).reshape(-1, 3)
        uvA, uvB, uvC, uvD = (np.stack(p, -1) for p in ((U0, V0), (U1, V0), (U1, V1), (U0, V1)))
        tris += [t1, t2]
        cuv += [np.stack([uvA, uvB, uvC], 2).reshape(-1, 3, 2), np.stack([uvA, uvC, uvD], 2).reshape(-1, 3, 2)]
        cap_ids[0].append(ids[0])
        cap_ids[1].append(ids[-1])
    if not full:
        tl = np.asarray(m3.triangulate([np.ascontiguousarray(c) for c in contours]), np.int64).reshape(-1, 3)
        allp = np.vstack(contours)
        for w in (0, 1):
            gid = np.concatenate(cap_ids[w])
            t = gid[tl]
            uvc = allp[tl]
            if w == 1:  # profile plane mapping is left-handed w.r.t. the sweep direction
                t, uvc = t[:, ::-1], uvc[:, ::-1] * np.array([-1.0, 1.0])
            tris.append(t)
            cuv.append(uvc)
    v = np.vstack(verts)
    t = np.vstack(tris)
    cu = np.concatenate(cuv)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    return _build(v, t[ok], cu[ok], material)


def revolve(profile: Shape, *, angle: float = 360.0, start: float = 0.0, segments: int | None = None,
            axis="z", clip: bool | None = None, material=None) -> Solid:
    """Revolve a 2D Shape drawn in (x = radius, y = height) around the Z axis (Houdini Revolve SOP).

    angle < 360 makes a partial revolve with flat end caps (angles CCW around the axis from +X).
    Parts of the shape at x < 0 are clipped (clip=True silences the warning).
    axis: 'z' (default) or any direction — the result is rotated (minimal rotation) so the profile's
    height runs along it: axis='x' -> profile y runs along +X; axis='y' -> along +Y.
    """
    if not isinstance(profile, Shape):
        raise GeomError("revolve needs a Shape (closed region)",
                        "for an open profile curve use revolve_surface(curve) (gives a Mesh)")
    lo, hi = profile.bounds
    if lo[0] < -1e-9:
        if not clip:
            diag.warn(f"revolve: profile extends to x={lo[0]:.4g} < 0; the part left of the axis is clipped",
                      "draw the profile with x >= 0 (x is the radius), or pass clip=True to silence this")
        from .shape2d import rect
        profile = profile & rect(hi[0] + 1, (hi[1] - lo[1]) + 2, center=False).move(0, lo[1] - 1)
    s = _revolve_contours(profile.polygons(), angle=angle, start=start, segments=segments, material=material)
    a = unit(axis)
    if not np.allclose(a, Z):
        s = s.align("z", a)
    return s


# ====================================================================== sweep


def _resample_closed(c: np.ndarray, k: int) -> np.ndarray:
    return Polyline(c, closed=True).resample(count=k, keep_corners=False).pts


def _align_start(ref: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Cyclically shift c to best match ref (same count)."""
    k = len(c)
    if k > 400:
        i = int(np.argmin(np.linalg.norm(c - ref[0], axis=1)))
        return np.roll(c, -i, axis=0)
    idx = (np.arange(k)[:, None] + np.arange(k)[None, :]) % k
    cost = np.linalg.norm(c[idx] - ref[None, :, :], axis=2).sum(1)
    return np.roll(c, -int(np.argmin(cost)), axis=0)


def _orient_ccw(c: np.ndarray, ccw=True) -> np.ndarray:
    a = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    return c if (a > 0) == ccw else c[::-1].copy()


def _morph_contours(keys: list[tuple[float, Shape]], samples: int | None, resample: bool = True):
    """Resample keyframe shapes to matching contour structure. Returns (tkeys, [ (nkeys, K, 2) per contour ]).
    A section may be an (N,2) point array (one outline, its points used in the given order). resample=False keeps
    every section's own points (equal counts required): vertex i of one section connects to vertex i of the next."""
    polys = [k[1].polygons() if isinstance(k[1], Shape) else [np.asarray(k[1], float).reshape(-1, 2)] for k in keys]
    nc = {len(p) for p in polys}
    if len(nc) != 1:
        raise GeomError(f"morph profiles have different contour counts {sorted(nc)}",
                        "every keyframe shape needs the same number of outlines/holes")
    out = []
    for ci in range(len(polys[0])):
        cs = [p[ci] for p in polys]
        ccw = (0.5 * np.sum(cs[0][:, 0] * np.roll(cs[0][:, 1], -1) - np.roll(cs[0][:, 0], -1) * cs[0][:, 1])) > 0
        if not resample:
            if len({len(c) for c in cs}) != 1:
                raise GeomError(f"loft(resample=False): contour {ci} has different point counts "
                                f"{[len(c) for c in cs]} across sections", "give every section the same points")
            out.append(np.stack([_orient_ccw(c, ccw) for c in cs]))
            continue
        K = samples or max(len(c) for c in cs)
        K = max(K, 8)
        rs = [_orient_ccw(_resample_closed(_orient_ccw(c, ccw), K), ccw) for c in cs]
        for i in range(1, len(rs)):
            rs[i] = _align_start(rs[i - 1], rs[i])
        out.append(np.stack(rs))
    return np.array([k[0] for k in keys], float), out


# ---------------------------------------------------------------- polycurve profiles (exact, matched vertices)


def _is_points(p) -> bool:
    """An (N,2) point list or array (not keyframes [(t, profile), ...])."""
    if isinstance(p, np.ndarray):
        return p.ndim == 2
    return isinstance(p, (list, tuple)) and len(p) > 0 and all(
        isinstance(q, (list, tuple, np.ndarray)) and len(q) == 2 and np.isscalar(q[1]) for q in p)


def _profile_kind(profile) -> str:
    """'shape', 'shape_keys', 'curve', 'curve_keys' or 'fn'."""
    from .curves import Path2D
    if isinstance(profile, Shape):
        return "shape"
    if isinstance(profile, (Curve, Path2D)) or _is_points(profile):
        return "curve"
    if callable(profile):
        return "fn"
    if isinstance(profile, (list, tuple)) and profile and all(
            isinstance(k, (list, tuple)) and len(k) == 2 and np.isscalar(k[0]) for k in profile):
        shapes = [isinstance(k[1], Shape) for k in profile]
        if all(shapes):
            return "shape_keys"
        if not any(shapes):
            return "curve_keys"
        raise GeomError("profile keyframes mix Shapes and curves",
                        "use curve profiles (Path2D, Curve, points) for every key, or Shapes for every key")
    raise GeomError(f"unsupported profile {type(profile).__name__}",
                    "a Shape, a 2D curve (Path2D, polyline, spline, arc, (N,2) points), keyframes "
                    "[(t, profile), ...] or a function f(t) -> curve")


def _polycurve(p, closed: bool) -> Curve:
    """A 2D profile curve from a Path2D, a 2D Curve or (N,2) points (closed= applies to points and Path2D)."""
    from .curves import Path2D
    if isinstance(p, Path2D):
        if closed and not p._closed:                 # close a copy: the caller's path stays open
            p = copy.copy(p)
            p._parts = list(p._parts)
            p.close()
        return p.curve()
    if isinstance(p, Curve):
        if p.dim != 2:
            raise GeomError("profile curves are 2D (x = right of the path, y = up)",
                            "draw them with Path2D, polyline, spline or arc in 2D")
        return p
    if isinstance(p, Shape):
        raise GeomError("expected a curve profile, got a Shape",
                        "use Path2D or (N,2) points; or Shapes for every key (resampled by length)")
    a = np.asarray(p, float)
    if a.ndim != 2 or a.shape[1] != 2:
        raise GeomError(f"profile points must be (N, 2), got shape {a.shape}")
    return Polyline(a, closed=closed)


def _segments(c: Curve) -> list[Curve]:
    """The edges that are matched between profiles: every straight polyline edge and every other part (one Path2D
    command each: arc, cubic, spline)."""
    from .curves import Composite
    out = []
    for p in (c.parts if isinstance(c, Composite) else [c]):
        if isinstance(p, Polyline):
            q, n = p.pts, len(p.pts)
            out += [Polyline(q[[i, (i + 1) % n]]) for i in range(n if p.closed else n - 1)]
        else:
            out.append(p)
    return out


def _natural_edges(seg: Curve) -> int:
    if isinstance(seg, Polyline):
        return 1                                      # a straight edge stays one edge
    n = len(seg.flatten())                            # curves: by radius, like circle()
    return n if seg.closed else n - 1


def _edge_counts(seg_lists, samples, closed: bool) -> list[int]:
    S = len(seg_lists[0])
    if isinstance(samples, (list, tuple, np.ndarray)):
        e = [int(x) for x in samples]
        if len(e) != S or min(e) < 1:
            raise GeomError(f"samples= per segment needs {S} edge counts >= 1, got {e}",
                            "one count per straight edge / Path2D command, in drawing order")
        return e
    if samples is None:
        pick = seg_lists if len(seg_lists) <= 9 else [seg_lists[i] for i in
                                                      np.unique(np.linspace(0, len(seg_lists) - 1, 9).astype(int))]
        return [max(_natural_edges(sl[j]) for sl in pick) for j in range(S)]
    E = int(samples) if closed else int(samples) - 1
    if E < S:
        raise GeomError(f"samples={samples} is fewer than the profile's {S} segments",
                        f"use samples >= {S if closed else S + 1}, or None to keep the drawn vertices")
    lens = np.array([[s.length for s in sl] for sl in seg_lists])
    raw = (lens / np.maximum(lens.sum(1, keepdims=True), 1e-300)).mean(0) * E
    e = np.maximum(1, np.floor(raw)).astype(int)
    while e.sum() < E:
        e[int(np.argmax(raw - e))] += 1
    while e.sum() > E:
        cand = np.nonzero(e > 1)[0]
        e[cand[int(np.argmin((raw - e)[cand]))]] -= 1
    return e.tolist()


def _sample_segments(segs, edges, closed: bool) -> np.ndarray:
    pts = [s._eval(s.u_at(np.arange(e) / e)) for s, e in zip(segs, edges)]
    if not closed:
        pts.append(segs[-1].end[None])
    return np.vstack(pts)


def _area2(c: np.ndarray) -> float:
    return 0.5 * float(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))


_SEG_HINT = ("draw every profile with the same commands in the same order (one function, different numbers) or as "
             "point lists of equal length; match='length' resamples by length instead")


def _matcher(curves: list[Curve], samples, match: str):
    """One vertex structure for the given curves → (sample(curve) -> (K,2) points, closed). The sampler also takes
    later curves of the same structure (f(t) profiles)."""
    cl = {c.closed for c in curves}
    if len(cl) > 1:
        raise GeomError("profiles mix open and closed curves", "close() every Path2D, or none (open surfaces)")
    closed = cl.pop()
    if match == "segments":
        segs = [_segments(c) for c in curves]
        counts = sorted({len(s) for s in segs})
        if len(counts) > 1:
            raise GeomError(f"profiles have different segment counts {counts}", _SEG_HINT)
        edges = _edge_counts(segs, samples, closed)

        def sample(c):
            s = _segments(c)
            if len(s) != len(edges):
                raise GeomError(f"a profile has {len(s)} segments, the others {len(edges)}", _SEG_HINT)
            return _sample_segments(s, edges, closed)
    elif match == "length":
        if isinstance(samples, (list, tuple, np.ndarray)):
            raise GeomError("match='length' takes one total vertex count", "samples=64")
        K = int(samples) if samples else max(8, max(len(c.flatten()) for c in curves))

        def sample(c):
            return c.resample(count=K, keep_corners=False).pts
    else:
        raise GeomError(f"unknown match={match!r}", "'segments' (vertex i of every profile in the same place of the "
                        "same drawing command) or 'length' (uniform by length, for differently drawn profiles)")
    return sample, closed


def _consistent(out: list[np.ndarray], match: str, closed: bool) -> list[np.ndarray]:
    """Closed profiles wind one way: an error for matched segments, reoriented and start-aligned for 'length'."""
    if not closed or len(out) < 2:
        return out
    if match == "length":
        ccw = _area2(out[0]) > 0
        out = [_orient_ccw(o, ccw) for o in out]
        for i in range(1, len(out)):
            out[i] = _align_start(out[i - 1], out[i])
        return out
    s0 = np.sign(_area2(out[0]))
    bad = [i for i, o in enumerate(out) if np.sign(_area2(o)) != s0]
    if bad:
        raise GeomError(f"profile {bad[0]} winds the other way than profile 0",
                        "draw every profile in the same direction (all counter-clockwise)")
    return out


def _match(profiles, samples, match: str, closed: bool):
    """Resample profiles to one vertex count with matching structure → (list of (K,2) arrays, closed)."""
    curves = [_polycurve(p, closed) for p in profiles]
    sample, closed = _matcher(curves, samples, match)
    return _consistent([sample(c) for c in curves], match, closed), closed


def match_profiles(profiles, samples=None, *, match: str = "segments", closed: bool = True) -> list[np.ndarray]:
    """Resample 2D profiles (Path2D, Curve or (N,2) points) to the same vertex count, vertex i of each matching
    vertex i of the others: the edge loops sweep() connects. match='segments': every profile is drawn with the
    same commands (straight edges, arcs, cubics) and segment k gets the same number of edges everywhere;
    samples=None keeps straight edges single and splits curves by radius, an int sets the total vertex count, a list
    sets the edges per segment. match='length': uniform by length (profiles drawn differently).
    closed applies to point lists and Path2D."""
    return _match(profiles, samples, match, closed)[0]


def _interp_keys(tk: np.ndarray, c: np.ndarray, tn: np.ndarray, interp: str, periodic: bool = False) -> np.ndarray:
    """Interpolate key rings c (nk, K, 2) at path positions tn: 'spline' (smooth through every key), 'linear' or
    'ease' (smoothstep per span); before the first / after the last key the ring is held."""
    if interp not in ("spline", "linear", "ease"):
        raise GeomError(f"unknown interp={interp!r}", "use 'spline', 'linear' or 'ease'")
    if len(tk) == 1:
        return np.broadcast_to(c[:1], (len(tn),) + c.shape[1:]).copy()
    if periodic:                                     # closed path: the last key blends back into the first
        keep = tk < tk[0] + 1 - 1e-9
        tk, c = np.append(tk[keep], tk[0] + 1), np.concatenate([c[keep], c[:1]])
        tn = np.where(tn < tk[0], tn + 1, tn)
    if interp == "spline" and len(tk) > 2:
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(tk, c, axis=0, bc_type="periodic" if periodic else "natural")
        return cs(np.clip(tn, tk[0], tk[-1]))
    idx = np.clip(np.searchsorted(tk, tn, side="right") - 1, 0, len(tk) - 1)
    idx2 = np.clip(idx + 1, 0, len(tk) - 1)
    span = np.where(idx2 > idx, tk[idx2] - tk[idx], 1.0)
    w = np.clip((tn - tk[idx]) / span, 0, 1)
    if interp == "ease":
        w = w * w * (3 - 2 * w)
    return c[idx] * (1 - w)[:, None, None] + c[idx2] * w[:, None, None]


def _keys(profile) -> tuple[np.ndarray, list]:
    ks = sorted(profile, key=lambda k: float(k[0]))
    return np.array([float(k[0]) for k in ks]), [k[1] for k in ks]


def _ring_sampler(profile, kind: str, samples, match: str, interp, closed: bool, periodic: bool):
    """rings(tn) -> (R, K, 2) 2D rings with one vertex structure, for a curve profile, keyframes or f(t)
    → (rings, closed)."""
    if kind == "curve":
        (pts,), closed = _match([profile], samples, match, closed)
        return (lambda tn: np.broadcast_to(pts[None], (len(tn),) + pts.shape).copy()), closed
    if kind == "curve_keys":
        tk, profs = _keys(profile)
        out, closed = _match(profs, samples, match, closed)
        c = np.stack(out)
        return (lambda tn: _interp_keys(tk, c, tn, interp or "spline", periodic)), closed
    sample, closed = _matcher([_polycurve(profile(float(t)), closed) for t in np.linspace(0, 1, 9)], samples, match)
    return (lambda tn: np.stack(_consistent([sample(_polycurve(profile(float(t)), closed)) for t in tn],
                                            match, closed))), closed


def _refine_stations(path: Curve, u: np.ndarray, rings, angle: float = 3.75) -> np.ndarray:
    """Insert stations where a vertex's track along the path (arc length, x, y) turns more than ~2 x angle degrees
    between neighbouring stations — the same density as curves get elsewhere (~7.5 deg per segment)."""
    L = path.length
    cosmax = math.cos(math.radians(angle))
    for _ in range(8):
        mid = 0.5 * (u[:-1] + u[1:])
        both = np.empty(len(u) + len(mid))
        both[0::2], both[1::2] = u, mid
        s = np.asarray(path._len_at_u(both), float)
        r = rings(s / L)
        q = np.concatenate([np.broadcast_to(s[:, None, None], r.shape[:2] + (1,)), r], axis=2)
        d1, d2 = q[1::2] - q[0:-1:2], q[2::2] - q[1::2]
        cos = np.einsum("nkc,nkc->nk", d1, d2) / np.maximum(
            np.linalg.norm(d1, axis=2) * np.linalg.norm(d2, axis=2), 1e-300)
        bad = cos.min(axis=1) < cosmax
        if not bad.any() or len(u) > 2000:
            break
        u = np.unique(np.concatenate([u, mid[bad]]))
    return u


def _station_u(path: Curve, u: np.ndarray, ts, corner_angle: float) -> np.ndarray:
    """Add stations at normalized positions ts (profile keys), dropping regular samples close enough to leave thin
    slivers (path corners and ends stay)."""
    ts = np.asarray(ts, float)
    uk = path.u_at(np.mod(ts, 1.0) if path.closed else np.clip(ts, 0, 1))
    if len(u) > 2:
        s, sk = np.asarray(path._len_at_u(u)), np.asarray(path._len_at_u(uk))
        gap = 0.25 * float(np.median(np.diff(s)))
        keep = np.min(np.abs(s[:, None] - sk[None, :]), axis=1) > gap
        keep[0] = True
        if not path.closed:
            keep[-1] = True
        ck = np.round(np.asarray(path._corner_knots(corner_angle), float), 9)
        keep |= np.isin(np.round(u, 9), ck)
        u = u[keep]
    return np.unique(np.concatenate([u, uk]))


def _map_rings(fr: Frames, xy: np.ndarray) -> np.ndarray:
    """2D rings (R, K, 2) through the path frames → (R, K, 3), mitered at sharp path corners."""
    pts = fr.pos[:, None, :] + xy[..., 0:1] * fr.side[:, None, :] + xy[..., 1:2] * fr.up[:, None, :]
    if fr.miter is not None and np.any(fr.miter > 1 + 1e-9):
        rel = pts - fr.pos[:, None, :]
        d = np.einsum("nmk,nk->nm", rel, fr.miter_dir)
        pts = pts + ((fr.miter - 1)[:, None] * d)[..., None] * fr.miter_dir[:, None, :]
    return pts


def sweep(profile, path: Curve, *, spacing: float | None = None, count: int | None = None, up="z",
          mode: str = "rmf", twist=0.0, scale=1.0, caps: bool = True, samples=None,
          at=None, check: bool = True, interp: str | None = None, match: str = "segments", material=None) -> Solid:
    """Sweep a 2D profile along a 3D path into a Solid. Profile x maps to the path's right side, y to its up.

    profile: a Shape (may have holes; outlines resampled by length when morphing), or a closed polycurve with exact
             vertices — Path2D, polyline/spline/arc or (N,2) points — or keyframes [(t, profile), ...] (t in 0..1
             along the path) to change it along the path, or f(t) -> polycurve evaluated at every station.
             Polycurves keep the vertices you draw (edge loops): vertex i of every section connects to vertex i of
             the next (see match_profiles: samples= sets the vertex count, int or edges per segment).
    interp: between keyframes, 'spline' (smooth through every key; default for curves), 'linear' or 'ease'
            (default for Shapes). Keys become stations; closed paths wrap from the last key to the first.
    path: Curve (closed path -> ring/torus-like solid with no caps).
    spacing/count: sampling along the path (default: adaptive, plus stations where a curve section changes along
            it). Given, they set the edge rings exactly (plus one at every key). Corners of polylines are mitered.
    mode: 'rmf' (rotation minimizing, default) or 'up' (keep profile y towards `up`; roads, rails, trims).
    twist: roll in degrees (total, ramp or f(t)). scale: number, (start, end), [(t, s), ...] or f(t).
    Sampling refines automatically where the scale ramp curves (domes/tips stay round); at=[t, ...] forces
    extra stations (0..1 along the path).
    """
    if not isinstance(path, Curve):
        raise GeomError("sweep path must be a Curve", "use polyline(...), spline(...), arc(...), helix(...)")
    if path.dim == 2:
        path = path.to3d()
    kind = _profile_kind(profile)
    L = path.length
    poly = isinstance(path, Polyline)
    ca = 0.5 if poly else 20.0
    if spacing is None and count is None:
        if poly:
            # corners + ends only, plus subdivisions when twisting/scaling/morphing
            plain = (np.isscalar(twist) and twist == 0) and (np.isscalar(scale) and scale == 1) and \
                kind in ("shape", "curve")
            u = path.resample_u(spacing=L if plain else L / 32, corner_angle=ca)
        else:
            u = path.resample_u(count=path.auto_count(), corner_angle=ca)
    else:
        u = path.resample_u(spacing=spacing, count=count, corner_angle=ca)
    ring_at = None
    if kind in ("curve", "curve_keys", "fn"):
        ring_at, closed_p = _ring_sampler(profile, kind, samples, match, interp, True, path.closed)
        if not closed_p:
            raise GeomError("sweep needs a closed profile for a solid",
                            "close() the Path2D / pass a closed curve, or sweep_surface(...) for an open surface")
    if kind == "curve_keys":
        u = _station_u(path, u, _keys(profile)[0], ca)
    if kind in ("curve_keys", "fn") and spacing is None and count is None:
        u = _refine_stations(path, u, ring_at)
    if at is not None:
        u = np.unique(np.concatenate([u, path.u_at(np.clip(np.asarray(at, float), 0, 1))]))
    if not (np.isscalar(scale) and scale == 1) and not path.closed:
        # insert stations where the scale ramp deviates from linear between samples (round domes, sharp tips)
        def tn_of(uu):
            return np.asarray(path._len_at_u(uu), float) / L
        smax = float(np.max(np.abs(ramp(scale, np.linspace(0, 1, 64))))) or 1.0
        for _ in range(8):
            t0 = tn_of(u)
            mid_u = 0.5 * (u[:-1] + u[1:])
            tm = tn_of(mid_u)
            s0, s1, sm = ramp(scale, t0[:-1]), ramp(scale, t0[1:]), ramp(scale, tm)
            if np.ndim(sm) == 2:
                err = np.max(np.abs(sm - 0.5 * (s0 + s1)), axis=1)
            else:
                err = np.abs(sm - 0.5 * (s0 + s1))
            bad = err > 0.01 * smax
            if not bad.any() or len(u) > 4000:
                break
            u = np.unique(np.concatenate([u, mid_u[bad]]))
    fr = Frames.from_curve(path, u, up=up, mode=mode, twist=twist, corner_angle=ca)
    tn = fr.tnorm
    sc = ramp(scale, tn) if not (np.isscalar(scale) and scale == 1) else None
    if kind == "shape_keys":
        tk, cont = _morph_contours(list(profile), samples)
        per_ring = [_interp_keys(tk, c, tn, interp or "ease") for c in cont]
    elif kind == "shape":
        cont = [c for c in _contours(profile)]
        per_ring = [np.broadcast_to(c[None], (len(fr),) + c.shape) for c in cont]
    else:
        xy = ring_at(tn)
        if _area2(xy[0]) < 0:                        # counter-clockwise, like Shape outlines (caps, normals)
            xy = np.roll(xy[:, ::-1], 1, axis=1)
        per_ring = [xy]
    rings, vco = [], []
    for pr in per_ring:
        xy = pr.copy()
        if sc is not None:
            s2 = sc if sc.ndim == 2 else np.stack([sc, sc], -1)
            xy = xy * s2[:, None, :]
        rings.append(_map_rings(fr, xy))
        vco.append(_perimeter_coord(pr[0]))
    if check:
        _check_sweep(fr, rings)
    closed = fr.closed
    cap = None
    if caps and not closed:
        cap = ([pr[0] * (1 if sc is None else (sc[0] if sc.ndim == 1 else sc[0])) for pr in per_ring],
               [pr[-1] * (1 if sc is None else (sc[-1] if sc.ndim == 1 else sc[-1])) for pr in per_ring])
    elif not caps and not closed:
        raise GeomError("sweep with caps=False is an open surface", "use sweep_surface(...) for open meshes")
    u = np.append(fr.s, fr.length) if closed else fr.s
    v, t, cuv = _stack(rings, closed_path=closed, wrap=True, u_coord=u, v_coords=vco, cap_polys=cap)
    return _build(v, t, cuv, material)


def _check_sweep(fr: Frames, rings: list[np.ndarray]) -> None:
    n = len(fr)
    if n < 3:
        return
    dt = np.diff(fr.t, axis=0)
    ds = np.maximum(np.diff(fr.s), 1e-12)
    k = dt / ds[:, None]  # curvature vector between samples
    kap = np.linalg.norm(k, axis=1)
    sharp = (fr.miter[:-1] > 1 + 1e-6) | (fr.miter[1:] > 1 + 1e-6)
    kn = k / np.maximum(kap, 1e-300)[:, None]
    worst = 0.0
    where = None
    for pts in rings:
        rel = pts[:-1] - fr.pos[:-1, None, :]
        ext = np.einsum("nmk,nk->nm", rel, kn).max(axis=1)
        ratio = ext * kap
        ratio[sharp] = 0
        i = int(np.argmax(ratio))
        if ratio[i] > worst:
            worst, where = float(ratio[i]), i
    if worst > 1.0:
        r = 1 / max(kap[where], 1e-12)
        diag.warn(f"sweep self-intersects near s={fr.s[where]:.4g} m (pos {fmt_vec(fr.pos[where])}): path bend "
                  f"radius {r:.4g} m < profile extent {worst * r:.4g} m",
                  "smooth the path (larger fillet/spline radius) or make the profile smaller there")


def pipe(path: Curve, radius: float, *, inner: float = 0.0, segments: int | None = None, **kw) -> Solid:
    """Round tube along a path (cables, handles, railings). inner > 0 makes it hollow."""
    from .shape2d import circle
    n = segments_for(radius, segments)
    prof = circle(radius, segments=n)
    if inner > 0:
        prof = prof - circle(inner, segments=n)
    return sweep(prof, path, **kw)


# ====================================================================== loft


def loft(shapes: Sequence[Shape], *, heights: Sequence[float] | None = None, path: Curve | None = None,
         at: Sequence[float] | None = None, samples: int | None = None, smooth: bool = True,
         steps: int = 6, caps: bool = True, resample: bool = True, material=None) -> Solid:
    """Skin a solid through 2D sections (profile x = right, y = up of the path frame; for heights=, the
    sections lie in XY planes).
    samples: points per contour after resampling (default: the max vertex count of the sections, >= 8;
    raise it to keep small features such as a fuller groove).

    heights: z of each section (sections stacked along +Z), or path + at (t in 0..1 per section).
    Sections may differ in shape (rect -> circle, blade cross-sections); contours are resampled to the
    same count and aligned. smooth=True interpolates with a spline between sections (steps per span).
    resample=False: keep the sections' own points (same count each) so vertex i connects to vertex i — exact edge
    flow for hard-surface skins (teeth, panels). Pass sections as (N,2) point arrays for exact correspondence: a Shape
    may start its outline anywhere.
    """
    shapes = list(shapes)
    if len(shapes) < 2:
        raise GeomError("loft needs at least 2 sections")
    if path is None:
        if heights is None or len(heights) != len(shapes):
            raise GeomError("loft needs heights=[z per section] (or path= and at=)")
        hz = np.asarray(heights, float)
        path_c = Polyline(np.column_stack([np.zeros(len(hz)), np.zeros(len(hz)), hz]))
        tks = (hz - hz[0]) / max(hz[-1] - hz[0], 1e-12)
        frames_up = "y"
        L = hz[-1] - hz[0]
    else:
        path_c = path if path.dim == 3 else path.to3d()
        if at is None:
            at = np.linspace(0, 1, len(shapes))
        tks = np.asarray(at, float)
        frames_up = "z"
        L = path_c.length
    tk, cont = _morph_contours(list(zip(tks, shapes)), samples, resample)
    nspan = len(tk) - 1
    tdense = np.unique(np.concatenate([np.linspace(tk[i], tk[i + 1], steps + 1) for i in range(nspan)])) \
        if smooth else tk
    if path is not None:  # follow curved paths smoothly
        tdense = np.unique(np.concatenate([tdense, np.linspace(tk[0], tk[-1], path_c.auto_count())]))
    rings_2d = []
    for c in cont:
        if smooth and len(tk) > 2:
            from scipy.interpolate import CubicSpline
            cs = CubicSpline(tk, c, axis=0, bc_type="natural")
            rings_2d.append(cs(tdense))
        else:
            idx = np.clip(np.searchsorted(tk, tdense, side="right") - 1, 0, len(tk) - 2)
            w = (tdense - tk[idx]) / np.maximum(tk[idx + 1] - tk[idx], 1e-12)
            rings_2d.append(c[idx] * (1 - w)[:, None, None] + c[idx + 1] * w[:, None, None])
    if path is None:
        z = hz[0] + tdense * (hz[-1] - hz[0])
        rings = [np.concatenate([r, np.broadcast_to(z[:, None, None], r.shape[:2] + (1,))], axis=2)
                 for r in rings_2d]
        u = z - z[0]
    else:
        u_par = path_c.u_at(tdense)
        fr = Frames.from_curve(path_c, u_par, up=frames_up)
        rings = [fr.pos[:, None, :] + r[..., 0:1] * fr.side[:, None, :] + r[..., 1:2] * fr.up[:, None, :]
                 for r in rings_2d]
        u = tdense * L
    vco = [_perimeter_coord(r[0]) for r in rings_2d]
    cap = ([r[0] for r in rings_2d], [r[-1] for r in rings_2d]) if caps else None
    if not caps:
        raise GeomError("loft with caps=False is an open surface", "use loft_surface(...) for open meshes")
    v, t, cuv = _stack(rings, closed_path=False, wrap=True, u_coord=u, v_coords=vco, cap_polys=cap)
    return _build(v, t, cuv, material)


# ====================================================================== arrays


def linear_array(obj, count: int, step) -> object:
    """count copies, each moved by `step` (x,y,z) from the previous. Solids are unioned."""
    st = vec3(step, "step")
    copies = [obj.move(st * i) for i in range(int(count))]
    return _combine(copies, obj)


def radial_array(obj, count: int, *, angle: float = 360.0, axis="z", center=(0, 0, 0)) -> object:
    """count copies rotated around an axis through `center`. angle=360 spreads evenly (no duplicate)."""
    full = abs(angle - 360) < 1e-9
    step = angle / count if full else (angle / max(count - 1, 1))
    copies = [obj.rotate(axis=axis, angle=step * i, about=center) for i in range(int(count))]
    return _combine(copies, obj)


def path_array(obj, path: Curve, *, count: int | None = None, spacing: float | None = None, align: bool = True,
               up="z", axis="y") -> object:
    """Place copies along a curve. align=True orients each copy's local `axis` along the path tangent
    (and local +Z towards `up`)."""
    if count is None and spacing is None:
        raise GeomError("path_array needs count= or spacing=")
    fr = path.frames(count=count, spacing=spacing, up=up, mode="up")
    copies = []
    a = unit(axis)
    for i in range(len(fr)):
        if align:
            # local frame: axis -> tangent, z -> up
            R_world = np.column_stack([fr.side[i], fr.t[i], fr.up[i]])  # maps local x,y,z (with y=forward)
            from ._util import rot_align
            R_local = rot_align(a, "y")
            m = np.eye(4)
            m[:3, :3] = R_world @ R_local
            m[:3, 3] = fr.pos[i]
            copies.append(obj.transform(m))
        else:
            copies.append(obj.move(fr.pos[i]))
    return _combine(copies, obj)


def _combine(copies, proto):
    from .mesh import Mesh
    from .group import Group
    if isinstance(proto, Solid):
        return union(copies)
    if isinstance(proto, Mesh):
        return Mesh.concat(copies)
    g = Group("array")
    for i, c in enumerate(copies):
        g.add(f"item_{i}", c)
    return g


def mirror_union(obj: Solid, normal="x", origin=(0, 0, 0)) -> Solid:
    """obj united with its mirror image."""
    return union(obj, obj.mirror(normal, origin))
