"""Deformers: bend, twist, taper, deform-along-path, lattice (FFD), noise displacement, relax.

All work on Solid and Mesh (Groups: each leaf in world space). Deformers move existing vertices, so
refine first when the input is coarse: obj.refine_to_length(0.01).
"""
from __future__ import annotations

import math
import sys

import manifold3d as m3
import numpy as np

from ._util import GeomError, Z, normalize_rows, ramp, unit, vec3
from .curves import Curve
from .group import Group
from .mesh import Mesh
from .solid import NUM_PROP, Solid


def warp(obj, fn):
    """Apply fn((N,3) world points) -> (N,3) to any Solid/Mesh/Group."""
    if isinstance(obj, (Solid, Mesh)):
        return obj.warp(fn)
    if isinstance(obj, Group):
        g = Group(obj.name, anchors=obj.anchors)
        for path, o in obj.leaves():
            g.add(path.replace("/", "."), warp(o, fn))
        return g
    raise GeomError(f"cannot deform {type(obj).__name__}")


def _axes(axis, direction):
    a = unit(axis, "axis")
    d = vec3(direction, "direction")
    d = d - np.dot(d, a) * a
    if np.linalg.norm(d) < 1e-9:
        raise GeomError("bend direction must not be parallel to the axis")
    d /= np.linalg.norm(d)
    return a, d, np.cross(a, d)


def bend(obj, angle: float, *, axis="z", direction="x", origin=None, limits=None):
    """Bend the object along `axis` so it curls towards `direction` by `angle` degrees in total
    over its extent along the axis (or over `limits`=(start, end) measured along the axis).
    Beyond the limits the shape continues straight (tangent)."""
    if abs(angle) < 1e-9:
        return obj
    a, d, n = _axes(axis, direction)
    bb = obj.bbox
    o = bb.center + (np.dot(bb.min - bb.center, a)) * a if origin is None else vec3(origin)
    s0, s1 = (0.0, float(np.dot(bb.max - o, a))) if limits is None else (limits[0] - np.dot(o, a), limits[1] - np.dot(o, a))
    L = max(s1 - s0, 1e-12)
    theta = math.radians(angle)
    R = L / theta

    def f(p):
        rel = p - o
        s = rel @ a
        dd = rel @ d
        nn = rel @ n
        sc = np.clip(s, s0, s1)
        phi = (sc - s0) / R
        r = R - dd
        c = R * d  # center relative to o (at s=s0)
        pos = (s0 * a)[None] + c[None] + (-np.cos(phi) * r)[:, None] * d[None] + (np.sin(phi) * r)[:, None] * a[None] \
            + nn[:, None] * n[None]
        # straight continuation beyond limits
        extra = (s - sc)
        tang = (np.cos(phi))[:, None] * a[None] + (np.sin(phi))[:, None] * d[None]
        pos = pos + extra[:, None] * tang
        return o + pos
    return warp(obj, f)


def twist(obj, angle: float, *, axis="z", center=None):
    """Twist around `axis` (through `center`, default bbox center) by `angle` degrees end to end."""
    a = unit(axis, "axis")
    bb = obj.bbox
    c = bb.center if center is None else vec3(center)
    s0, s1 = float(np.dot(bb.min - c, a)), float(np.dot(bb.max - c, a))
    s0, s1 = min(s0, s1), max(s0, s1)
    L = max(s1 - s0, 1e-12)

    def f(p):
        rel = p - c
        s = rel @ a
        t = np.radians(angle) * (s - s0) / L
        par = s[:, None] * a[None]
        perp = rel - par
        cr = np.cross(a[None], perp)
        rot = perp * np.cos(t)[:, None] + cr * np.sin(t)[:, None]
        return c + par + rot
    return warp(obj, f)


def taper(obj, end: float, *, start: float = 1.0, axis="z", center=None, curve=None):
    """Scale cross-sections linearly from `start` to `end` along `axis` (around bbox center line).
    curve: optional ramp f(t)->scale overriding start/end (t in 0..1 along the axis)."""
    a = unit(axis, "axis")
    bb = obj.bbox
    c = bb.center if center is None else vec3(center)
    s0, s1 = float(np.dot(bb.min - c, a)), float(np.dot(bb.max - c, a))
    lo, hi = min(s0, s1), max(s0, s1)

    def f(p):
        rel = p - c
        s = rel @ a
        t = (s - lo) / max(hi - lo, 1e-12)
        k = ramp(curve, t) if curve is not None else start + (end - start) * t
        par = s[:, None] * a[None]
        return c + par + (rel - par) * k[:, None]
    return warp(obj, f)


def _max_edge_along(obj, a: np.ndarray) -> float:
    try:
        if isinstance(obj, Solid):
            mg = obj.m.to_mesh64()
            v = np.asarray(mg.vert_properties)[:, :3]
            t = np.asarray(mg.tri_verts, np.int64)
        elif isinstance(obj, Mesh):
            v, t = obj.verts, obj.tris
        else:
            return 0.0
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        return float(np.abs((v[e[:, 0]] - v[e[:, 1]]) @ a).max())
    except Exception:
        return 0.0


def along_path(obj, path: Curve, *, axis="x", up="z", fit: str = "stretch", mode: str = "up", twist=0.0,
               scale=1.0, offset: float = 0.0, samples: int | None = None, refine: float | None = None):
    """Deform an object so its `axis` follows a path (Houdini PathDeform / Blender curve modifier).

    The object's extent along `axis` (from its bbox min) maps to arc length on the path:
      fit='stretch' -> whole object spans the whole path; fit='none' -> 1:1 meters (+ offset).
    Its local `up` maps to the path frame's up; the remaining axis to the frame's side.
    twist (deg) and scale ramps work like sweep(). refine=edge length subdivides a Solid first (deformers
    only move existing vertices; a warning tells you when the input is too coarse).
    """
    a = unit(axis, "axis")
    u_ = vec3(up, "up")
    u_ = u_ - np.dot(u_, a) * a
    if np.linalg.norm(u_) < 1e-9:
        raise GeomError("along_path: up must differ from axis")
    u_ /= np.linalg.norm(u_)
    side_local = np.cross(a, u_)  # local right axis when looking along +a with u_ up
    p3 = path if path.dim == 3 else path.to3d()
    if refine and isinstance(obj, Solid):
        obj = obj.refine_to_length(refine)
    ext0 = float(max(np.dot(obj.bbox.corners(), a)) - min(np.dot(obj.bbox.corners(), a)))
    me = _max_edge_along(obj, a)
    if ext0 > 0 and me > ext0 / 6:
        from . import diag
        diag.warn(f"along_path: input has edges {me:.3g} m long along the deform axis (object length {ext0:.3g} m);"
                  " it will bend only at existing vertices",
                  f"pass refine={ext0 / 24:.3g} (or build it with more segments along the axis)")
    n = samples or max(64, p3.auto_count(3.0))
    fr = p3.frames(count=n, up="z", mode=mode, twist=twist)
    L = fr.length
    bb = obj.bbox
    smin = float(np.dot(bb.min, a)) if np.all(a >= 0) else float(min(np.dot(bb.corners(), a)))
    smax = float(max(np.dot(bb.corners(), a)))
    ext = max(smax - smin, 1e-12)
    S = fr.s

    def f(p):
        s_local = p @ a - smin
        sp = s_local / ext * L if fit == "stretch" else s_local + offset
        y = p @ u_
        t = np.clip(sp, 0, L)
        pos = np.stack([np.interp(t, S, fr.pos[:, k]) for k in range(3)], 1)
        up_ = normalize_rows(np.stack([np.interp(t, S, fr.up[:, k]) for k in range(3)], 1))
        tg = normalize_rows(np.stack([np.interp(t, S, fr.t[:, k]) for k in range(3)], 1))
        side = normalize_rows(np.cross(tg, up_))
        sc = ramp(scale, t / L) if not (np.isscalar(scale) and scale == 1) else None
        xr = p @ side_local  # local right axis (a x up), maps to the frame's side (t x up)
        if sc is not None:
            if sc.ndim == 2:
                xr, y = xr * sc[:, 0], y * sc[:, 1]
            else:
                xr, y = xr * sc, y * sc
        out = pos + xr[:, None] * side + y[:, None] * up_
        beyond = sp - t
        return out + beyond[:, None] * tg
    return warp(obj, f)


class Lattice:
    """Free-form deformation lattice around a bounding box.

    lat = Lattice(obj, divisions=(2, 2, 3))    # control points: lat.points (3, 3, 4, 3) world coords
    lat.points[:, :, -1] += (0, 0, 0.1)         # move the top layer up
    lat.scale_layer("z", -1, 0.5)               # shrink the top layer around its center
    out = lat.apply(obj)                        # Bernstein (Bezier) FFD
    """

    def __init__(self, obj_or_bbox, divisions=(2, 2, 2), padding: float = 0.0):
        if hasattr(obj_or_bbox, "bbox"):
            bb = obj_or_bbox.bbox
            lo, hi = bb.min - padding, bb.max + padding
        else:
            lo, hi = (np.asarray(v, float) for v in obj_or_bbox)
        size = np.where(hi - lo < 1e-9, 1e-9, hi - lo)
        self.lo, self.size = lo, size
        self.div = tuple(int(d) for d in divisions)
        g = [np.linspace(0, 1, d + 1) for d in self.div]
        U, V, W = np.meshgrid(*g, indexing="ij")
        self.rest = lo + np.stack([U, V, W], -1) * size
        self.points = self.rest.copy()

    def layer(self, axis: str, index: int):
        """View (numpy) of one layer of control points along an axis: lat.layer('z', -1) += ..."""
        k = "xyz".index(axis)
        sl = [slice(None)] * 3
        sl[k] = index
        return self.points[tuple(sl)]

    def scale_layer(self, axis: str, index: int, factor, center=None) -> "Lattice":
        k = "xyz".index(axis)
        L = self.layer(axis, index)
        c = L.reshape(-1, 3).mean(0) if center is None else vec3(center)
        f = np.array([factor] * 3 if np.isscalar(factor) else factor, float)
        f[k] = 1.0
        L[...] = c + (L - c) * f
        return self

    def move_layer(self, axis: str, index: int, offset) -> "Lattice":
        L = self.layer(axis, index)
        L += vec3(offset)
        return self

    def deform_points(self, p: np.ndarray) -> np.ndarray:
        from math import comb
        t = (p - self.lo) / self.size
        out = np.zeros_like(p)
        B = []
        for k in range(3):
            n = self.div[k]
            tk = np.clip(t[:, k], 0, 1)[:, None]
            i = np.arange(n + 1)[None]
            coef = np.array([comb(n, j) for j in range(n + 1)], float)[None]
            B.append(coef * tk ** i * (1 - tk) ** (n - i))
        disp = self.points - self.rest
        d = np.einsum("ni,nj,nk,ijkd->nd", B[0], B[1], B[2], disp)
        return p + d

    def apply(self, obj):
        return warp(obj, self.deform_points)


def _solid_vertex_op(s: Solid, fn) -> Solid:
    """Rebuild a Solid after moving its vertices with fn(pos (V,3), normals (V,3), adjacency) -> pos.
    Keeps UVs, material IDs and topology."""
    mg = s.m.to_mesh64()
    vp = np.array(mg.vert_properties, dtype=np.float64)
    tv = np.asarray(mg.tri_verts, dtype=np.int64)
    canon = np.arange(len(vp))
    mf = np.asarray(mg.merge_from_vert, dtype=np.int64)
    mt = np.asarray(mg.merge_to_vert, dtype=np.int64)
    if len(mf):
        canon[mf] = mt
    uniq, inv = np.unique(canon, return_inverse=True)
    pos = vp[uniq, :3]
    tri = inv[tv]
    fnrm = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    vn = np.zeros_like(pos)
    for k in range(3):
        np.add.at(vn, tri[:, k], fnrm)
    vn = normalize_rows(vn)
    newpos = np.asarray(fn(pos, vn, tri), dtype=np.float64)
    vp[:, :3] = newpos[inv]
    if vp.shape[1] < NUM_PROP:
        vp = np.concatenate([vp, np.zeros((len(vp), NUM_PROP - vp.shape[1]))], 1)
    mesh = m3.Mesh64(vp, tv.astype(np.uint64), mf.astype(np.uint64), mt.astype(np.uint64),
                     np.asarray(mg.run_index, np.uint64), np.asarray(mg.run_original_id, np.uint32))
    m = m3.Manifold(mesh)
    if m.status() != m3.Error.NoError:
        raise GeomError(f"vertex operation broke the solid ({m.status().name})", "use a smaller amount")
    out = Solid(m, s.tags, s.anchors, s.name)
    out.shade = s.shade
    return out


def displace(obj, amount: float, *, freq: float = 4.0, octaves: int = 4, seed: int = 0, kind: str = "fbm",
             fn=None, refine: float | None = None):
    """Push vertices along their normals by amount * noise(p * freq). kind: fbm | ridged | voronoi | perlin.
    fn(points (N,3), normals (N,3)) -> (N,) overrides the noise. refine=edge length to subdivide first.
    Great for rocks, bark, terrain, worn stone. Keeps UVs/materials."""
    from . import noise as nz
    if refine:
        obj = obj.refine_to_length(refine) if isinstance(obj, Solid) else obj

    def field(p, n):
        if fn is not None:
            return np.asarray(fn(p, n), float)
        q = p * freq
        if kind == "fbm":
            return nz.fbm(q, octaves=octaves, seed=seed)
        if kind == "ridged":
            return nz.ridged(q, octaves=octaves, seed=seed) - 0.5
        if kind == "voronoi":
            return nz.voronoi(q, seed=seed) - 0.5
        if kind == "perlin":
            return nz.perlin(q, seed=seed)
        raise GeomError(f"unknown noise kind {kind!r}", "fbm, ridged, voronoi or perlin")

    if isinstance(obj, Solid):
        return _solid_vertex_op(obj, lambda p, n, t: p + n * (amount * field(p, n))[:, None])
    if isinstance(obj, Mesh):
        n = obj.vertex_normals()
        return obj.copy(verts=obj.verts + n * (amount * field(obj.verts, n))[:, None], normals=None)
    raise GeomError("displace needs a Solid or Mesh")


def relax(obj, iterations: int = 5, factor: float = 0.5, *, keep_volume: bool = True, weight=None):
    """Laplacian smoothing (Taubin when keep_volume) — softens noise/facets on organic shapes.
    weight= a mask Field (masks.falloff / masks.geodesic / ...) limits it to a region: a local smooth brush for
    lumps and dents (the rest of the surface does not move). Groups: each leaf, weight in world space."""
    from scipy.sparse import coo_matrix, diags

    def make(field, W4):
        def smooth(p, n, tri):
            V = len(p)
            e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
            e = np.concatenate([e, e[:, ::-1]])
            A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(V, V)).tocsr()
            A.data[:] = 1.0
            deg = np.asarray(A.sum(1)).ravel()
            Wm = diags(1 / np.maximum(deg, 1)) @ A
            if field is not None:
                R, t = W4[:3, :3], W4[:3, 3]
                nn = n if n is not None else np.zeros_like(p)
                w = np.clip(np.asarray(field(p @ R.T + t, normalize_rows(nn @ np.linalg.inv(R)) if n is not None
                                             else nn), float).reshape(-1), 0, 1)[:, None]
            else:
                w = 1.0
            q = p.copy()
            for _ in range(iterations):
                q = q + w * factor * (Wm @ q - q)
                if keep_volume:
                    q = q - w * (factor + 0.03) * (Wm @ q - q)
            return q
        return smooth

    from .masks import as_field
    field = as_field(weight) if weight is not None else None

    def one(o, W4):
        fn = make(field, W4)
        if isinstance(o, Solid):
            return _solid_vertex_op(o, fn)
        if isinstance(o, Mesh):
            return o.copy(verts=fn(o.verts, o.vertex_normals() if field is not None else None, o.tris), normals=None)
        raise GeomError("relax needs a Solid, Mesh or Group")

    if isinstance(obj, Group):
        from .surfpaint import _map_leaves
        return _map_leaves(obj, lambda o, W, memo: one(o, W))
    if isinstance(obj, (Solid, Mesh)):
        return one(obj, np.eye(4))
    raise GeomError("relax needs a Solid or Mesh")


# ---------------------------------------------------------------- soft (proportional) transforms

def _rotate_about(P, pivot, axis, ang):
    """Rotate points P about the line (pivot, axis) by per-point angles ang (radians)."""
    k = unit(axis)
    v = P - pivot
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    return pivot + v * c + np.cross(k[None], v) * s + k[None] * (v @ k)[:, None] * (1 - c)


def soft(obj, weight, *, move=None, scale=None, rotate=None, inflate: float | None = None, pivot=None, fn=None,
         normalize: bool = False, detail: float | None = None, add_tris: int | None = None,
         max_tris: int | None = None, sharp_angle: float = 35.0, verbose: bool = False):
    """Soft (proportional) transform: every vertex blends toward the transformed position by its weight (0..1) —
    sculpt-style local edits by code. weight: a mask Field (masks.falloff / masks.geodesic / any masks product) or
    a number. Transforms (combine freely, applied in this order):
      move=(dx, dy, dz)                  push the region (a jaw out, a bow up, a sheer line raised)
      scale=s | (sx, sy, sz)             about pivot (default: the weighted centre of the region)
      rotate=(axis, degrees)             about pivot; each vertex turns by weight x degrees (smooth bends, leans)
      inflate=metres                     along the vertex normal (bulge > 0, dent < 0)
      fn=p -> p'                         any custom map, blended by the weight
    The edit is weight x transform, so it delivers fully only where the weight reaches 1 ON THE SURFACE. A falloff
    centred inside the volume (a joint, a bone point) peaks well below 1 at the skin: a 14 % scale then gives
    1-9 %. soft() warns when the surface peak is below 0.5; normalize=True rescales the weight so its surface peak
    is 1 (or centre the falloff on the surface: surface_anchor / closest_point). verbose=True prints the peak weight
    and the displacement actually achieved.
    The mesh is refined where the weight changes so the falloff stays smooth (detail= edge length, default 1/60 of
    the size; add_tris= / max_tris= budget). Works best on even topology: remesh() first for big edits.
    Groups: each leaf in world space (peak and normalize over all leaves). Warns when the edit folds the surface.

        head = soft(head, mk.falloff(jaw_pt, 0.04) * mk.facing("-y"), scale=(1.15, 1, 1))
        hull = soft(hull, mk.falloff(bow_pt, 6.0, profile="smooth"), move=(0, 0, 1.0))
        cap = soft(cap, mk.geodesic(cap, lip_pts, 0.03), inflate=0.004)
    """
    from . import diag
    from .masks import as_field
    from .surfpaint import _defaults, _from_mesh, _from_solid, _map_leaves, _refine, _to_mesh, _to_solid, \
        _world_field
    field = as_field(weight)

    def transform(P, N, w):
        out = P.copy()
        piv = None
        if scale is not None or rotate is not None:
            if pivot is not None:
                piv = vec3(pivot)
            else:
                sw = float(w.sum())
                piv = (P * w[:, None]).sum(0) / sw if sw > 0 else P.mean(0)
        if move is not None:
            out = out + w[:, None] * vec3(move)[None]
        if scale is not None:
            s = np.broadcast_to(np.asarray(scale, float), (3,))
            out = piv + (out - piv) * (1 + w[:, None] * (s[None] - 1))
        if rotate is not None:
            axis, deg = rotate
            out = _rotate_about(out, piv, vec3(axis), np.radians(float(deg)) * w)
        if inflate is not None:
            out = out + N * (w * float(inflate))[:, None]
        if fn is not None:
            q = np.asarray(fn(out), float)
            out = out + w[:, None] * (q - out)
        return out

    def world_weights(X, N, W):
        R, t = W[:3, :3], W[:3, 3]
        Xw = X @ R.T + t
        Nw = normalize_rows(N @ np.linalg.inv(R)) if not np.allclose(R, np.eye(3)) else N
        return Xw, Nw, np.clip(np.asarray(field(Xw, Nw), float).reshape(-1), 0.0, 1.0)

    def surface_peak(o, W):
        w = _from_solid(o) if isinstance(o, Solid) else _from_mesh(o)
        if not len(w.tri):
            return 0.0
        wt = world_weights(w.X, w.vertex_normals(), W)[2]
        return float(wt.max()) if len(wt) else 0.0

    leaves = obj.flatten() if isinstance(obj, Group) else [("", obj, np.eye(4))]
    for _, o, _ in leaves:
        if not isinstance(o, (Solid, Mesh)):
            raise GeomError(f"soft() needs Solid/Mesh/Group parts, got {type(o).__name__}")
    peak = max((surface_peak(o, W) for _, o, W in leaves), default=0.0)
    if peak <= 0:
        diag.warn("soft(): the weight is 0 on the whole surface — nothing changed",
                  "check the falloff centre and radius (masks are evaluated in world space)")
        return obj
    gain = 1.0 / peak if normalize else 1.0
    if peak < 0.5 and not normalize:
        diag.warn(f"soft(): the weight peaks at {peak:.2f} on the surface, so the edit delivers only "
                  f"~{peak * 100:.0f} % of the transform (falloff centred inside the volume?)",
                  "normalize=True, a larger radius, or a centre on the surface (surface_anchor / closest_point)")
    stats = []

    def one(o, W):
        f = _world_field(field, W)
        w = _from_solid(o) if isinstance(o, Solid) else _from_mesh(o)
        if not len(w.tri):
            return o
        if detail is not False:
            frac = (detail / max(float(np.linalg.norm(o.bbox.size)), 1e-12)) if detail else 1.0 / 60.0
            det, mx = _defaults(o, detail, max_tris, frac, growth=1.0, extra=4000, add_tris=add_tris)
            w = _refine(w, f, det, mx, sharp_angle, "vary", tol=0.08)
        X = w.X
        R, t = W[:3, :3], W[:3, 3]
        Rinv = np.linalg.inv(R)
        Xw, Nw, wt = world_weights(X, w.vertex_normals(), W)
        if gain != 1.0:
            wt = np.minimum(wt * gain, 1.0)
        if not np.any(wt > 0):
            return o
        Xt = transform(Xw, Nw, wt)
        if verbose:
            stats.append((float(wt.max()), np.linalg.norm(Xt - Xw, axis=1), wt))
        Xn = (Xt - t) @ Rinv.T
        c = w.ctri
        n0 = np.cross(X[c[:, 1]] - X[c[:, 0]], X[c[:, 2]] - X[c[:, 0]])
        n1 = np.cross(Xn[c[:, 1]] - Xn[c[:, 0]], Xn[c[:, 2]] - Xn[c[:, 0]])
        flipped = int(((n0 * n1).sum(1) < 0).sum())
        if flipped:
            diag.warn(f"soft(): {flipped} triangle(s) folded over",
                      "use a wider falloff, a smaller transform, or remesh() first")
        w.X = Xn
        w.props = w.props.copy()
        w.props[:, :3] = Xn[w.canon]
        return _to_solid(w, o, o.tags) if isinstance(o, Solid) else _to_mesh(w, o, o.mats)

    if isinstance(obj, Group):
        out = _map_leaves(obj, lambda o, W, memo: one(o, W))
    elif isinstance(obj, (Solid, Mesh)):
        out = one(obj, np.eye(4))
    else:
        raise GeomError(f"soft() needs a Solid/Mesh/Group, got {type(obj).__name__}")
    if verbose and stats:
        d = np.concatenate([s[1] for s in stats])
        wt = np.concatenate([s[2] for s in stats])
        sel = wt > 0.05
        print(f"[ag3nd soft] surface weight peak {peak:.2f}" + (f" (normalized x{gain:.2f})" if normalize else "")
              + f"; displacement max {d.max() * 1000:.1f} mm, mean {d[sel].mean() * 1000:.1f} mm over "
              f"{sel.mean() * 100:.0f} % of the vertices (weight > 0.05)", file=sys.stderr)
    return out
