"""Damage, wear and imperfection — irregular, physically motivated, never uniform.

    stone = chip_edges(block, density=6, size=(0.004, 0.04), seed=3)       # chipped corners/edges, power-law sizes
    stone = wear_edges(stone, 0.004, seed=3)                               # softened, eroded convex edges
    plank = irregular(plank, 0.003, scale=0.4, seed=7)                     # nothing man-made is perfectly straight
    wall  = crack(wall, start=(0.2, -0.1, 1.4), direction=(1, 0, -0.4), length=0.6, width=0.006, depth=0.02)
    pot   = dent(pot, center=(0.1, 0, 0.12), radius=0.03, depth=0.004)
    shell = Solid.paint(...) / paint(obj, region, "moss")                  # material regions (moss, rust, dirt)
    mats  = jitter_transforms(mats, pos=0.002, rot=1.5, seed=1)            # bricks/planks/tiles laid by hand

Rules of thumb (see `ag3nd guide damage`): damage concentrates where the object is exposed (convex edges,
corners, top surfaces, contact/impact points), sizes follow power laws (many tiny, few big), events cluster
(one impact -> one big chip + collateral small ones), and nothing repeats exactly.
"""
from __future__ import annotations

import math

import manifold3d as m3
import numpy as np

from . import rand
from ._util import GeomError, normalize_rows, unit, vec3
from .solid import Solid, main_material, union


# ---------------------------------------------------------------- edge analysis

def sharp_edges(solid: Solid, *, min_angle: float = 30.0, convex_only: bool = True):
    """Sharp edges of a solid: dict(a (E,3), b (E,3), length (E,), bisector (E,3) outward, angle (E,) deg,
    convex (E,) bool, corner (V,3) points where >= 3 sharp edges meet)."""
    mg = solid.m.to_mesh64()
    vp = np.asarray(mg.vert_properties)[:, :3]
    tv = np.asarray(mg.tri_verts, np.int64)
    canon = np.arange(len(vp))
    mf, mt = np.asarray(mg.merge_from_vert, np.int64), np.asarray(mg.merge_to_vert, np.int64)
    if len(mf):
        canon[mf] = mt
    t = canon[tv]
    v = vp
    fn = normalize_rows(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]))
    cen = v[t].mean(1)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    f = np.tile(np.arange(len(t)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs = key[order], f[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    i = np.nonzero(same)[0]
    ea, f1, f2 = ks[i], fs[i], fs[i + 1]
    cosang = np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1, 1)
    ang = np.degrees(np.arccos(cosang))
    convex = np.einsum("ij,ij->i", cen[f2] - cen[f1], fn[f1]) < 0
    sel = ang >= min_angle
    if convex_only:
        sel &= convex
    ea, f1, f2, ang, convex = ea[sel], f1[sel], f2[sel], ang[sel], convex[sel]
    a, b = v[ea[:, 0]], v[ea[:, 1]]
    bis = normalize_rows(fn[f1] + fn[f2])
    # corners: vertices touched by >= 3 sharp edges
    vid, cnt = np.unique(ea.reshape(-1), return_counts=True)
    corners = v[vid[cnt >= 3]]
    return {"a": a, "b": b, "length": np.linalg.norm(b - a, axis=1), "bisector": bis, "angle": ang,
            "convex": convex, "corner": corners}


def _irregular_blob(rng, center, axes, n: int = 9):
    """Convex chip cutter: random points in a squashed, oriented ellipsoid (+ a few on its surface)."""
    u = rng.normal(0, 1, (n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = rng.random(n) ** (1 / 3) * 0.6 + 0.4
    local = u * r[:, None]
    pts = center + local @ axes
    return m3.Manifold.hull_points(np.ascontiguousarray(pts))


# ---------------------------------------------------------------- chips

def chip_edges(solid: Solid, *, density: float = 4.0, count: int | None = None, size=(0.003, 0.03),
               alpha: float = 2.2, clustering: float = 0.6, corner_bias: float = 3.0, depth: float = 0.7,
               min_angle: float = 35.0, seed: int = 0, material=None, max_chips: int = 400) -> Solid:
    """Knock irregular chips out of convex edges and corners.

    density: chips per metre of sharp edge (or exact `count`). size=(min, max) chip radius in metres, drawn from a
    power law (alpha ~2-2.5: many tiny chips, a few big bites). clustering 0..1: fraction of chips that gather
    around 'impact' sites instead of being spread along edges. corner_bias: corners are this many times more
    likely to be hit than an edge point. depth: chip depth relative to its size (0.4 shallow flake .. 1 deep bite).
    material: colour of the fresh broken surface (default: the solid's own material; try a lighter tint).
    """
    rng = np.random.default_rng(seed)
    E = sharp_edges(solid, min_angle=min_angle)
    if len(E["a"]) == 0:
        return solid
    L = E["length"]
    total = float(L.sum())
    n = count if count is not None else int(round(density * total))
    n = int(min(max(n, 0), max_chips))
    if n == 0:
        return solid
    # edge sampling: impact sites (Poisson along the edges) + clustered collateral chips + corner hits
    cum = np.concatenate([[0], np.cumsum(L)])

    def at_s(s):
        k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(L) - 1)
        tt = (s - cum[k]) / np.maximum(L[k], 1e-12)
        return E["a"][k] + (E["b"][k] - E["a"][k]) * tt[:, None], E["bisector"][k], \
            normalize_rows(E["b"][k] - E["a"][k])

    n_corner = 0
    if len(E["corner"]) and corner_bias > 0:
        w_corner = corner_bias * len(E["corner"]) * (total / max(len(L), 1)) * 0.2
        n_corner = int(round(n * w_corner / (w_corner + total)))
    n_cl = int(round((n - n_corner) * clustering))
    n_sp = n - n_corner - n_cl
    sites = rng.random(max(1, n_cl // 4 + 1)) * total
    s_cl = (sites[rng.integers(len(sites), size=n_cl)] + rng.normal(0, 1, n_cl) * 0.04 * total) % total
    # spread chips: gamma-distributed gaps (overdispersed: stretches without chips, little runs of them)
    s_sp = rand.gaps_along(total, total / max(n_sp, 1), cv=0.9, seed=seed + 5, start=float(rng.random()) * total / max(n_sp, 1))[:n_sp]
    s_all = np.concatenate([s_cl, s_sp])
    P, B, T = at_s(s_all)
    if n_corner:
        ci = rng.integers(len(E["corner"]), size=n_corner)
        Pc = E["corner"][ci]
        cen = solid.bbox.center
        Bc = normalize_rows(Pc - cen)
        Tc = normalize_rows(np.cross(Bc, rng.normal(0, 1, (n_corner, 3))))
        P, B, T = np.vstack([P, Pc]), np.vstack([B, Bc]), np.vstack([T, Tc])
    sizes = rand.power_law(len(P), size[0], size[1], alpha, seed=seed + 1)
    cutters = []
    for i in range(len(P)):
        s = sizes[i]
        t_ = T[i]
        b_ = B[i]
        nrm = normalize_rows(np.cross(t_, b_)[None])[0]
        # oriented ellipsoid: long along the edge, deep into the bisector, flat across
        ax = np.vstack([t_ * s * float(rand.lognormal(1, 1.25, 0.25, seed=seed * 7919 + i)[0]),
                        b_ * s * depth * (0.7 + 0.6 * rng.random()),
                        nrm * s * (0.6 + 0.5 * rng.random())])
        c = P[i] + b_ * s * depth * 0.35 + rng.normal(0, 0.15 * s, 3)
        cutters.append(_irregular_blob(rng, c, ax, n=8 + int(rng.integers(0, 5))))
    mat = material if material is not None else main_material(solid)
    cut = Solid.from_manifold(m3.Manifold.batch_boolean(cutters, m3.OpType.Add), mat)
    out = solid - cut
    out.shade = solid.shade if solid.shade is not None else 25.0  # crisp chip facets, no smudged flats
    return out


# ---------------------------------------------------------------- vertex-level wear / irregularity

def _vertex_convexity(p, tri):
    from scipy.sparse import coo_matrix
    V = len(p)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(V, V)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    mean = (A @ p) / np.maximum(deg, 1)[:, None]
    return p - mean


def wear_edges(obj: Solid, amount: float, *, seed: int = 0, freq: float | None = None, refine: float | None = None):
    """Erode convex edges/corners inward by up to `amount` (m), modulated by noise so wear is patchy, not even.
    Needs vertices along the edges: pass refine=edge_length (e.g. amount) for coarse inputs."""
    from . import noise as nz
    from .deform import _solid_vertex_op
    s = obj.refine_to_length(refine) if refine else obj
    f = freq or 1.0 / max(amount * 25, 1e-6)

    def op(p, n, tri):
        d = _vertex_convexity(p, tri)
        conv = np.einsum("ij,ij->i", d, n)  # > 0 on convex features
        scale = np.percentile(np.abs(conv[conv > 0]), 90) if np.any(conv > 0) else 1.0
        w = np.clip(conv / max(scale, 1e-12), 0, 1)
        pat = 0.5 + 0.5 * nz.fbm(p * f, octaves=3, seed=seed)
        return p - n * (amount * w * np.clip(pat * 1.4 - 0.2, 0, 1))[:, None]
    return _solid_vertex_op(s, op)


def irregular(obj, amount: float, *, scale: float = 0.5, seed: int = 0, refine: float | None = None, axes=(1, 1, 1)):
    """Low-frequency warp so nothing is mathematically perfect: bowed planks, wavy walls, lumpy stones.
    amount: max displacement (m); scale: wavelength (m); axes: per-axis weights (e.g. (0, 0, 1) = sag only).
    Coarse inputs: refine=edge_length first (deformers move existing vertices)."""
    from . import noise as nz
    from .deform import warp
    o = obj.refine_to_length(refine) if (refine and isinstance(obj, Solid)) else obj
    w = np.asarray(axes, float)

    def f(p):
        q = p / scale
        d = np.column_stack([nz.fbm(q + 11.3, octaves=2, seed=seed), nz.fbm(q + 37.1, octaves=2, seed=seed + 1),
                             nz.fbm(q + 71.9, octaves=2, seed=seed + 2)])
        return p + d * amount * w
    return warp(o, f)


def dent(obj: Solid, center, radius: float, depth: float, *, seed: int = 0, roughness: float = 0.25,
         normal=None):
    """Push a smooth dent (impact) of `depth` into the surface around `center` (falloff over `radius`).
    normal= the outward direction of the hit face (needed on thin sheets, where both skins' normals cancel;
    default: averaged normals around the centre). Sheets move as a whole (both skins together).
    The surface needs vertices inside the dent: refine_to_length(radius / 5) first if it is coarse."""
    from . import noise as nz
    from .deform import _solid_vertex_op
    c = vec3(center)

    def op(p, n, tri):
        d = np.linalg.norm(p - c, axis=1)
        w = np.clip(1 - (d / radius) ** 2, 0, 1) ** 2
        if not np.any(w > 0):
            from . import diag
            diag.warn("dent: no vertices inside the dent radius", "refine_to_length(radius / 5) first, or move center")
        if normal is not None:
            nm = normalize_rows(np.asarray(normal, float)[None])[0]
        else:
            nm = normalize_rows((n * w[:, None]).sum(0)[None])[0] if np.any(w > 0) else np.array([0, 0, 1.0])
            if np.linalg.norm((n * w[:, None]).sum(0)) < 0.2 * max(w.sum(), 1e-12):
                from . import diag
                diag.warn("dent: the surface normals around the centre cancel (thin sheet?)", "pass normal=(nx, ny, nz)")
        jit = 1 + roughness * nz.perlin(p / max(radius * 0.4, 1e-9), seed=seed)
        return p - nm[None] * (depth * w * jit)[:, None]
    return _solid_vertex_op(obj, op)


# ---------------------------------------------------------------- cracks

def crack(obj: Solid, *, start, direction, length: float, width: float = 0.004, depth: float = 0.015,
          jagged: float = 0.35, steps: int | None = None, branches: int = 2, seed: int = 0, material=None) -> Solid:
    """Cut a jagged, tapering crack that follows the surface from `start` along `direction`.
    jagged: random turning per step (radians-ish). branches: smaller side cracks. material: crack interior colour."""
    from .ops import sweep
    from .curves import polyline
    from .shape2d import polygon
    from .surfq import closest_point
    rng = np.random.default_rng(seed)

    def path(p0, d0, L, w0, k):
        n_st = steps or max(6, int(L / max(w0 * 2.5, 1e-4)))
        step = L / n_st
        pts = [vec3(p0)]
        d = unit(d0)
        for i in range(n_st):
            cp = closest_point(obj, pts[-1][None])
            nrm = cp["normal"][0]
            d = d - np.dot(d, nrm) * nrm
            d /= max(np.linalg.norm(d), 1e-12)
            ang = rng.normal(0, jagged)
            d = d * math.cos(ang) + np.cross(nrm, d) * math.sin(ang)
            nxt = pts[-1] + d * step * (0.7 + 0.6 * rng.random())
            nxt = closest_point(obj, nxt[None])["point"][0]
            pts.append(nxt)
        return np.array(pts), nrm

    cutters = []

    def make(p0, d0, L, w0, dep, k):
        pts, nrm = path(p0, d0, L, w0, k)
        if len(pts) < 3:
            return
        lift = w0 * 0.6
        prof = polygon([(-w0 / 2, lift), (w0 / 2, lift), (0, -dep)])
        pl = polyline(pts + nrm * 0.0)
        try:
            cut = sweep(prof, pl, up=nrm, mode="up", scale=[(0, 1.0), (0.7, 0.75), (1, 0.08)], check=False)
            cutters.append(cut)
        except GeomError:
            pass
        return pts

    main = make(start, direction, length, width, depth, 0)
    if main is not None:
        for b in range(branches):
            i = int(rng.integers(1, len(main) - 1))
            tang = unit(main[min(i + 1, len(main) - 1)] - main[i - 1])
            side = np.cross(tang, closest_point(obj, main[i][None])["normal"][0])
            dd = tang + side * rng.choice([-1, 1]) * (0.8 + 0.6 * rng.random())
            make(main[i], dd, length * (0.2 + 0.25 * rng.random()), width * 0.55, depth * 0.6, b + 1)
    if not cutters:
        return obj
    mat = material if material is not None else main_material(obj)
    return obj - union(cutters).material(mat)


# ---------------------------------------------------------------- material regions

def paint(obj, region, material, *, voxel: float | None = None, clean: bool = True, **kw):
    """Moved to ag3nd.paint (surfpaint.paint): exact mask-contour borders, no voxels. Kept for old code;
    voxel= maps to detail=."""
    from .surfpaint import paint as _paint
    if voxel is not None and "detail" not in kw:
        kw["detail"] = voxel
    return _paint(obj, region, material, **kw)


# ---------------------------------------------------------------- transform jitter

def jitter_transforms(mats, *, pos: float = 0.0, rot: float = 0.0, scale: float = 0.0, seed: int = 0) -> list:
    """Hand-made imperfection for repeated parts (bricks, planks, tiles, rivets, books): Gaussian offsets
    (pos m), small rotations (rot deg about a random axis) and scale noise (relative) — applied in each
    instance's local frame."""
    from . import xf
    rng = np.random.default_rng(seed)
    out = []
    for m in mats:
        j = np.eye(4)
        if rot:
            ax = rng.normal(0, 1, 3)
            j = xf.rotate(axis=ax, angle=float(rng.normal(0, rot))) @ j
        if scale:
            j = xf.scale(float(np.exp(rng.normal(0, scale)))) @ j
        if pos:
            j = xf.move(*(rng.normal(0, pos, 3))) @ j
        out.append(np.asarray(m) @ j)
    return out
