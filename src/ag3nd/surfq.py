"""Vectorized surface queries: batched rays, closest points, surface sampling, surface anchors.

All accept Solid, Mesh or Group (world space) and cache the triangle soup per object.
"""
from __future__ import annotations

import weakref

import numpy as np

from ._util import GeomError, normalize_rows, unit, vec3
from .base import Anchor
from .group import Group
from .mesh import Mesh
from .solid import Solid

_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class _Soup:
    def __init__(self, obj):
        parts = []
        if isinstance(obj, Group):
            parts = [(p, o) for p, o in obj.leaves()]
        elif isinstance(obj, (Solid, Mesh)):
            parts = [(obj.name, obj)]
        else:
            raise GeomError(f"surface query needs a Solid/Mesh/Group, got {type(obj).__name__}")
        V, T, N, P = [], [], [], []
        names = []
        off = 0
        for i, (nm, o) in enumerate(parts):
            m = o.to_mesh(180.0) if isinstance(o, Solid) else o  # 180 = fully smooth vertex normals
            if len(m.tris) == 0:
                continue
            n = m.normals if (m.normals is not None and isinstance(o, Solid)) else m.vertex_normals()
            V.append(m.verts)
            T.append(m.tris + off)
            N.append(n)
            P.append(np.full(len(m.tris), i))
            names.append(nm)
            off += len(m.verts)
        if not V:
            raise GeomError("surface query on empty geometry")
        self.v = np.vstack(V)
        self.t = np.vstack(T)
        self.vn = normalize_rows(np.vstack(N))
        self.part = np.concatenate(P)
        self.names = [nm for nm, _ in parts]
        a, b, c = self.v[self.t[:, 0]], self.v[self.t[:, 1]], self.v[self.t[:, 2]]
        self.a, self.e1, self.e2 = a, b - a, c - a
        fn = np.cross(self.e1, self.e2)
        self.area = 0.5 * np.linalg.norm(fn, axis=1)
        self.fn = normalize_rows(fn)
        self.cent = (a + b + c) / 3
        self._tree = None

    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.cent)
        return self._tree

    def smooth_normal(self, tri: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        tv = self.t[tri]
        n = (1 - u - v)[:, None] * self.vn[tv[:, 0]] + u[:, None] * self.vn[tv[:, 1]] + v[:, None] * self.vn[tv[:, 2]]
        n = normalize_rows(n)
        flip = np.einsum("ij,ij->i", n, self.fn[tri]) < 0
        n[flip] = -n[flip]
        return n


def soup(obj) -> _Soup:
    s = _CACHE.get(obj)
    if s is None:
        s = _Soup(obj)
        try:
            _CACHE[obj] = s
        except TypeError:
            pass
    return s


def rays(obj, origins, directions, *, max_dist: float = 1e3, first_only: bool = True):
    """Batched ray casting. origins/directions: (N,3) (or one 3-vector broadcast).
    first_only=True -> dict of arrays: hit (N,) bool, dist, point (N,3), normal (N,3, smooth), part (N,) names.
    first_only=False -> list (per ray) of hit lists [(dist, point, normal, part)], nearest first."""
    S = soup(obj)
    O = np.atleast_2d(np.asarray(origins, float))
    D = np.atleast_2d(np.asarray(directions, float))
    if len(O) == 1 and len(D) > 1:
        O = np.repeat(O, len(D), 0)
    if len(D) == 1 and len(O) > 1:
        D = np.repeat(D, len(O), 0)
    D = normalize_rows(D)
    N = len(O)
    T = len(S.t)
    chunk = max(1, int(3_000_000 // max(T, 1)))
    best_t = np.full(N, np.inf)
    best_i = np.full(N, -1)
    best_u = np.zeros(N)
    best_v = np.zeros(N)
    allhits = [[] for _ in range(N)] if not first_only else None
    for s0 in range(0, N, chunk):
        o = O[s0:s0 + chunk, None, :]
        d = D[s0:s0 + chunk, None, :]
        p = np.cross(d, S.e2[None])
        det = np.einsum("rtk,tk->rt", p, S.e1)
        ok = np.abs(det) > 1e-18
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - S.a[None]
        u = np.einsum("rtk,rtk->rt", tv, p) * inv
        q = np.cross(tv, S.e1[None])
        v = np.einsum("rtk,rk->rt", q, d[:, 0, :]) * inv
        t = np.einsum("tk,rtk->rt", S.e2, q) * inv
        hit = ok & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12) & (t > 1e-12) & (t <= max_dist)
        tt = np.where(hit, t, np.inf)
        j = np.argmin(tt, axis=1)
        r = np.arange(len(j))
        tbest = tt[r, j]
        sl = slice(s0, s0 + len(j))
        best_t[sl] = tbest
        best_i[sl] = np.where(np.isfinite(tbest), j, -1)
        best_u[sl] = u[r, j]
        best_v[sl] = v[r, j]
        if not first_only:
            for ri, ti in zip(*np.nonzero(hit)):
                allhits[s0 + ri].append((float(t[ri, ti]), int(ti), float(u[ri, ti]), float(v[ri, ti])))
    if first_only:
        hit = best_i >= 0
        pts = O + D * np.where(hit, best_t, 0)[:, None]
        nrm = np.zeros((N, 3))
        if hit.any():
            nrm[hit] = S.smooth_normal(best_i[hit], best_u[hit], best_v[hit])
        part = np.array([S.names[S.part[i]] if i >= 0 else None for i in best_i], dtype=object)
        return {"hit": hit, "dist": np.where(hit, best_t, np.nan), "point": pts, "normal": nrm, "part": part,
                "tri": best_i}
    out = []
    for ri, hl in enumerate(allhits):
        hl.sort()
        res = []
        for tt_, ti, uu, vv in hl:
            pt = O[ri] + D[ri] * tt_
            nm = S.smooth_normal(np.array([ti]), np.array([uu]), np.array([vv]))[0]
            name = S.names[S.part[ti]]
            if res and abs(res[-1][0] - tt_) <= 1e-9 and res[-1][3] == name:
                continue
            res.append((tt_, pt, nm, name))
        out.append(res)
    return out


def _closest_on_tris(p, a, b, c):
    """Closest points on triangles (vectorized Ericson). p, a, b, c: (M,3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
    v = vb / denom
    w = vc / denom
    res = a + ab * v[:, None] + ac * w[:, None]
    # regions
    m = (d1 <= 0) & (d2 <= 0)
    res[m] = a[m]
    m2 = (d3 >= 0) & (d4 <= d3)
    res[m2] = b[m2]
    m3_ = (d6 >= 0) & (d5 <= d6)
    res[m3_] = c[m3_]
    mab = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~m & ~m2
    t = d1 / np.where(np.abs(d1 - d3) < 1e-300, 1e-300, d1 - d3)
    res[mab] = (a + ab * t[:, None])[mab]
    mac = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~m & ~m3_
    t = d2 / np.where(np.abs(d2 - d6) < 1e-300, 1e-300, d2 - d6)
    res[mac] = (a + ac * t[:, None])[mac]
    mbc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~m2 & ~m3_
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-300, 1e-300, (d4 - d3) + (d5 - d6))
    res[mbc] = (b + (c - b) * t[:, None])[mbc]
    return res


def closest_point(obj, points, *, k: int = 24):
    """Closest surface points for (N,3) query points. Returns dict: point (N,3), normal (N,3, face), dist (N,),
    part (N,) names. A centroid kd-tree proposes k candidates among ordinary triangles; long/large triangles (whose
    centroids can be far from their closest point — spars, ropes, big flat faces) are always tested exactly."""
    S = soup(obj)
    P = np.atleast_2d(np.asarray(points, float))
    tri_v = S.v[S.t]
    rad = np.linalg.norm(tri_v - S.cent[:, None, :], axis=2).max(1)        # bounding radius around each centroid
    big = rad > 4.0 * max(float(np.median(rad)), 1e-12)
    big_idx = np.nonzero(big)[0]
    small_idx = np.nonzero(~big)[0]
    best_d = np.full(len(P), np.inf)
    best_t = np.zeros(len(P), np.int64)
    best_p = np.zeros((len(P), 3))

    def test(pi, ti):
        if not len(pi):
            return
        tv = S.t[ti]
        cpt = _closest_on_tris(P[pi], S.v[tv[:, 0]], S.v[tv[:, 1]], S.v[tv[:, 2]])
        d = np.linalg.norm(cpt - P[pi], axis=1)
        order = np.lexsort((d, pi))                       # per point: the smallest distance first
        pi, ti, d, cpt = pi[order], ti[order], d[order], cpt[order]
        first = np.r_[True, pi[1:] != pi[:-1]]
        pi, ti, d, cpt = pi[first], ti[first], d[first], cpt[first]
        upd = d < best_d[pi]
        best_d[pi[upd]], best_t[pi[upd]], best_p[pi[upd]] = d[upd], ti[upd], cpt[upd]

    if len(small_idx):
        from scipy.spatial import cKDTree
        tree = cKDTree(S.cent[small_idx]) if len(big_idx) else S.tree()
        kk = min(k, len(small_idx))
        _, idx = tree.query(P, k=kk)
        idx = np.asarray(idx).reshape(len(P), kk)
        ti = small_idx[idx] if len(big_idx) else idx
        test(np.repeat(np.arange(len(P)), kk), ti.reshape(-1))
    if len(big_idx) and len(big_idx) * len(P) <= 5_000_000:
        chunk = max(1, int(2_000_000 // max(len(big_idx), 1)))
        for s in range(0, len(P), chunk):
            pi = np.arange(s, min(len(P), s + chunk))
            test(np.repeat(pi, len(big_idx)), np.tile(big_idx, len(pi)))
    elif len(big_idx):
        # many large triangles: index points sampled ACROSS each of them (not only the centroid)
        from scipy.spatial import cKDTree
        med = max(float(np.median(rad)), 1e-12)
        n = np.clip(np.ceil(rad[big_idx] / (2 * med)), 2, 8).astype(int)
        own, pts = [], []
        for m in np.unique(n):
            sel = big_idx[n == m]
            g = np.linspace(0, 1, m + 1)
            uu, vv = np.meshgrid(g, g)
            ok = uu + vv <= 1
            uu, vv = uu[ok], vv[ok]
            A, B, C = tri_v[sel, 0], tri_v[sel, 1], tri_v[sel, 2]
            q = A[:, None] + (B - A)[:, None] * uu[None, :, None] + (C - A)[:, None] * vv[None, :, None]
            pts.append(q.reshape(-1, 3))
            own.append(np.repeat(sel, len(uu)))
        own = np.concatenate(own)
        _, j = cKDTree(np.vstack(pts)).query(P, k=min(16, len(own)))
        j = np.asarray(j).reshape(len(P), -1)
        test(np.repeat(np.arange(len(P)), j.shape[1]), own[j].reshape(-1))
    return {"point": best_p, "normal": S.fn[best_t], "dist": best_d,
            "part": np.array([S.names[S.part[i]] for i in best_t], dtype=object), "tri": best_t}


def surface_sample(obj, n: int, *, seed: int = 0):
    """n random points on the surface, area-weighted. Returns (points (n,3), smooth normals (n,3))."""
    S = soup(obj)
    rng = np.random.default_rng(seed)
    p = S.area / S.area.sum()
    tri = rng.choice(len(S.t), size=n, p=p)
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = S.a[tri] + S.e1[tri] * u[:, None] + S.e2[tri] * v[:, None]
    return pts, S.smooth_normal(tri, u, v)


def surface_anchor(obj, point=None, direction=None, *, face: str | None = None, u: float = 0.0, v: float = 0.0,
                   up=None) -> Anchor:
    """Anchor ON the real surface (curved hulls, after raised features), normal = smooth surface normal.

    surface_anchor(body, face="left", u=0.1, v=0.02)   # ray from outside the bbox face at (u, v), inward
    surface_anchor(body, (0, -1, 0.3), "+y")           # ray from a point along a direction
    up defaults to the face's up (face form) or world +Z projected. Use with pocket/emboss/place_on.
    """
    if face is not None:
        fa = obj.anchor(face)
        bb = obj.bbox
        start = fa.at(u, v, float(np.max(bb.size)) * 0.5 + 1e-3)
        o, d = start.pos, -fa.normal
        up0 = fa.up if up is None else vec3(up)
    else:
        if point is None or direction is None:
            raise GeomError("surface_anchor needs face= (+u, v) or point= and direction=")
        o, d = vec3(point), unit(direction)
        up0 = up
    r = rays(obj, o[None], d[None])
    if not r["hit"][0]:
        raise GeomError("surface_anchor: the ray missed the object", "check u/v (face coords) or the point/direction")
    return Anchor.make(r["point"][0], r["normal"][0], up0)
