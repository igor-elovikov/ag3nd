"""Surface painting driven by masks (ag3nd.masks): hard material regions with clean, curved borders, and soft
vertex-colour tints (grime, sun fade, damp bands, colour breakup).

paint(): the mesh is refined locally where the mask crosses the threshold, then every triangle crossing the
contour is split exactly on it — the border follows the mask, not voxels or triangle edges, and no boolean
slivers appear. tint(): a vertex-colour layer blended over the material colour (kept through booleans, exported
as glTF COLOR_0); refined where the mask varies quickly, so gradients stay smooth on big flat faces.
"""
from __future__ import annotations

import fnmatch

import numpy as np

from . import diag
from ._util import GeomError, normalize_rows
from .masks import Field, as_field

TINT = 8          # Solid vertex-property channels 8..11 = tint r g b weight (0 weight = untinted)
TINT_W = 12


# ---------------------------------------------------------------- working mesh

class _Work:
    """Triangle mesh in two layers: canonical (welded) positions X and property vertices (UV/tint seams).
    tri indexes property vertices; canon maps them to X; tid is a per-triangle region id."""

    def __init__(self, X, props, canon, tri, tid):
        self.X, self.props, self.canon, self.tri, self.tid = X, props, canon, tri, tid

    @property
    def ctri(self):
        return self.canon[self.tri]

    def edges(self):
        c = self.ctri
        a, b = c, np.roll(c, -1, axis=1)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        C = len(self.X)
        uk, inv = np.unique((lo * C + hi).ravel(), return_inverse=True)
        return uk // C, uk % C, inv.reshape(-1, 3)

    def max_edge(self):
        P = self.X[self.ctri]
        return np.max(np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2), axis=1)

    def vertex_normals(self):
        c = self.ctri
        P = self.X[c]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n = np.zeros_like(self.X)
        for k in range(3):
            np.add.at(n, c[:, k], fn)
        return normalize_rows(n)


def _rot(a, r):
    n = len(a)
    return a[np.arange(n)[:, None], (np.arange(3)[None, :] + r[:, None]) % 3]


def _split(w: _Work, esplit: np.ndarray, et: np.ndarray, edges=None) -> _Work:
    """Split the selected unique edges at parameter et (lo -> hi) and re-triangulate conformingly."""
    elo, ehi, eid = edges if edges is not None else w.edges()
    sel = esplit[eid]
    if not sel.any():
        return w
    T, V, C = len(w.tri), len(w.props), len(w.X)
    se = np.nonzero(esplit)[0]
    cnew = np.full(len(esplit), -1, np.int64)
    cnew[se] = C + np.arange(len(se))
    t_ = et[se][:, None]
    Xn = (1 - t_) * w.X[elo[se]] + t_ * w.X[ehi[se]]
    tt, kk = np.nonzero(sel)
    pa = w.tri[tt, kk]
    pb = w.tri[tt, (kk + 1) % 3]
    e = eid[tt, kk]
    tp = np.where(w.canon[pa] == elo[e], et[e], 1 - et[e])
    _, first, pinv = np.unique(np.minimum(pa, pb) * V + np.maximum(pa, pb), return_index=True, return_inverse=True)
    newp = (1 - tp[first])[:, None] * w.props[pa[first]] + tp[first][:, None] * w.props[pb[first]]
    newc = cnew[e[first]]
    newp[:, :3] = Xn[newc - C]
    mid = np.full((T, 3), -1, np.int64)
    mid[tt, kk] = V + pinv.reshape(-1)
    props = np.vstack([w.props, newp])
    canon = np.concatenate([w.canon, newc])
    X = np.vstack([w.X, Xn])
    tri, tid = _retriangulate(w.tri, mid, w.tid, props[:, :3])
    return _Work(X, props, canon, tri, tid)


def _retriangulate(tri, mid, tid, P):
    cnt = (mid >= 0).sum(1)
    out_t, out_i = [tri[cnt == 0]], [tid[cnt == 0]]
    m = cnt == 1
    if m.any():
        r = np.argmax(mid[m] >= 0, axis=1)
        v, mm = _rot(tri[m], r), _rot(mid[m], r)
        out_t += [np.column_stack([v[:, 0], mm[:, 0], v[:, 2]]), np.column_stack([mm[:, 0], v[:, 1], v[:, 2]])]
        out_i += [tid[m]] * 2
    m = cnt == 2
    if m.any():
        r = (np.argmax(mid[m] < 0, axis=1) + 1) % 3
        v, mm = _rot(tri[m], r), _rot(mid[m], r)
        v0, v1, v2, m0, m1 = v[:, 0], v[:, 1], v[:, 2], mm[:, 0], mm[:, 1]
        a = np.linalg.norm(P[v0] - P[m1], axis=1) <= np.linalg.norm(P[m0] - P[v2], axis=1)
        ids = tid[m]
        out_t.append(np.column_stack([m0, v1, m1]))
        out_i.append(ids)
        q1 = np.where(a[:, None], np.column_stack([v0, m0, m1]), np.column_stack([v0, m0, v2]))
        q2 = np.where(a[:, None], np.column_stack([v0, m1, v2]), np.column_stack([m0, m1, v2]))
        out_t += [q1, q2]
        out_i += [ids, ids]
    m = cnt == 3
    if m.any():
        v, mm = tri[m], mid[m]
        v0, v1, v2, m0, m1, m2 = v[:, 0], v[:, 1], v[:, 2], mm[:, 0], mm[:, 1], mm[:, 2]
        out_t += [np.column_stack(x) for x in ((v0, m0, m2), (m0, v1, m1), (m2, m1, v2), (m0, m1, m2))]
        out_i += [tid[m]] * 4
    return np.vstack(out_t).astype(np.int64), np.concatenate(out_i)


# ---------------------------------------------------------------- field evaluation

def _corner_values(w: _Work, field: Field, sharp_angle: float):
    """Field at every triangle corner, with the corner's (crease-aware) normal. (T,3)."""
    from .mesh import corner_normals
    ct = w.ctri
    cn = corner_normals(w.X, ct, sharp_angle).reshape(-1, 3)
    key = np.column_stack([ct.reshape(-1, 1).astype(np.float64), np.round(cn, 3)])
    uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    idx = ct.reshape(-1)[first]
    vals = field(w.X[idx], cn[first])
    return vals[inv.reshape(-1)].reshape(-1, 3)


def _probe_values(w: _Work, field: Field, sel: np.ndarray):
    """Field at edge midpoints and centroids of the selected triangles (T_sel, 4) — catches features smaller
    than a triangle that its corners miss."""
    ct = w.ctri[sel]
    vn = w.vertex_normals()
    P, N = w.X[ct], vn[ct]
    pts = [(P[:, k] + P[:, (k + 1) % 3]) / 2 for k in range(3)] + [P.mean(1)]
    nrm = [normalize_rows(N[:, k] + N[:, (k + 1) % 3]) for k in range(3)] + [normalize_rows(N.sum(1))]
    v = field(np.vstack(pts), np.vstack(nrm))
    return v.reshape(4, -1).T


def _refine(w: _Work, field: Field, detail: float, max_tris: int, sharp_angle: float, mode: str, th: float = 0.5,
            tol: float = 0.2, iters: int = 40, allow=None):
    """Longest-edge bisection of triangles larger than `detail` where the mask crosses th (mode 'iso') or varies by
    more than tol (mode 'vary'). Each round splits only the longest edge of each marked triangle (and the neighbour
    across it), so the cost grows with the border length, not with the area."""
    ids = getattr(w, "_allow_ids", None) if allow is not None else None
    for _ in range(iters):
        P = w.X[w.ctri]
        el = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2)       # (T,3) edge k = (v_k, v_k+1)
        L = el.max(1)
        big = L > detail
        if allow is not None:
            big &= allow
        if not big.any() or len(w.tri) >= max_tris:
            break
        cv = _corner_values(w, field, sharp_angle)
        pv = np.full((len(w.tri), 4), np.nan)
        pv[big] = _probe_values(w, field, big)
        allv = np.concatenate([cv, pv], axis=1)
        lo, hi = np.nanmin(allv, axis=1), np.nanmax(allv, axis=1)
        mark = big & ((lo < th) & (hi > th) if mode == "iso" else (hi - lo) > tol)
        if not mark.any():
            break
        idx = np.nonzero(mark)[0]
        room = max(0, (max_tris - len(w.tri)) // 2)
        if room == 0:
            break
        if len(idx) > room:
            idx = idx[np.argsort(-L[idx])[:room]]
        elo, ehi, eid = w.edges()
        esplit = np.zeros(len(elo), bool)
        esplit[eid[idx, np.argmax(el[idx], axis=1)]] = True
        w = _split(w, esplit, np.full(len(elo), 0.5), (elo, ehi, eid))
        if ids is not None:
            allow = np.isin(w.tid, ids)     # splits keep per-triangle ids
    return w


def _iso_split(w: _Work, field: Field, th: float, sharp_angle: float) -> _Work:
    cv = _corner_values(w, field, sharp_angle) - th
    cv[np.abs(cv) < 1e-12] = 1e-12
    elo, ehi, eid = w.edges()
    ct = w.ctri
    E = len(elo)
    sa, sb = cv, np.roll(cv, -1, axis=1)
    cross = (sa * sb) < 0
    ecross = np.zeros(E, bool)
    np.logical_or.at(ecross, eid[cross], True)
    if not ecross.any():
        return w
    # linear estimate of the crossing per occurrence, in lo -> hi orientation, averaged per edge
    with np.errstate(divide="ignore", invalid="ignore"):
        t_occ = np.where(cross, sa / np.where(cross, sa - sb, 1.0), 0.5)
    a_is_lo = ct == elo[eid]
    t_occ = np.where(a_is_lo, t_occ, 1 - t_occ)
    num = np.bincount(eid[cross], weights=t_occ[cross], minlength=E)
    den = np.bincount(eid[cross], minlength=E)
    t = np.where(den > 0, num / np.maximum(den, 1), 0.5)
    # refine on the true field (regula falsi / bisection on the selected edges)
    idx = np.nonzero(ecross)[0]
    vn = w.vertex_normals()
    A, B = w.X[elo[idx]], w.X[ehi[idx]]
    NA, NB = vn[elo[idx]], vn[ehi[idx]]
    fa = field(A, NA) - th
    fb = field(B, NB) - th
    ok = fa * fb < 0
    t0, t1 = np.zeros(len(idx)), np.ones(len(idx))
    tc = t[idx].copy()
    for _ in range(5):
        P = A + (B - A) * tc[:, None]
        Nn = normalize_rows(NA + (NB - NA) * tc[:, None])
        fc = field(P, Nn) - th
        left = np.sign(fc) == np.sign(fa)
        t0 = np.where(ok & left, tc, t0)
        t1 = np.where(ok & ~left, tc, t1)
        tc = np.where(ok, 0.5 * (t0 + t1), tc)
    t[idx] = np.clip(tc, 0.04, 0.96)
    return _split(w, ecross, t, (elo, ehi, eid))


def _centroid_values(w: _Work, field: Field, sharp_angle: float):
    from .mesh import corner_normals
    ct = w.ctri
    cn = corner_normals(w.X, ct, sharp_angle)
    return field(w.X[ct].mean(1), normalize_rows(cn.sum(1)))


# ---------------------------------------------------------------- Solid / Mesh adapters

def _from_solid(s):
    mg = s.m.to_mesh64()
    vp = np.asarray(mg.vert_properties, np.float64)
    tv = np.asarray(mg.tri_verts, np.int64)
    if vp.shape[1] < TINT_W:
        vp = np.concatenate([vp, np.zeros((len(vp), TINT_W - vp.shape[1]))], axis=1)
    canon = np.arange(len(vp))
    mf = np.asarray(mg.merge_from_vert, np.int64)
    mt = np.asarray(mg.merge_to_vert, np.int64)
    if len(mf):
        canon[mf] = mt
    cu, cinv = np.unique(canon, return_inverse=True)
    ri = np.asarray(mg.run_index, np.int64)
    rid = np.asarray(mg.run_original_id, np.int64)
    tid = np.repeat(rid, np.diff(ri) // 3) if len(rid) else np.zeros(len(tv), np.int64)
    if len(tid) != len(tv):
        tid = np.resize(tid, len(tv))
    return _Work(vp[cu, :3].copy(), vp, cinv.reshape(-1), tv, tid)


def _to_solid(w: _Work, like, tags):
    import manifold3d as m3
    from .solid import Solid
    order = np.argsort(w.tid, kind="stable")
    tri, tid = w.tri[order], w.tid[order]
    uids, counts = np.unique(tid, return_counts=True)
    run_index = np.concatenate([[0], np.cumsum(counts) * 3]).astype(np.uint64)
    used = np.unique(tri)
    remap = np.full(len(w.props), -1, np.int64)
    remap[used] = np.arange(len(used))
    props = w.props[used]
    canon = w.canon[used]
    tri = remap[tri]
    first = np.full(canon.max() + 1 if len(canon) else 0, -1, np.int64)
    order_v = np.arange(len(canon))[::-1]
    first[canon[order_v]] = order_v
    mf = np.nonzero(first[canon] != np.arange(len(canon)))[0]
    mt = first[canon[mf]]
    mesh = m3.Mesh64(np.ascontiguousarray(props), tri.astype(np.uint64), mf.astype(np.uint64), mt.astype(np.uint64),
                     run_index, uids.astype(np.uint32))
    man = m3.Manifold(mesh)
    if man.status() != m3.Error.NoError:
        raise GeomError(f"painting broke the mesh ({man.status().name})",
                        "report this; as a workaround pass a larger detail= or paint before the last boolean")
    out = Solid(man, tags, like.anchors, like.name)
    out.shade = like.shade
    return out


def _from_mesh(m):
    V = len(m.verts)
    props = np.zeros((V, 12))
    props[:, :3] = m.verts
    if m.uv is not None:
        props[:, 3:5] = m.uv
    if m.normals is not None:
        props[:, 5:8] = m.normals
    if getattr(m, "tint", None) is not None:
        props[:, 8:12] = m.tint
    X, canon = np.unique(np.round(m.verts, 9), axis=0, return_inverse=True)
    return _Work(m.verts[np.unique(canon.reshape(-1), return_index=True)[1]], props, canon.reshape(-1),
                 m.tris.copy(), m.tri_mat.copy())


def _to_mesh(w: _Work, like, mats):
    from .mesh import Mesh
    used = np.unique(w.tri)
    remap = np.full(len(w.props), -1, np.int64)
    remap[used] = np.arange(len(used))
    p = w.props[used]
    out = Mesh(p[:, :3], remap[w.tri], uv=p[:, 3:5] if like.uv is not None else None,
               normals=normalize_rows(p[:, 5:8]) if like.normals is not None else None,
               tri_mat=w.tid, mats=mats, anchors=like.anchors, name=like.name,
               tint=p[:, 8:12] if (np.any(p[:, 11] > 0) or getattr(like, "tint", None) is not None) else None)
    out.shade = like.shade
    return out


def _material_names(obj, w):
    """Per-triangle material names (for on= filters)."""
    from .solid import Solid, main_material
    if isinstance(obj, Solid):
        fb = main_material(obj).name
        names = {int(i): (obj.tags[int(i)].material.name if int(i) in obj.tags else fb) for i in np.unique(w.tid)}
    else:
        names = {i: m.name for i, m in enumerate(obj.mats)}
    return np.array([names.get(int(i), "") for i in w.tid], dtype=object)


def _on_mask(obj, w, on):
    if on is None:
        return np.ones(len(w.tri), bool)
    pats = [on] if isinstance(on, str) else list(on)
    names = _material_names(obj, w)
    uniq = {n: any(fnmatch.fnmatch(n, p) for p in pats) for n in set(names)}
    return np.array([uniq[n] for n in names], bool)


def _defaults(obj, detail, max_tris, frac, growth=1.0, extra=3000, add_tris=None):
    """Border detail (m) and triangle budget: by default a paint/tint call may add 100% of the triangles or 3k,
    whichever is larger — pass detail=/max_tris= to trade smoothness for triangles."""
    size = float(np.linalg.norm(obj.bbox.size)) or 1.0
    n = obj.num_tris
    if add_tris is not None:
        max_tris = int(n + max(add_tris, 0))
    elif max_tris and max_tris <= n:
        diag.warn(f"max_tris={max_tris} is the TOTAL triangle cap and this part already has {n}: no refinement",
                  "pass a larger max_tris (total, not added) or detail=False")
    return (detail if detail is not None else size * frac), (max_tris or int(n + max(n * growth, extra)))


def _alias_check(w, f, a, strength, allow, sample: int = 20000) -> float:
    """Fraction of the painted area where the mask varies strongly INSIDE triangles (features smaller than the
    mesh): vertex colours then draw the triangles (sawtooth rings, shards, starbursts)."""
    idx = np.nonzero(allow)[0]
    if len(idx) < 8:
        return 0.0
    if len(idx) > sample:
        idx = np.random.default_rng(0).choice(idx, sample, replace=False)
    pv = np.clip(_probe_values(w, f, idx) * strength, 0, 1)
    ai = a[idx]
    lin = np.column_stack([(ai[:, k] + ai[:, (k + 1) % 3]) / 2 for k in range(3)] + [ai.mean(1)])
    err = np.abs(pv - lin).max(1)
    P = w.X[w.ctri[idx]]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    return float(area[err > 0.35].sum() / max(area.sum(), 1e-18))


def _growth_check(what, n0, n1):
    if n1 - n0 > 20000 and n1 > 3 * n0:
        diag.warn(f"{what} refined the mesh from {n0} to {n1} triangles",
                  "low-frequency masks need no refinement: detail=False, or a coarser detail= / smaller max_tris=")


# ---------------------------------------------------------------- group handling

def _map_leaves(g, fn, M=None):
    from .group import Child, Group
    M = np.eye(4) if M is None else M
    out = Group(g.name, anchors=g.anchors)
    out.allow = list(getattr(g, "allow", []))
    memo = {}
    for c in g.children:
        W = M @ c.matrix
        if isinstance(c.obj, Group):
            out.children.append(Child(c.name, _map_leaves(c.obj, fn, W), c.matrix, c.tint))
        else:
            out.children.append(Child(c.name, fn(c.obj, W, memo), c.matrix, c.tint))
    return out


def _world_field(field: Field, M: np.ndarray) -> Field:
    if np.allclose(M, np.eye(4)):
        return field
    R, t = M[:3, :3], M[:3, 3]
    try:
        NT = np.linalg.inv(R).T
    except np.linalg.LinAlgError:
        NT = R
    return Field(lambda P, N: field(P @ R.T + t, normalize_rows(N @ NT.T)), field.name)


def _apply(obj, field, fn, per_instance):
    from .group import Group
    if not isinstance(obj, Group):
        return fn(obj, field)
    count = {}
    for _, o, _ in obj.flatten():
        base = o._inst[0] if getattr(o, "_inst", None) else o
        count[id(base)] = count.get(id(base), 0) + 1

    def leaf(o, W, memo):
        base = o._inst[0] if getattr(o, "_inst", None) else o
        if not per_instance and count.get(id(base), 0) > 1:
            key = id(base)
            if key not in memo:
                memo[key] = fn(base, field)   # base-local coordinates: instancing kept
            return memo[key].transform(o._inst[1]) if getattr(o, "_inst", None) else memo[key]
        return fn(o, _world_field(field, W))
    big = max(count.values()) if count else 0
    if per_instance and big > 64:
        diag.warn(f"painting {big} instances of one part individually (world-space masks break instancing)",
                  "pass per_instance=False to paint the shared part once in its own coordinates")
    return _map_leaves(obj, leaf)


# ---------------------------------------------------------------- public API

def paint(obj, mask, material, *, threshold: float | None = None, on=None, detail: float | None = None,
          max_tris: int | None = None, sharp_angle: float = 35.0, per_instance: bool = True,
          voxel: float | None = None, clean: bool = True, add_tris: int | None = None):
    """Assign `material` where the mask is above `threshold` (default 0.5) — a hard region with a clean border
    that follows the mask exactly (the mesh is refined locally to `detail` metres along the border,
    default ~1.5% of the object size; a call adds at most +100% or 3k triangles unless add_tris= (added) or
    max_tris= (total) says otherwise;
    a finer detail= gives smoother borders for more triangles).

    mask: a masks.Field (0..1, inside where > threshold), an sdf.SDF (negative inside), a Solid region (inside
    the solid; exact boolean split) or fn(points) -> bool / signed values (negative inside).
    on: only repaint triangles whose current material matches these names/globs ("paint_red*").
    Works on Solid, Mesh and Group (masks in world space; per_instance=False keeps instancing).
    Prefer tint() for gradients (dirt, fade, damp) and paint() for distinct materials (rust, moss, bare metal)."""
    from .material import material as _material
    from .solid import Solid
    mat = _material(material)
    if voxel is not None and detail is None:      # 0.3 API: voxel size of the region mesh ~ border detail
        detail = voxel
    field, th = _region_field(mask, threshold)
    stats = {"painted": 0}

    def one(o, f):
        if isinstance(o, Solid) and isinstance(mask, Solid):
            return _paint_boolean(o, mask, mat, on)
        det, mx = _defaults(o, detail, max_tris, 0.015, growth=1.0, extra=3000, add_tris=add_tris)
        w = _from_solid(o) if isinstance(o, Solid) else _from_mesh(o)
        if len(w.tri) == 0:
            return o
        allow = _on_mask(o, w, on)
        if not allow.any():
            return o
        w._allow_ids = np.unique(w.tid[allow])
        n0 = len(w.tri)
        w = _refine(w, f, det, mx, sharp_angle, "iso", th, allow=None if on is None else allow)
        _growth_check("paint()", n0, len(w.tri))
        w = _iso_split(w, f, th, sharp_angle)
        inside = (_centroid_values(w, f, sharp_angle) > th) & _on_mask(o, w, on)
        if len(w.tri) >= mx:
            diag.warn(f"paint: border refinement hit the triangle budget ({n0} -> {len(w.tri)} tris)",
                      "pass a larger detail= (coarser border) or max_tris=")
        stats["painted"] += int(inside.sum())
        if not inside.any():
            return o
        if isinstance(o, Solid):
            import manifold3d as m3
            from .solid import Tag
            tags = dict(o.tags)
            olds = np.unique(w.tid[inside])
            first = m3.Manifold.reserve_ids(len(olds))
            new_tid = w.tid.copy()
            for k, old in enumerate(olds):
                nid = first + k
                old_tag = o.tags.get(int(old))
                tags[nid] = Tag(mat, old_tag.has_uv if old_tag else False)
                new_tid[inside & (w.tid == old)] = nid
            w.tid = new_tid
            return _to_solid(w, o, tags)
        mats = list(o.mats)
        names = [m.name for m in mats]
        mi = names.index(mat.name) if mat.name in names else len(mats)
        if mi == len(mats):
            mats.append(mat)
        w.tid = np.where(inside, mi, w.tid)
        return _to_mesh(w, o, mats)
    out = _apply(obj, field, one, per_instance)
    if stats["painted"] == 0 and not isinstance(mask, Solid):
        diag.warn(f"paint({mat.name}): the mask selects nothing" + (f" on materials {on!r}" if on else ""),
                  "check it with masks.show(obj, mask) — values above the threshold are painted")
    return out


def _region_field(mask, threshold):
    from . import sdf as _sdf
    from .solid import Solid
    if isinstance(mask, Solid):
        return None, 0.5
    if isinstance(mask, Field):
        return mask, 0.5 if threshold is None else threshold
    if isinstance(mask, _sdf.SDF):
        return Field(lambda P, N: -np.asarray(mask(P), float), "sdf"), 0.0 if threshold is None else threshold
    if callable(mask):
        probe = None
        try:
            probe = np.asarray(mask(np.zeros((2, 3))))
        except Exception:
            pass
        if probe is not None and probe.dtype == bool:
            return Field(lambda P, N: np.asarray(mask(P)).astype(float), "fn"), 0.5
        return Field(lambda P, N: -np.asarray(mask(P), float), "fn(signed)"), 0.0 if threshold is None else threshold
    return as_field(mask), 0.5 if threshold is None else threshold


def _paint_boolean(o, region, mat, on):
    from .solid import intersection, union
    inside = intersection(o, region)
    out = union(o - region, inside.material(mat)).clean()
    out.shade = o.shade
    return out


def tint(obj, mask, color, *, strength: float = 1.0, on=None, detail: float | None = None,
         max_tris: int | None = None, sharp_angle: float = 35.0, per_instance: bool = True,
         add_tris: int | None = None):
    """Blend `color` (sRGB 0..1) over the surface by mask*strength as a vertex-colour layer: dirt and grime in
    occluded places, sun fade on exposed tops, a damp band at the base, soot, value/hue breakup. Layers stack
    (each call composites over the previous ones). The mesh is refined where the mask changes quickly
    (to `detail` m, default ~2% of the size, adding at most +100% or 4k triangles; detail=None on a Group uses each part's size; pass detail=False
    for no refinement; add_tris= the refinement budget per part as ADDED triangles, max_tris= as a total).
    on: limit to materials matching these names/globs.
    Exported as glTF COLOR_0; survives booleans (cut faces take the cutter's colours)."""
    field = as_field(mask)
    col = np.asarray(color, float)[:3]

    def one(o, f):
        from .solid import Solid
        w = _from_solid(o) if isinstance(o, Solid) else _from_mesh(o)
        if len(w.tri) == 0:
            return o
        allow = _on_mask(o, w, on)
        if not allow.any():
            return o
        w._allow_ids = np.unique(w.tid[allow])
        if detail is not False:
            det, mx = _defaults(o, detail, max_tris, 0.02, growth=1.0, extra=4000, add_tris=add_tris)
            n0 = len(w.tri)
            w = _refine(w, f, det, mx, sharp_angle, "vary", tol=0.25, allow=None if on is None else allow)
            _growth_check("tint()", n0, len(w.tri))
        a = np.clip(_corner_values(w, f, sharp_angle) * strength, 0.0, 1.0)
        a[~_on_mask(o, w, on)] = 0.0
        alias.append(_alias_check(w, f, a, strength, _on_mask(o, w, on)))
        _composite(w, a, col)
        if isinstance(o, Solid):
            return _to_solid(w, o, o.tags)
        return _to_mesh(w, o, o.mats)
    alias: list = []
    out = _apply(obj, field, one, per_instance)
    bad = [x for x in alias if x > 0.08]
    if bad:
        diag.warn(f"tint(): the mask changes inside triangles on {len(bad)} part(s) (worst {max(bad) * 100:.0f}% of "
                  "the painted area) — vertex colours will draw the triangles (sawtooth/shards)",
                  "use a smoother/larger mask (features >= 3x the edge length), refine with detail=, or make sharp "
                  "bands geometry / paint() regions")
    return out


def _composite(w: _Work, a: np.ndarray, col: np.ndarray):
    """Per-corner weights a (T,3) -> property vertices split where corners disagree; tint channels composited."""
    flat = w.tri.reshape(-1)
    av = np.round(a.reshape(-1), 4)
    key = np.column_stack([flat.astype(np.float64), av])
    uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    src = uk[:, 0].astype(np.int64)
    props = w.props[src].copy()
    canon = w.canon[src]
    aw = uk[:, 1]
    c_old, w_old = props[:, TINT:TINT + 3], props[:, TINT + 3]
    w_new = 1 - (1 - w_old) * (1 - aw)
    c_new = np.where(w_new[:, None] > 1e-9,
                     (c_old * (w_old * (1 - aw))[:, None] + col[None] * aw[:, None]) / np.maximum(w_new, 1e-9)[:, None],
                     0.0)
    props[:, TINT:TINT + 3] = c_new
    props[:, TINT + 3] = w_new
    w.props, w.canon, w.tri = props, canon, inv.reshape(-1, 3)


def breakup(obj, amount: float = 0.08, *, scale: float | None = None, hue: float = 0.0, seed: int = 0,
            on=None, per_instance: bool = True):
    """Low-contrast colour variation (value +-amount, optional hue shift) at two noise scales — removes the
    flat 'CG plastic' look of single-colour materials (stone blocks, planks, paint, skin)."""
    from .masks import noise
    sc = scale or max(float(np.max(obj.bbox.size)) * 0.15, 1e-3)
    n = noise(sc, seed=seed) * 0.65 + noise(sc * 0.23, seed=seed + 7) * 0.35
    dark = (0.5 - n).remap(0.0, 0.25, 0.0, 1.0)
    light = (n - 0.5).remap(0.0, 0.25, 0.0, 1.0)
    out = tint(obj, dark, (0.0, 0.0, 0.0), strength=amount * 2, on=on, detail=False, per_instance=per_instance)
    warm = np.clip(np.array([1.0, 1.0 - hue, 1.0 - 2 * hue]), 0, 1) if hue else np.ones(3)
    return tint(out, light, warm, strength=amount * 2, on=on, detail=False, per_instance=per_instance)
