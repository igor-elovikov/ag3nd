"""Isotropic remeshing: even, near-equilateral triangles of a chosen edge length on the same surface — the base for
sculpt-style edits (soft(), brushes), clean shading on SDF/loft/boolean results and even paint resolution.

    s = remesh(sdf_blob.mesh(voxel=0.004), edge=0.006)       # lumpy marching-cubes mesh -> even triangles
    s = remesh(lofted_hull, tris=20000)                       # same surface, 20k well-shaped triangles

Botsch & Kobbelt style iterations: split long edges, collapse short ones, flip edges toward valence 6, relax
tangentially, project back onto the original surface. Sharp edges (feature_angle), open boundaries and material
borders are feature lines: their vertices stay on the original crease. Tint layers and materials are transferred;
UVs are regenerated (box) when the input had them.
"""
from __future__ import annotations

import math

import numpy as np

from ._util import GeomError, normalize_rows


# ---------------------------------------------------------------- projection onto the original surface

class _TriProjector:
    """Closest points on a fixed triangle soup (exact for large triangles, kd-tree candidates otherwise)."""

    def __init__(self, V, F):
        from scipy.spatial import cKDTree
        self.V, self.F = V, F
        T = V[F]
        self.cent = T.mean(1)
        rad = np.linalg.norm(T - self.cent[:, None], axis=2).max(1)
        self.big = np.nonzero(rad > 4.0 * max(float(np.median(rad)), 1e-12))[0]
        self.small = np.nonzero(rad <= 4.0 * max(float(np.median(rad)), 1e-12))[0]
        self.tree = cKDTree(self.cent[self.small]) if len(self.small) else None

    def project(self, P, k: int = 12):
        from .surfq import _closest_on_tris
        n = len(P)
        best_d = np.full(n, np.inf)
        best_q = P.copy()
        best_t = np.zeros(n, np.int64)

        def test(pi, ti):
            if not len(pi):
                return
            tv = self.F[ti]
            q = _closest_on_tris(P[pi], self.V[tv[:, 0]], self.V[tv[:, 1]], self.V[tv[:, 2]])
            d = np.linalg.norm(q - P[pi], axis=1)
            o = np.lexsort((d, pi))
            pi, ti, d, q = pi[o], ti[o], d[o], q[o]
            f = np.r_[True, pi[1:] != pi[:-1]]
            pi, ti, d, q = pi[f], ti[f], d[f], q[f]
            u = d < best_d[pi]
            best_d[pi[u]], best_t[pi[u]], best_q[pi[u]] = d[u], ti[u], q[u]

        if self.tree is not None:
            kk = min(k, len(self.small))
            _, idx = self.tree.query(P, k=kk)
            idx = np.asarray(idx).reshape(n, kk)
            test(np.repeat(np.arange(n), kk), self.small[idx].reshape(-1))
        if len(self.big):
            chunk = max(1, int(2_000_000 // len(self.big)))
            for s in range(0, n, chunk):
                pi = np.arange(s, min(n, s + chunk))
                test(np.repeat(pi, len(self.big)), np.tile(self.big, len(pi)))
        return best_q, best_t


class _SegProjector:
    """Closest points on a set of feature segments."""

    def __init__(self, A, B, spacing):
        from scipy.spatial import cKDTree
        self.A, self.B = A, B
        L = np.linalg.norm(B - A, axis=1)
        n = np.maximum(np.ceil(L / max(spacing, 1e-12)).astype(int), 1)
        own = np.repeat(np.arange(len(A)), n + 1)
        t = np.concatenate([np.linspace(0, 1, m + 1) for m in n])
        pts = A[own] + (B - A)[own] * t[:, None]
        self.own = own
        self.tree = cKDTree(pts)

    def project(self, P, k: int = 6):
        if not len(P):
            return P.copy(), np.zeros(0)
        kk = min(k, len(self.own))
        _, j = self.tree.query(P, k=kk)
        j = np.asarray(j).reshape(len(P), kk)
        seg = self.own[j]                                    # (n, kk)
        A, B = self.A[seg], self.B[seg]
        e = B - A
        t = np.clip(((P[:, None] - A) * e).sum(2) / np.maximum((e * e).sum(2), 1e-30), 0, 1)
        Q = A + e * t[..., None]
        d = np.linalg.norm(Q - P[:, None], axis=2)
        b = np.argmin(d, axis=1)
        r = np.arange(len(P))
        return Q[r, b], d[r, b]


# ---------------------------------------------------------------- topology helpers

def _edges(F):
    """Unique undirected edges (E,2) and for every face its 3 edge ids (F,3): edge k = (v_k, v_k+1)."""
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
    nv = int(F.max()) + 1 if len(F) else 1
    key = np.minimum(e[:, 0], e[:, 1]) * nv + np.maximum(e[:, 0], e[:, 1])
    uk, inv = np.unique(key, return_inverse=True)          # 1-D keys: much faster than unique(axis=0)
    return np.column_stack([uk // nv, uk % nv]), inv.reshape(-1, 3)


def _vertex_faces(F, nv):
    """CSR of faces around each vertex."""
    order = np.argsort(F.reshape(-1), kind="stable")
    counts = np.bincount(F.reshape(-1), minlength=nv)
    ptr = np.concatenate([[0], np.cumsum(counts)])
    return ptr, order // 3


def _face_normals(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


def _compact(V, F, tid, extra=None):
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    out = [V[used], remap[F], tid]
    if extra is not None:
        out.append(extra[used])
    return out


# ---------------------------------------------------------------- operations

def _split_long(V, F, tid, hi, hfun=None):
    """Red-green split of every edge longer than hi (repeated until none); hfun(points) -> per-vertex target edge
    length makes the threshold 4/3 of the edge's mean target (adaptive density)."""
    for _ in range(16):
        E, fe = _edges(F)
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        if hfun is not None:
            hv = hfun(V)
            mark = L > (4.0 / 3.0) * 0.5 * (hv[E[:, 0]] + hv[E[:, 1]])
        else:
            mark = L > hi
        if not mark.any():
            break
        mid_id = np.full(len(E), -1, np.int64)
        mid_id[mark] = len(V) + np.arange(int(mark.sum()))
        V = np.vstack([V, (V[E[mark, 0]] + V[E[mark, 1]]) / 2])
        m = mark[fe]                                         # (F,3)
        cnt = m.sum(1)
        newF, newT = [F[cnt == 0]], [tid[cnt == 0]]
        # one marked edge: rotate so it is edge 0
        s1 = np.nonzero(cnt == 1)[0]
        if len(s1):
            k = np.argmax(m[s1], axis=1)
            r = (np.arange(3)[None] + k[:, None]) % 3
            f = np.take_along_axis(F[s1], r, 1)
            mm = mid_id[np.take_along_axis(fe[s1], r, 1)[:, 0]]
            newF += [np.column_stack([f[:, 0], mm, f[:, 2]]), np.column_stack([mm, f[:, 1], f[:, 2]])]
            newT += [tid[s1], tid[s1]]
        # two marked edges: rotate so the unmarked one is edge 2
        s2 = np.nonzero(cnt == 2)[0]
        if len(s2):
            k = (np.argmin(m[s2], axis=1) + 1) % 3               # first marked after the unmarked one
            r = (np.arange(3)[None] + k[:, None]) % 3
            f = np.take_along_axis(F[s2], r, 1)
            ee = np.take_along_axis(fe[s2], r, 1)
            m0, m1 = mid_id[ee[:, 0]], mid_id[ee[:, 1]]
            newF.append(np.column_stack([m0, f[:, 1], m1]))
            newT.append(tid[s2])
            d_a = np.linalg.norm(V[f[:, 0]] - V[m1], axis=1)     # quad (v0, m0, m1, v2): shorter diagonal
            d_b = np.linalg.norm(V[m0] - V[f[:, 2]], axis=1)
            a = d_a <= d_b
            q1 = np.where(a[:, None], np.column_stack([f[:, 0], m0, m1]), np.column_stack([f[:, 0], m0, f[:, 2]]))
            q2 = np.where(a[:, None], np.column_stack([f[:, 0], m1, f[:, 2]]), np.column_stack([m0, m1, f[:, 2]]))
            newF += [q1, q2]
            newT += [tid[s2], tid[s2]]
        s3 = np.nonzero(cnt == 3)[0]
        if len(s3):
            f, ee = F[s3], fe[s3]
            m0, m1, m2 = mid_id[ee[:, 0]], mid_id[ee[:, 1]], mid_id[ee[:, 2]]
            newF += [np.column_stack([f[:, 0], m0, m2]), np.column_stack([m0, f[:, 1], m1]),
                     np.column_stack([m2, m1, f[:, 2]]), np.column_stack([m0, m1, m2])]
            newT += [tid[s3]] * 4
        F = np.vstack(newF)
        tid = np.concatenate(newT)
    return V, F, tid


def _collapse_short(V, F, tid, lo, hi, feat, locked, seg=None, hfun=None):
    """Greedy independent-set collapses of edges shorter than lo; feature vertices keep their place."""
    hi2 = hi * hi
    for _ in range(6):
        E, _ = _edges(F)
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        if hfun is not None:
            hv = hfun(V)
            he = 0.5 * (hv[E[:, 0]] + hv[E[:, 1]])
            cand = np.nonzero(L < 0.8 * he)[0]
            hi_e2 = ((4.0 / 3.0) * np.maximum(hv[E[:, 0]], hv[E[:, 1]])) ** 2
        else:
            cand = np.nonzero(L < lo)[0]
            hi_e2 = None
        if not len(cand):
            break
        cand = cand[np.argsort(L[cand])]
        ptr, vf = _vertex_faces(F, len(V))
        Fl = F.tolist()
        Vl = V
        dead_f = np.zeros(len(F), bool)
        touched = np.zeros(len(V), bool)
        remap = np.arange(len(V))
        newpos = V.copy()
        n_done = 0
        for ei in cand.tolist():
            a, b = int(E[ei, 0]), int(E[ei, 1])
            if touched[a] or touched[b] or (locked[a] and locked[b]):
                continue
            if locked[a] or (feat[a] and not feat[b]):
                a, b = b, a                                  # keep b (the locked / feature end)
            if locked[b] or (feat[b] and not feat[a]):
                p = Vl[b]
            elif feat[a] and feat[b]:
                if seg is None:
                    continue
                q, dq = seg.project(((Vl[a] + Vl[b]) / 2)[None])
                if dq[0] > 0.04 * L[ei] / 0.8 + 1e-12:    # the edge crosses between two creases: keep it
                    continue
                p = q[0]
            else:
                p = (Vl[a] + Vl[b]) / 2
            fa = vf[ptr[a]:ptr[a + 1]].tolist()
            fb = vf[ptr[b]:ptr[b + 1]].tolist()
            na = {v for f in fa for v in Fl[f]}
            nb = {v for f in fb for v in Fl[f]}
            if len(na & nb) != 4:                            # a, b + exactly two opposite vertices (link condition)
                continue
            ring = list((na | nb) - {a, b})
            dv = Vl[ring] - p
            if (dv * dv).sum(1).max() > (hi2 if hi_e2 is None else hi_e2[ei]):
                continue
            shared = set(fa) & set(fb)
            rest = list((set(fa) | set(fb)) - shared)
            if not rest:
                continue
            Fr = F[rest]
            P0, P1, P2 = Vl[Fr[:, 0]], Vl[Fr[:, 1]], Vl[Fr[:, 2]]
            n0 = np.cross(P1 - P0, P2 - P0)
            P0 = np.where((Fr[:, 0:1] == a) | (Fr[:, 0:1] == b), p, P0)
            P1 = np.where((Fr[:, 1:2] == a) | (Fr[:, 1:2] == b), p, P1)
            P2 = np.where((Fr[:, 2:3] == a) | (Fr[:, 2:3] == b), p, P2)
            n1 = np.cross(P1 - P0, P2 - P0)
            l0 = np.sqrt((n0 * n0).sum(1))
            l1 = np.sqrt((n1 * n1).sum(1))
            if l1.min() < 1e-12 * lo * lo or ((n0 * n1).sum(1) < 0.2 * l0 * l1).any():
                continue
            dead_f[list(shared)] = True
            remap[a] = b
            newpos[b] = p
            touched[ring] = True
            touched[a] = touched[b] = True
            n_done += 1
        if not n_done:
            break
        V = newpos
        F = remap[F[~dead_f]]
        tid = tid[~dead_f]
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F, tid = F[ok], tid[ok]
        keep = np.zeros(len(V), bool)
        keep[np.unique(F)] = True
        idx = np.cumsum(keep) - 1
        V, feat, locked = V[keep], feat[keep], locked[keep]
        F = idx[F]
        if n_done < 0.02 * len(cand):
            break
    return V, F, tid, feat, locked


def _flip_valence(V, F, tid, feat, boundary_v):
    """Flip interior edges when it moves the 4 involved valences toward 6 (4 on boundaries)."""
    for _ in range(8):
        nv = len(V)
        d = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
        opp = F[:, [2, 0, 1]].reshape(-1)
        face = np.repeat(np.arange(len(F)), 3)
        key = d[:, 0] * nv + d[:, 1]
        rkey = d[:, 1] * nv + d[:, 0]
        order = np.argsort(key)
        pos = np.searchsorted(key[order], rkey)
        pos = np.clip(pos, 0, len(order) - 1)
        has = key[order][pos] == rkey
        twin = np.where(has, order[pos], -1)
        sel = np.nonzero((twin >= 0) & (d[:, 0] < d[:, 1]))[0]   # each interior edge once
        a, b = d[sel, 0], d[sel, 1]
        c, dd = opp[sel], opp[twin[sel]]
        f1, f2 = face[sel], face[twin[sel]]
        val = np.bincount(F.reshape(-1), minlength=nv)
        tgt = np.where(boundary_v, 4, 6)

        def dev(va, vb, vc, vd):
            return (np.abs(va - tgt[a]) + np.abs(vb - tgt[b]) + np.abs(vc - tgt[c]) + np.abs(vd - tgt[dd]))
        before = dev(val[a], val[b], val[c], val[dd])
        after = dev(val[a] - 1, val[b] - 1, val[c] + 1, val[dd] + 1)
        gain = before - after
        ok = (gain > 0) & ~(feat[a] & feat[b]) & (tid[f1] == tid[f2]) & (c != dd)
        # geometric validity: the two new triangles keep the orientation of the old ones
        n_old = _face_normals(V, F[f1]) + _face_normals(V, F[f2])
        t1 = np.column_stack([c, a, dd])
        t2 = np.column_stack([dd, b, c])
        n1, n2 = _face_normals(V, t1), _face_normals(V, t2)
        ok &= ((n1 * n_old).sum(1) > 0) & ((n2 * n_old).sum(1) > 0)
        l_old = np.linalg.norm(n_old, axis=1)
        ok &= (np.linalg.norm(n1, axis=1) > 1e-3 * l_old) & (np.linalg.norm(n2, axis=1) > 1e-3 * l_old)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            break
        idx = idx[np.argsort(-gain[idx], kind="stable")]
        exist = set((np.minimum(d[:, 0], d[:, 1]) * nv + np.maximum(d[:, 0], d[:, 1])).tolist())
        used_v = np.zeros(nv, bool)                          # one flip per vertex per pass: no valence overshoot
        picks = []
        for i in idx:
            q = (a[i], b[i], c[i], dd[i])
            if used_v[a[i]] or used_v[b[i]] or used_v[c[i]] or used_v[dd[i]]:
                continue
            k = int(min(c[i], dd[i])) * nv + int(max(c[i], dd[i]))
            if k in exist:
                continue
            exist.add(k)
            used_v[list(q)] = True
            picks.append(i)
        if not picks:
            break
        picks = np.asarray(picks)
        F = F.copy()
        F[f1[picks]] = t1[picks]
        F[f2[picks]] = t2[picks]
    return F


def _relax(V, F, feat, locked, lam=0.5):
    """Tangential uniform-Laplacian smoothing (feature and locked vertices stay)."""
    from scipy.sparse import coo_matrix
    nv = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    c = (A @ V) / deg[:, None]
    fn = _face_normals(V, F)
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn = normalize_rows(vn)
    d = c - V
    d -= vn * (d * vn).sum(1, keepdims=True)
    move = ~(feat | locked)
    V = V.copy()
    V[move] += lam * d[move]
    return V


# ---------------------------------------------------------------- driver

def _features(V, F, tid, angle):
    """Feature segments of the original: sharp edges, open boundaries, material borders; corner vertices."""
    nv = len(V)
    d = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
    face = np.repeat(np.arange(len(F)), 3)
    key = np.minimum(d[:, 0], d[:, 1]) * nv + np.maximum(d[:, 0], d[:, 1])
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    E = np.column_stack([uk // nv, uk % nv])
    fn = normalize_rows(_face_normals(V, F))
    first = np.full(len(E), -1, np.int64)
    second = np.full(len(E), -1, np.int64)
    order = np.argsort(inv, kind="stable")
    fi = face[order]
    ei = inv[order]
    start = np.r_[True, ei[1:] != ei[:-1]]
    first[ei[start]] = fi[start]
    nxt = np.r_[~start[1:], False]
    second[ei[nxt]] = fi[np.nonzero(nxt)[0] + 1]
    boundary = cnt == 1
    sharp = np.zeros(len(E), bool)
    two = second >= 0
    cosang = (fn[first[two]] * fn[second[two]]).sum(1)
    sharp[two] = cosang < math.cos(math.radians(angle))
    mat = np.zeros(len(E), bool)
    mat[two] = tid[first[two]] != tid[second[two]]
    fe = boundary | sharp | mat
    Ef = E[fe]
    deg = np.bincount(Ef.reshape(-1), minlength=nv)
    corners = V[(deg > 0) & (deg != 2)]
    bverts = np.zeros(nv, bool)
    bverts[E[boundary].reshape(-1)] = True
    return V[Ef[:, 0]], V[Ef[:, 1]], corners, bool(boundary.any()), Ef


def _remesh_arrays(V0, F0, tid0, edge, iterations, feature_angle, proj, hfun=None):
    lo, hi = 0.8 * edge, 4.0 / 3.0 * edge
    A, B, corners, has_boundary, _ = _features(V0, F0, tid0, feature_angle)
    seg = _SegProjector(A, B, edge * 0.25) if len(A) else None
    from scipy.spatial import cKDTree
    ctree = cKDTree(corners) if len(corners) else None
    V, F, tid = V0.copy(), F0.copy(), tid0.copy()

    def classify(V):
        feat = np.zeros(len(V), bool)
        locked = np.zeros(len(V), bool)
        if seg is not None:
            _, dseg = seg.project(V)
            feat = dseg < 0.05 * edge
        if ctree is not None:
            dc, _ = ctree.query(V)
            locked = dc < 1e-6 * max(edge, 1e-9) + 1e-12
        return feat, locked

    def boundary_vertices(F, nv):
        E, fe = _edges(F)
        cnt = np.bincount(fe.reshape(-1), minlength=len(E))
        bv = np.zeros(nv, bool)
        bv[E[cnt == 1].reshape(-1)] = True
        return bv

    for _ in range(iterations):
        V, F, tid = _split_long(V, F, tid, hi, hfun)
        feat, locked = classify(V)
        V, F, tid, feat, locked = _collapse_short(V, F, tid, lo, hi, feat, locked, seg, hfun)
        F = _flip_valence(V, F, tid, feat, boundary_vertices(F, len(V)) if has_boundary else np.zeros(len(V), bool))
        V = _relax(V, F, feat, locked)
        # back onto the original surface; feature vertices onto their crease
        Q, _ = proj.project(V)
        if seg is not None and feat.any():
            Qf, _ = seg.project(V[feat])
            Q[feat] = Qf
        Q[locked] = V[locked]
        V = Q
    return V, F


def _backend_gpytoolbox(X, F, edge, iterations, fe):
    import warnings
    with warnings.catch_warnings():                       # its submodules use deprecated numpy/scipy paths
        warnings.simplefilter("ignore", DeprecationWarning)
        import gpytoolbox as gp
    U, G = gp.remesh_botsch(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(F, np.int64),
                            i=int(iterations), h=float(edge), project=True,
                            feature_edges=np.ascontiguousarray(fe, np.int64) if len(fe) else None)
    return np.asarray(U, float), np.asarray(G, np.int64)


def _backend_pymeshlab(X, F, edge, iterations, feature_angle):
    import pymeshlab as ml                                 # optional (GPL-3, not a dependency): used if installed
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(X, float), np.asarray(F, np.int32)))
    ms.meshing_isotropic_explicit_remeshing(iterations=int(iterations), targetlen=ml.PureValue(float(edge)),
                                            featuredeg=float(feature_angle))
    o = ms.current_mesh()
    return np.asarray(o.vertex_matrix(), float), np.asarray(o.face_matrix(), np.int64)


def _backend_pyacvd(X, F, edge, target):
    """Fast reduction of DENSE featureless meshes: ACVD clustering to the target count (optional: pyacvd +
    pyvista/VTK), then two Botsch-Kobbelt passes to regularise valences (projection onto the original follows)."""
    import warnings
    import pyacvd
    import pyvista as pv
    pm = pv.PolyData(np.asarray(X, float), np.column_stack([np.full(len(F), 3), F]).ravel())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = pyacvd.Clustering(pm)
        c.cluster(max(int(target) // 2, 50))
        out = c.create_mesh()
    V = np.asarray(out.points, float)
    G = np.asarray(out.faces).reshape(-1, 4)[:, 1:].astype(np.int64)
    try:
        return _backend_gpytoolbox(V, G, edge, 2, np.zeros((0, 2), np.int64))
    except ImportError:
        return V, G


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


BACKENDS = ("auto", "gpytoolbox", "builtin", "pymeshlab", "pyacvd")


def _target_lengths(X, F, edge, tris, density, ratio, adaptive):
    """Per-original-vertex target edge length: base `edge`, shorter where `density` (mask 0..1) is high (down to
    edge/ratio) and, with adaptive > 0, where the surface curves more (constant angle per edge, clipped to
    [edge/ratio, edge*ratio]); rescaled so the whole surface comes to about `tris` triangles when given."""
    from .masks import _mean_curvature, as_field
    fn = _face_normals(X, F)
    fa = np.linalg.norm(fn, axis=1) / 2
    vn = np.zeros_like(X)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn = normalize_rows(vn)
    varea = np.bincount(F.reshape(-1), weights=np.repeat(fa / 3, 3), minlength=len(X))
    logh = np.full(len(X), math.log(edge))
    if adaptive:
        H, _ = _mean_curvature(X, F, vn)
        H = np.abs(H)
        from scipy.sparse import coo_matrix
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X), len(X))).tocsr()
        A.data[:] = 1.0
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        for _ in range(3):
            H = 0.5 * H + 0.5 * (A @ H) / deg
        theta0 = edge * max(float(np.median(H)), 1e-9)       # angle per edge at the median curvature
        hc = np.clip(theta0 / np.maximum(H, 1e-12), edge / ratio, edge * ratio)
        logh = (1 - adaptive) * logh + adaptive * np.log(hc)
    h = np.exp(logh)
    if density is not None:
        w = np.clip(np.asarray(as_field(density)(X, vn), float).reshape(-1), 0, 1)
        h = h / (1.0 + (ratio - 1.0) * w)
    if tris:
        total = float((varea * 4.0 / (math.sqrt(3.0) * h * h)).sum())
        h = h * math.sqrt(total / tris)
    return h


def remesh(obj, edge: float | None = None, *, tris: int | None = None, iterations: int = 8,
           feature_angle: float = 40.0, backend: str = "auto", density=None, ratio: float = 3.0,
           adaptive: float = 0.0):
    """Isotropic remesh of a Solid / Mesh / Group: near-equilateral triangles with edge length `edge` (m), or about
    `tris` triangles (default: the current count, redistributed evenly). Sharp edges (> feature_angle between face
    normals), open boundaries and material borders stay crisp. Tint layers and materials are carried over; use it
    before soft() / sculpt brushes, and to fix lumpy SDF or sliver-ridden loft/boolean surfaces.
    backend: 'auto' (gpytoolbox's C++ Botsch-Kobbelt, falling back to 'builtin'; DENSE featureless inputs reduced
    >= 3x use 'pyacvd' when installed), 'gpytoolbox', 'builtin' (pure numpy, slower, slightly more regular valences),
    'pymeshlab' (if installed, GPL), 'pyacvd' (optional extra `acvd`: ACVD clustering + 2 regularising passes;
    4-12x faster for dense -> budget, no crease preservation).
    Spend the budget where it shows: density= a mask (masks.falloff(head, 0.3), ...) makes triangles up to `ratio`
    times smaller there; adaptive=0..1 makes them smaller where the surface curves more (eyes, knuckles, rims) and
    larger on calm areas. With tris= the total stays about the same. Variable density uses the 'builtin' backend."""
    from . import diag
    from .group import Group
    from .mesh import Mesh
    from .solid import Solid
    from .surfpaint import _from_mesh, _from_solid, _map_leaves, _to_mesh, _to_solid, _Work, TINT_W
    if backend not in BACKENDS:
        raise GeomError(f"remesh backend {backend!r}", f"one of {', '.join(BACKENDS)}")
    if isinstance(obj, Group):
        return _map_leaves(obj, lambda o, W, memo: remesh(o, edge, tris=tris, iterations=iterations,
                                                          feature_angle=feature_angle, backend=backend,
                                                          density=density, ratio=ratio, adaptive=adaptive))
    if not isinstance(obj, (Solid, Mesh)):
        raise GeomError(f"remesh needs a Solid/Mesh/Group, got {type(obj).__name__}")
    w = _from_solid(obj) if isinstance(obj, Solid) else _from_mesh(obj)
    X, F = w.X, w.ctri
    if not len(F):
        return obj
    area = float(np.linalg.norm(_face_normals(X, F), axis=1).sum() / 2)
    if edge is None:
        n = tris if tris else len(F)
        edge = math.sqrt(4.0 * area / (math.sqrt(3.0) * max(n, 1)))
    if edge <= 0:
        raise GeomError("remesh edge must be > 0")
    est = 4.0 * area / (math.sqrt(3.0) * edge * edge)
    if est > 2_000_000:
        raise GeomError(f"remesh would make ~{est:,.0f} triangles", "use a larger edge= or fewer tris=")
    edge = float(edge)
    hfun = None
    if density is not None or adaptive:
        hv0 = _target_lengths(X, F, edge, tris, density, max(float(ratio), 1.0), float(np.clip(adaptive, 0, 1)))
        from scipy.spatial import cKDTree
        htree = cKDTree(X)

        def hfun(P, _hv=hv0, _tree=htree):
            return _hv[_tree.query(P, k=1)[1]]
        edge = float(np.median(hv0))
        if backend not in ("auto", "builtin"):
            diag.warn(f"remesh: density=/adaptive= need per-vertex sizes: using 'builtin' instead of {backend!r}")
        backend = "builtin"
    # projector onto a refined copy of the original (small triangles -> reliable candidates), parent triangle ids
    Vp, Fp, parent = _split_long(X, F, np.arange(len(F)), 1.5 * edge)
    proj = _TriProjector(Vp, Fp)
    src_n = _face_normals(Vp, Fp)
    src_n = src_n / np.maximum(np.linalg.norm(src_n, axis=1, keepdims=True), 1e-30)

    def build(V, Fn):
        Q, tr = proj.project(V)
        ti = parent[tr]
        cp = w.props[w.tri]                                   # (T,3,P) original corner properties
        P0, P1, P2 = X[F[ti, 0]], X[F[ti, 1]], X[F[ti, 2]]
        v0, v1, v2 = P1 - P0, P2 - P0, Q - P0
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-30, 1e-30, d00 * d11 - d01 * d01)
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bu = 1 - bv - bw
        props = np.zeros((len(V), max(w.props.shape[1], TINT_W)))
        props[:, :3] = V
        if w.props.shape[1] >= TINT_W and np.any(w.props[:, TINT_W - 1] > 0):
            c = cp[ti]
            props[:, 8:TINT_W] = (bu[:, None] * c[:, 0, 8:TINT_W] + bv[:, None] * c[:, 1, 8:TINT_W]
                                  + bw[:, None] * c[:, 2, 8:TINT_W])
        _, tc = proj.project(V[Fn].mean(1))
        # folded / collapsed output: triangles facing away from the source surface they sit on (thin blades, fins,
        # ears thinner than the target edge: both faces fall within one triangle)
        nf = _face_normals(V, Fn)
        fa = np.linalg.norm(nf, axis=1)
        nf = nf / np.maximum(fa[:, None], 1e-30)
        flipped = float((fa * ((nf * src_n[tc]).sum(1) < -0.2)).sum() / max(fa.sum(), 1e-30)) if len(Fn) else 0.0
        if flipped > 0.01:
            diag.warn(f"remesh: {flipped * 100:.0f} % of the surface faces away from the source "
                      f"(parts thinner than the triangles fold or collapse)",
                      "more triangles / a smaller edge for thin parts, remesh them separately, or check with "
                      "surface_fidelity(new, old)")
        out_w = _Work(V, props, np.arange(len(V)), Fn, w.tid[parent[tc]])
        if isinstance(obj, Solid):
            from .solid import Tag
            tags = {k: Tag(t.material, False) for k, t in obj.tags.items()}     # UVs regenerate (box) on export
            return _to_solid(out_w, obj, tags)
        out = _to_mesh(out_w, obj, obj.mats)
        out.normals = None
        return out

    _, _, _, _, fe_all = _features(X, F, w.tid, feature_angle)
    if hfun is None:
        target = 4.0 * area / (math.sqrt(3.0) * edge * edge)
    else:                                                     # expected count with the per-vertex sizes
        fa = np.linalg.norm(_face_normals(X, F), axis=1) / 2
        varea = np.bincount(F.reshape(-1), weights=np.repeat(fa / 3, 3), minlength=len(X))
        target = float((varea * 4.0 / (math.sqrt(3.0) * hv0 * hv0)).sum())
    X0, F0, tid0 = X, F, w.tid
    if hfun is not None and len(F) > 3.0 * target:
        # dense input (marching cubes -> budget): the numpy passes cannot reduce >~10x in `iterations` sweeps, so
        # first an even pass at the finest target size (fast C++), then the variable-size passes from there
        try:
            Vq, Fq = _backend_gpytoolbox(X, F, float(np.percentile(hv0, 5)), 5, fe_all)
            _, tq = proj.project(Vq[Fq].mean(1))
            X0, F0, tid0 = Vq, Fq, w.tid[parent[tq]]
        except (ImportError, GeomError, ValueError, RuntimeError):
            pass
    if backend == "auto":
        dense = len(F) > 3.0 * target and len(fe_all) == 0 and _has("pyacvd") and _has("pyvista")
        order = (["pyacvd"] if dense else []) + ["gpytoolbox", "builtin"]
    else:
        order = [backend] + (["builtin"] if backend != "builtin" else [])
    last = None
    for b in order:
        try:
            if b == "gpytoolbox":
                V, Fn = _backend_gpytoolbox(X, F, edge, iterations, fe_all)
            elif b == "pyacvd":
                if len(fe_all):
                    diag.warn("remesh backend 'pyacvd' does not keep creases / material borders")
                V, Fn = _backend_pyacvd(X, F, edge, target)
                V, _ = proj.project(V)                     # back onto the ORIGINAL surface
            elif b == "pymeshlab":
                V, Fn = _backend_pymeshlab(X, F, edge, iterations, feature_angle)
            else:
                V, Fn = _remesh_arrays(X0, F0, tid0, edge, int(iterations), float(feature_angle), proj, hfun)
            return build(V, Fn)
        except ImportError as ex:
            last = ex
            if backend == b:
                diag.warn(f"remesh backend {b!r} is not installed: using 'builtin'")
        except GeomError as ex:
            last = ex
            if b != "builtin":
                diag.warn(f"remesh backend {b!r} produced an invalid surface ({ex}): using 'builtin'")
    raise GeomError(f"remesh failed: {last}")


def mesh_quality(obj) -> dict:
    """Triangle quality numbers: edge length stats, min-angle percentiles, valence-6 share (interior)."""
    from .mesh import Mesh
    m = obj if isinstance(obj, Mesh) else obj.to_mesh()
    m = m.weld(1e-9)
    V, F = m.verts, m.tris
    E, fe = _edges(F)
    L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    ang = []
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]
        b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        ca = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        ang.append(np.degrees(np.arccos(np.clip(ca, -1, 1))))
    mn = np.min(np.stack(ang, 1), axis=1)
    val = np.bincount(F.reshape(-1), minlength=len(V))
    return {"tris": int(len(F)), "edge_mean": float(L.mean()), "edge_cv": float(L.std() / max(L.mean(), 1e-30)),
            "min_angle_p5": float(np.percentile(mn, 5)), "min_angle_median": float(np.median(mn)),
            "slivers": float((mn < 10).mean()), "valence6": float((val == 6).mean())}
