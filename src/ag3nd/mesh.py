"""Mesh: general indexed triangle mesh (open surfaces allowed) — terrain, cards, ribbons, export data."""
from __future__ import annotations

import numpy as np

from . import diag
from ._util import GeomError, fmt, fmt_vec, normalize_rows
from .base import BBox, Placeable
from .material import Material, material as _material


class Mesh(Placeable):
    """Indexed triangle mesh with optional per-vertex uv/normals and per-triangle material index.

    Use for open or non-manifold geometry (planes, foliage cards, terrain, ribbons). Convert closed
    meshes with .to_solid() to use booleans.
    tint=(N, 4) per-vertex colour layer (r, g, b, weight 0..1): shown colour = lerp(material colour, rgb, weight).
    It survives transforms, weld, to_solid, remesh and export (glTF COLOR_0) — the same layer tint() paints.
    """

    def __init__(self, verts, tris, *, uv=None, normals=None, tri_mat=None, mats=None, anchors=None,
                 name: str | None = None, material=None, tint=None):
        self.verts = np.ascontiguousarray(np.asarray(verts, dtype=np.float64).reshape(-1, 3))
        self.tris = np.ascontiguousarray(np.asarray(tris, dtype=np.int64).reshape(-1, 3))
        self.uv = None if uv is None else np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        self.normals = None if normals is None else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        # per-vertex colour layer (r, g, b, weight): colour = lerp(material colour, rgb, weight); see tint()
        self.tint = None if tint is None else np.asarray(tint, dtype=np.float64).reshape(-1, 4)
        if mats is None:
            mats = [_material(material)]
        self.mats: list[Material] = [m if isinstance(m, Material) else _material(m) for m in mats]
        self.tri_mat = np.zeros(len(self.tris), np.int64) if tri_mat is None else np.asarray(tri_mat, np.int64)
        self.anchors = dict(anchors or {})
        self.name = name
        self._inst = None
        self.shade = None
        self._piece = None
        if len(self.tris) and (self.tris.max() >= len(self.verts) or self.tris.min() < 0):
            raise GeomError("triangle index out of range", "tris must index into verts")

    # ------------------------------------------------------------------ constructors
    @staticmethod
    def from_solid(s, sharp_angle: float = 35.0) -> "Mesh":
        from .solid import mesh_arrays
        pos, tv, nrm, uv, tri_ids, uv_ok, tint = mesh_arrays(s, sharp_angle)
        # materials
        uids = np.unique(tri_ids) if len(tri_ids) else np.zeros(0, np.int64)
        mats: list[Material] = []
        name_idx: dict[str, int] = {}
        id2m = {}
        from .solid import main_material
        fallback = main_material(s)  # untagged runs (trim/split caps, hulls) take the solid's material
        for i in uids:
            tag = s.tags.get(int(i))
            mat = tag.material if tag else fallback
            if mat.name not in name_idx:
                name_idx[mat.name] = len(mats)
                mats.append(mat)
            id2m[int(i)] = name_idx[mat.name]
        if not mats:
            mats = [_material(None)]
        lut_keys = np.array(sorted(id2m), dtype=np.int64)
        lut_vals = np.array([id2m[k] for k in lut_keys], dtype=np.int64)
        tri_mat = lut_vals[np.searchsorted(lut_keys, tri_ids)] if len(tri_ids) and len(lut_keys) else \
            np.zeros(len(tv), np.int64)
        m = Mesh(pos, tv, uv=uv, normals=nrm, tri_mat=tri_mat, mats=mats, anchors=s.anchors, name=s.name, tint=tint)
        if len(uv_ok) and not uv_ok.all():
            m = m._box_uv_where(~uv_ok)
        return m

    @staticmethod
    def concat(meshes, name: str | None = None) -> "Mesh":
        """Concatenate meshes (materials merged by name)."""
        meshes = [m if isinstance(m, Mesh) else m.to_mesh() for m in meshes]
        if not meshes:
            return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
        mats: list[Material] = []
        idx: dict[str, int] = {}
        V, T, U, N, TM, TT = [], [], [], [], [], []
        off = 0
        any_uv = any(m.uv is not None for m in meshes)
        any_n = any(m.normals is not None for m in meshes)
        any_t = any(m.tint is not None for m in meshes)
        for m in meshes:
            remap = []
            for mat in m.mats:
                if mat.name not in idx:
                    idx[mat.name] = len(mats)
                    mats.append(mat)
                remap.append(idx[mat.name])
            V.append(m.verts)
            T.append(m.tris + off)
            TM.append(np.asarray(remap, np.int64)[m.tri_mat] if len(m.tri_mat) else m.tri_mat)
            if any_uv:
                U.append(m.uv if m.uv is not None else np.zeros((len(m.verts), 2)))
            if any_n:
                N.append(m.normals if m.normals is not None else m.vertex_normals())
            if any_t:
                TT.append(m.tint if m.tint is not None else np.zeros((len(m.verts), 4)))
            off += len(m.verts)
        anchors = {}
        for m in reversed(meshes):
            anchors.update(m.anchors)
        return Mesh(np.vstack(V), np.vstack(T), uv=np.vstack(U) if any_uv else None,
                    normals=np.vstack(N) if any_n else None, tri_mat=np.concatenate(TM), mats=mats,
                    anchors=anchors, name=name, tint=np.vstack(TT) if any_t else None)

    def copy(self, **kw) -> "Mesh":
        d = dict(uv=self.uv, normals=self.normals, tri_mat=self.tri_mat, mats=self.mats, anchors=self.anchors,
                 name=self.name, tint=self.tint)
        d.update(kw)
        verts = kw.pop("verts", None)
        d.pop("verts", None)
        tris = d.pop("tris", None)
        out = Mesh(self.verts if verts is None else verts, self.tris if tris is None else tris, **d)
        out.shade = self.shade
        return out

    def shade_flat(self) -> "Mesh":
        """Faceted shading (every triangle its own normal)."""
        return self.shade_smooth(0.0)

    def shade_smooth(self, angle: float = 70.0) -> "Mesh":
        """Normals recomputed with this split angle at export/render (0 = flat)."""
        out = self.copy(normals=None)
        out.shade = float(angle)
        return out

    # ------------------------------------------------------------------ transforms
    def transform(self, mat) -> "Mesh":
        mat = np.asarray(mat, dtype=float)
        v = self.verts @ mat[:3, :3].T + mat[:3, 3]
        n = None
        if self.normals is not None:
            try:
                nt = np.linalg.inv(mat[:3, :3]).T
            except np.linalg.LinAlgError:
                nt = mat[:3, :3]
            n = normalize_rows(self.normals @ nt.T)
        tris = self.tris
        if np.linalg.det(mat[:3, :3]) < 0:
            tris = tris[:, ::-1]
        out = Mesh(v, tris, uv=self.uv, normals=n, tri_mat=self.tri_mat, mats=self.mats,
                   anchors=self._anchors_transformed(mat), name=self.name, tint=self.tint)
        out.shade = self.shade
        base, prev = self._inst if self._inst else (self, np.eye(4))
        out._inst = (base, mat @ prev)
        return out

    def warp(self, fn) -> "Mesh":
        """Move vertices with vectorized fn((N,3)) -> (N,3). Normals are recomputed at export."""
        v = np.asarray(fn(self.verts.copy()), dtype=float)
        if v.shape != self.verts.shape:
            raise GeomError(f"warp function returned shape {v.shape}, expected {self.verts.shape}")
        return self.copy(verts=v, normals=None)

    def flip(self) -> "Mesh":
        """Reverse triangle winding (and normals)."""
        return self.copy(tris=self.tris[:, ::-1], normals=None if self.normals is None else -self.normals)

    def material(self, spec=None, **kw) -> "Mesh":
        return self.copy(mats=[_material(spec, **kw)], tri_mat=np.zeros(len(self.tris), np.int64))

    def tinted(self, mult) -> "Mesh":
        """Copy with every colour (materials and the vertex-colour layer) multiplied by (r, g, b)."""
        m = np.asarray(mult, float)[:3]
        mats = [x.with_(name=f"{x.name}~{'%02x%02x%02x' % tuple(int(np.clip(v * 128, 0, 255)) for v in m)}",
                        color=tuple(np.clip(np.asarray(x.color[:3]) * m, 0, 1)) + (x.color[3],)) for x in self.mats]
        tint = None
        if self.tint is not None:
            tint = self.tint.copy()
            tint[:, :3] = np.clip(tint[:, :3] * m, 0, 1)
        return self.copy(mats=mats, tint=tint)

    def named(self, name: str) -> "Mesh":
        return self.copy(name=name)

    def double_sided(self, on: bool = True) -> "Mesh":
        """Mark materials double-sided (for cards, leaves, cloth planes)."""
        return self.copy(mats=[m.with_(double_sided=on) for m in self.mats])

    # ------------------------------------------------------------------ queries
    @property
    def bbox(self) -> BBox:
        if len(self.verts) == 0:
            return BBox(np.zeros(3), np.zeros(3))
        used = self.verts[np.unique(self.tris)] if len(self.tris) else self.verts
        return BBox(used.min(0), used.max(0))

    @property
    def size(self):
        return self.bbox.size

    @property
    def materials(self) -> list[Material]:
        return list(self.mats)

    @property
    def num_tris(self) -> int:
        return len(self.tris)

    def face_normals(self) -> np.ndarray:
        v = self.verts
        t = self.tris
        return normalize_rows(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]))

    @property
    def area(self) -> float:
        v, t = self.verts, self.tris
        return float(0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum())

    def vertex_normals(self) -> np.ndarray:
        v, t = self.verts, self.tris
        fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        out = np.zeros_like(v)
        for k in range(3):
            np.add.at(out, t[:, k], fn)
        return normalize_rows(out)

    def edges_info(self) -> dict:
        t = self.tris
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(e, axis=0, return_counts=True)
        return {"boundary_edges": int((cnt == 1).sum()), "nonmanifold_edges": int((cnt > 2).sum())}

    def stats(self, digits: int = 4) -> dict:
        ei = self.edges_info() if len(self.tris) else {"boundary_edges": 0, "nonmanifold_edges": 0}
        return {"type": "mesh", "bbox": self.bbox.describe(digits), "area": fmt(self.area, digits),
                "tris": int(len(self.tris)), "verts": int(len(self.verts)), **ei,
                "closed": ei["boundary_edges"] == 0 and ei["nonmanifold_edges"] == 0,
                "materials": [m.name for m in self.mats]}

    def __repr__(self):
        return f"<Mesh tris={len(self.tris)} size={fmt_vec(self.size)}>"

    # ------------------------------------------------------------------ processing
    def weld(self, tol: float = 1e-7) -> "Mesh":
        """Merge coincident vertices (drops uv/normals; the tint layer keeps the first vertex's value)."""
        from .solid import weld as _weld
        v, t, rep = _weld(self.verts, self.tris, tol, return_rep=True)
        # keep attributes of representative vertices
        used, inv = np.unique(t, return_inverse=True)
        return Mesh(v[used], inv.reshape(-1, 3), tri_mat=self.tri_mat, mats=self.mats, anchors=self.anchors,
                    name=self.name, tint=None if self.tint is None else self.tint[rep[used]])

    def to_solid(self, weld_tol: float = 1e-7):
        """Convert a closed mesh to a Solid (booleans etc). Raises with open-edge locations if not closed."""
        from .solid import Solid, Tag, solid_from_arrays
        from .solid import union
        if len(self.mats) <= 1 and self.tint is None:
            return solid_from_arrays(self.verts, self.tris, material=self.mats[0] if self.mats else None,
                                     weld_tol=weld_tol, name=self.name)
        # several materials (or a tint layer): one manifold, one run (original id) per material
        mats = self.mats or [_material(None)]
        import manifold3d as m3
        from .surfpaint import _Work, _to_solid
        v = self.verts
        key = np.round(v / max(weld_tol, 1e-12)).astype(np.int64)
        _, first, canon = np.unique(key, axis=0, return_index=True, return_inverse=True)
        canon = canon.reshape(-1)
        props = np.zeros((len(v), 12))
        props[:, :3] = v
        if self.uv is not None:
            props[:, 6:8] = self.uv
        if self.tint is not None:
            props[:, 8:12] = self.tint
        tris = self.tris
        P = v[tris]
        vol = float(np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum()) / 6
        if vol < 0:
            tris = tris[:, ::-1]
        ids0 = m3.Manifold.reserve_ids(len(mats))
        tags = {ids0 + i: Tag(m, self.uv is not None) for i, m in enumerate(mats)}
        w = _Work(v[first], props, canon, tris.copy(), ids0 + self.tri_mat)
        return _to_solid(w, self, tags)

    def decimate(self, ratio: float = 0.5, *, target_tris: int | None = None) -> "Mesh":
        """Reduce triangle count (quadric decimation). ratio = fraction of triangles to keep."""
        import fast_simplification as fs
        keep = target_tris / max(len(self.tris), 1) if target_tris else ratio
        reduction = float(np.clip(1 - keep, 0, 0.999))
        v, t = fs.simplify(self.verts.astype(np.float32), self.tris.astype(np.int32), target_reduction=reduction)
        out = Mesh(v, t, mats=[self.mats[0]], anchors=self.anchors, name=self.name)
        out.shade = self.shade if self.shade is not None else (None if self.normals is None else 60.0)
        return out

    def compute_normals(self, sharp_angle: float = 35.0) -> "Mesh":
        """Split vertices at edges sharper than sharp_angle and compute smooth normals elsewhere."""
        cn = corner_normals(self.verts, self.tris, sharp_angle)
        cuv = self.uv[self.tris] if self.uv is not None else None
        return _from_corners(self, cn, cuv)

    def _box_uv_where(self, mask: np.ndarray, scale: float = 1.0) -> "Mesh":
        """Replace UVs of masked triangles with box projection (splitting vertices as needed)."""
        cuv = (self.uv if self.uv is not None else np.zeros((len(self.verts), 2)))[self.tris].copy()
        fn = self.face_normals()
        cuv[mask] = box_uv_corners(self.verts, self.tris[mask], fn[mask], scale)
        cn = self.normals[self.tris] if self.normals is not None else None
        return _from_corners(self, cn, cuv)

    def box_uv(self, scale: float = 1.0) -> "Mesh":
        """Box-project UVs on every triangle (1 UV unit = 1/scale meters)."""
        return self._box_uv_where(np.ones(len(self.tris), bool), scale)


def box_uv_corners(verts, tris, fnormals, scale=1.0) -> np.ndarray:
    """Per-corner box-projection UVs (T,3,2) in meters*scale, oriented so text would not be mirrored."""
    p = verts[tris]  # (T,3,3)
    a = np.abs(fnormals)
    ax = np.argmax(a, axis=1)
    sgn = np.sign(fnormals[np.arange(len(tris)), ax])
    sgn[sgn == 0] = 1
    uv = np.zeros((len(tris), 3, 2))
    # x-dominant: (y*s, z) ; y-dominant: (-x*s, z) ; z-dominant: (x, y*s)
    mx, my, mz = ax == 0, ax == 1, ax == 2
    uv[mx, :, 0] = p[mx, :, 1] * sgn[mx, None]
    uv[mx, :, 1] = p[mx, :, 2]
    uv[my, :, 0] = -p[my, :, 0] * sgn[my, None]
    uv[my, :, 1] = p[my, :, 2]
    uv[mz, :, 0] = p[mz, :, 0]
    uv[mz, :, 1] = p[mz, :, 1] * sgn[mz, None]
    return uv * scale


def corner_normals(verts: np.ndarray, tris: np.ndarray, sharp_angle: float = 35.0) -> np.ndarray:
    """(T,3,3) per-corner normals: angle-weighted average of incident faces within sharp_angle."""
    v = verts
    t = tris
    T = len(t)
    if T == 0:
        return np.zeros((0, 3, 3))
    e1 = v[t[:, 1]] - v[t[:, 0]]
    e2 = v[t[:, 2]] - v[t[:, 0]]
    fn = normalize_rows(np.cross(e1, e2))
    # corner angles
    P = v[t]
    ang = np.zeros((T, 3))
    for k in range(3):
        a = normalize_rows(P[:, (k + 1) % 3] - P[:, k])
        b = normalize_rows(P[:, (k + 2) % 3] - P[:, k])
        ang[:, k] = np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1, 1))
    cv = t.reshape(-1)
    cf = np.repeat(np.arange(T), 3)
    cw = ang.reshape(-1)
    order = np.argsort(cv, kind="stable")
    sv = cv[order]
    starts = np.searchsorted(sv, sv, side="left")
    ends = np.searchsorted(sv, sv, side="right")
    deg = ends - starts
    # all pairs (i, j) within the same vertex group (sorted space)
    i_idx = np.repeat(np.arange(len(sv)), deg)
    within = np.arange(len(i_idx)) - np.repeat(np.cumsum(deg) - deg, deg)
    j_idx = np.repeat(starts, deg) + within
    fi = cf[order][i_idx]
    fj = cf[order][j_idx]
    cosmax = np.cos(np.radians(sharp_angle))
    ok = np.einsum("ij,ij->i", fn[fi], fn[fj]) >= cosmax
    acc = np.zeros((len(sv), 3))
    np.add.at(acc, i_idx[ok], fn[fj[ok]] * cw[order][j_idx[ok]][:, None])
    out = np.zeros((len(cv), 3))
    out[order] = acc
    out = normalize_rows(out)
    bad = np.linalg.norm(out, axis=1) < 0.5
    out[bad] = np.repeat(fn, 3, axis=0)[bad]
    return out.reshape(T, 3, 3)


def _from_corners(m: Mesh, cn, cuv) -> Mesh:
    """Rebuild vertex arrays from per-corner attributes, welding identical corners."""
    T = len(m.tris)
    cols = [m.tris.reshape(-1, 1).astype(np.float64)]
    ct = m.tint[m.tris] if m.tint is not None else None
    if cn is not None:
        cols.append(np.round(cn.reshape(-1, 3), 6))
    if cuv is not None:
        cols.append(cuv.reshape(-1, 2))
    if ct is not None:
        cols.append(ct.reshape(-1, 4))
    key = np.concatenate(cols, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    pos = m.verts[uniq[:, 0].astype(np.int64)]
    c = 1
    normals = uv = None
    if cn is not None:
        normals = normalize_rows(uniq[:, c:c + 3]); c += 3
    if cuv is not None:
        uv = uniq[:, c:c + 2]; c += 2
    tint = uniq[:, c:c + 4] if ct is not None else None
    return Mesh(pos, inv.reshape(T, 3), uv=uv, normals=normals, tri_mat=m.tri_mat, mats=m.mats,
                anchors=m.anchors, name=m.name, tint=tint)
