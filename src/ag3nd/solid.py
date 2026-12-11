"""Solid: a watertight, manifold body (Manifold kernel) carrying UVs and per-region materials.

Every solid-producing operation is manifold by construction, so booleans never see bad input.
Vertex property layout (Manifold channels): x y z | nx ny nz | u v   (normals filled at export).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import manifold3d as m3
import numpy as np

from . import diag
from ._util import GeomError, fmt, fmt_vec, unit, vec3
from .base import BBox, Placeable
from .material import Material, material as _material

NUM_PROP = 8
UV = 6


@dataclass(frozen=True)
class Tag:
    material: Material
    has_uv: bool = True


def _flatten(objs) -> list:
    out = []
    for o in objs:
        if isinstance(o, (list, tuple)):
            out.extend(_flatten(o))
        elif o is not None:
            out.append(o)
    return out


class Solid(Placeable):
    """Closed manifold solid. Immutable geometry; transforms/booleans return new Solids.

    a | b  union      a - b  difference      a & b  intersection
    """

    __slots__ = ("m", "tags", "anchors", "name", "_inst", "shade", "_piece")

    def __init__(self, m: m3.Manifold, tags: dict[int, Tag] | None = None, anchors: dict | None = None,
                 name: str | None = None):
        self.m = m
        self.tags = dict(tags or {})
        self.anchors = dict(anchors or {})
        self.name = name
        self._inst = None   # (base Solid, 4x4) when this is a rigidly placed copy -> instanced on export
        self.shade = None   # per-object normal split angle (deg); None -> config.sharp_angle
        self._piece = None  # cache key of the piece this canonical geometry came from (provenance on export)

    # ------------------------------------------------------------------ construction
    @staticmethod
    def empty() -> "Solid":
        return Solid(m3.Manifold())

    @staticmethod
    def from_manifold(m: m3.Manifold, material=None, *, has_uv: bool = False) -> "Solid":
        """Wrap a raw manifold3d.Manifold (escape hatch). Gives it a fresh ID + material."""
        m = m.as_original()
        return Solid(m, {m.original_id(): Tag(_material(material), has_uv)})

    def _like(self, m: m3.Manifold, anchors=None) -> "Solid":
        out = Solid(m, self.tags, self.anchors if anchors is None else anchors, self.name)
        out.shade = self.shade
        return out

    # ------------------------------------------------------------------ transforms
    def transform(self, mat: np.ndarray) -> "Solid":
        mat = np.asarray(mat, dtype=float)
        out = self._like(self.m.transform(np.ascontiguousarray(mat[:3, :4])), self._anchors_transformed(mat))
        base, prev = self._inst if self._inst else (self, np.eye(4))
        out._inst = (base, mat @ prev)
        return out

    def shade_smooth(self, angle: float = 70.0) -> "Solid":
        """Normals split only at edges sharper than `angle` deg (renders/exports smoother). 0 = flat shading."""
        out = self._like(self.m)
        out._inst = self._inst
        out.shade = float(angle)
        return out

    def shade_flat(self) -> "Solid":
        return self.shade_smooth(0.0)

    def warp(self, fn) -> "Solid":
        """Move every vertex with a vectorized function fn((N,3) array) -> (N,3). Topology is unchanged,
        so refine() first if the deformation needs more resolution."""
        def f(p):
            out = np.asarray(fn(np.asarray(p)), dtype=float)
            if out.shape != np.shape(p):
                raise GeomError(f"warp function returned shape {out.shape}, expected {np.shape(p)}")
            return out
        out = self._like(self.m.warp_batch(f))
        if self.m.volume() > 0 and out.m.volume() < 0:
            diag.warn("warp turned the solid inside-out (the mapping mirrors space: negative volume); booleans with "
                      "it will silently do nothing", "use a non-mirroring map, or .mirror() explicitly afterwards")
        return out

    # ------------------------------------------------------------------ booleans
    def __or__(self, o):
        return union(self, o)

    def __add__(self, o):
        return union(self, o)

    def __sub__(self, o):
        return difference(self, o)

    def __and__(self, o):
        return intersection(self, o)

    # ------------------------------------------------------------------ materials
    def material(self, spec=None, **kw) -> "Solid":
        """Assign one material to the whole solid: 'steel', '#ff8800', (r,g,b), Material(...)."""
        mat = _material(spec, **kw)
        has_uv = all(t.has_uv for t in self.tags.values()) if self.tags else False
        m = self.m.as_original()
        out = Solid(m, {m.original_id(): Tag(mat, has_uv)}, self.anchors, self.name)
        out.shade = self.shade
        return out

    def recolor(self, mapping: dict) -> "Solid":
        """Replace materials by name: recolor({'default': 'steel'})."""
        tags = {}
        for k, t in self.tags.items():
            tags[k] = Tag(_material(mapping[t.material.name]), t.has_uv) if t.material.name in mapping else t
        out = Solid(self.m, tags, self.anchors, self.name)
        out.shade = self.shade
        return out

    @property
    def materials(self) -> list[Material]:
        seen = {}
        for t in self.tags.values():
            seen.setdefault(t.material.name, t.material)
        return list(seen.values())

    def named(self, name: str) -> "Solid":
        out = self._like(self.m)
        out.name = name
        out._inst = self._inst
        return out

    # ------------------------------------------------------------------ queries
    @property
    def bbox(self) -> BBox:
        if self.m.is_empty():
            return BBox(np.zeros(3), np.zeros(3))
        b = self.m.bounding_box()
        return BBox(b[:3], b[3:])

    @property
    def size(self) -> np.ndarray:
        return self.bbox.size

    @property
    def volume(self) -> float:
        return float(self.m.volume())

    @property
    def area(self) -> float:
        return float(self.m.surface_area())

    @property
    def genus(self) -> int:
        return int(self.m.genus())

    @property
    def num_tris(self) -> int:
        return int(self.m.num_tri())

    @property
    def num_verts(self) -> int:
        return int(self.m.num_vert())

    def is_empty(self) -> bool:
        return bool(self.m.is_empty())

    def components(self) -> list["Solid"]:
        """Disconnected pieces as separate solids (largest volume first)."""
        parts = [self._like(p) for p in self.m.decompose()]
        parts.sort(key=lambda s: -s.volume)
        return parts

    @property
    def num_components(self) -> int:
        return len(self.m.decompose())

    def stats(self, digits: int = 4) -> dict:
        bb = self.bbox
        return {
            "type": "solid",
            "bbox": bb.describe(digits),
            "volume": fmt(self.volume, digits),
            "area": fmt(self.area, digits),
            "tris": self.num_tris,
            "verts": self.num_verts,
            "components": self.num_components,
            "genus": self.genus,
            "manifold": self.m.status() == m3.Error.NoError,
            "materials": [m.name for m in self.materials],
        }

    def __repr__(self):
        if self.m.is_empty():
            return "<Solid empty>"
        return f"<Solid tris={self.num_tris} size={fmt_vec(self.size)} volume={fmt(self.volume)}>"

    # ------------------------------------------------------------------ refinement / smoothing
    def refine(self, n: int) -> "Solid":
        """Split every edge into n pieces (keeps shape; adds resolution for deformers)."""
        return self._like(self.m.refine(int(n)))

    def refine_to_length(self, length: float) -> "Solid":
        """Split edges until none is longer than `length` (m)."""
        return self._like(self.m.refine_to_length(float(length)))

    def smooth(self, *, sharp_angle: float = 60.0, edge_smoothness: float = 0.0, refine: int = 4) -> "Solid":
        """Subdivision-like smoothing: curved surface through the mesh. Edges sharper than sharp_angle stay
        creased (edge_smoothness 0..1 softens them). Good for organic shapes; shrinks/bulges slightly."""
        return self._like(self.m.smooth_out(sharp_angle, edge_smoothness).refine(int(refine)))

    def decimate(self, target_tris: int | None = None, *, ratio: float = 0.5) -> "Solid":
        """Quadric decimation to target_tris (or keep `ratio` of the triangles), welding first so the result stays
        a closed manifold. Single material (the main one); for SDF organics prefer sdf.mesh(target_tris=)."""
        from . import diag
        m = self.to_mesh().weld(1e-9).decimate(ratio, target_tris=target_tris)
        try:
            return m.to_solid()
        except GeomError:
            diag.warn("decimate(): the decimated mesh is not closed; using simplify() instead",
                      "use a larger target_tris, or simplify(tolerance)")
            return self.simplify(float(np.linalg.norm(self.bbox.size)) * 2e-3)

    def simplify(self, tolerance: float = 1e-4) -> "Solid":
        """Remove vertices that change the shape by less than tolerance (m)."""
        return self._like(self.m.simplify(float(tolerance)))

    # ------------------------------------------------------------------ cutting
    def trim(self, normal="+z", point=(0, 0, 0)) -> "Solid":
        """Keep only the part on the side the normal points to, of the plane through `point`."""
        n = unit(normal, "normal")
        off = float(np.dot(n, vec3(point, "point")))
        return self._like(self.m.trim_by_plane(tuple(n), off))

    def split(self, normal="+z", point=(0, 0, 0)) -> tuple["Solid", "Solid"]:
        """(front, back): parts on the normal side and the opposite side of the plane."""
        n = unit(normal, "normal")
        off = float(np.dot(n, vec3(point, "point")))
        a, b = self.m.split_by_plane(tuple(n), off)
        return self._like(a), self._like(b)

    def hull(self) -> "Solid":
        return self._like(self.m.hull())

    def offset(self, d: float) -> "Solid":
        """Approximate offset surface: d > 0 grows, d < 0 shrinks (m). Each vertex moves along a least-squares
        'miter' direction of its faces, so flat-faced parts offset exactly; curved parts approximately.
        Valid while |d| is smaller than the smallest feature (no self-intersection repair)."""
        from .deform import _solid_vertex_op
        dd = float(d)

        def f(p, n, tri):
            v0, v1, v2 = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            area = np.linalg.norm(fn, axis=1)
            ok = area > 1e-300
            fn = fn / np.maximum(area, 1e-300)[:, None]
            # angle weights per corner
            A = np.zeros((len(p), 3, 3))
            b = np.zeros((len(p), 3))
            P = p[tri]
            for k in range(3):
                e1 = P[:, (k + 1) % 3] - P[:, k]
                e2 = P[:, (k + 2) % 3] - P[:, k]
                c = np.einsum("ij,ij->i", e1, e2) / np.maximum(np.linalg.norm(e1, axis=1) *
                                                               np.linalg.norm(e2, axis=1), 1e-300)
                w = np.arccos(np.clip(c, -1, 1)) * ok
                np.add.at(A, tri[:, k], w[:, None, None] * fn[:, :, None] * fn[:, None, :])
                np.add.at(b, tri[:, k], (w * dd)[:, None] * fn)
            x = np.einsum("vij,vj->vi", np.linalg.pinv(A, rcond=1e-3), b)
            lim = 4 * abs(dd)
            L = np.linalg.norm(x, axis=1, keepdims=True)
            x = np.where(L > lim, x / np.maximum(L, 1e-300) * lim, x)
            return p + x
        return _solid_vertex_op(self, f)

    def shell(self, thickness: float, *, outward: bool = False) -> "Solid":
        """Hollow body with walls of `thickness` (inward by default). Open it with difference/pocket."""
        if outward:
            return self.offset(thickness) - self
        return self - self.offset(-thickness)

    def clean(self, min_volume: float | None = None) -> "Solid":
        """Drop tiny disconnected crumbs (default: components < 1e-4 of the largest volume)."""
        parts = self.m.decompose()
        if len(parts) <= 1:
            return self
        vols = [p.volume() for p in parts]
        thr = min_volume if min_volume is not None else 1e-4 * max(vols)
        keep = [p for p, vv in zip(parts, vols) if vv > thr]
        out = self._like(m3.Manifold.compose(keep) if keep else m3.Manifold())
        return out

    def keep_largest(self, n: int = 1) -> "Solid":
        """Keep only the n largest components (by volume)."""
        parts = sorted(self.m.decompose(), key=lambda p: -p.volume())[:n]
        return self._like(m3.Manifold.compose(parts) if parts else m3.Manifold())

    def symmetrize(self, axis: str = "x") -> "Solid":
        """Keep the +axis half and mirror it to the -axis side (model half, get a symmetric whole)."""
        n = vec3(axis)
        half = self.trim(n)
        return union(half, half.mirror(n))

    # ------------------------------------------------------------------ conversion
    def to_mesh(self, sharp_angle: float | None = None):
        """Indexed render/export mesh. sharp_angle: normal split angle (default: .shade or config)."""
        from .mesh import Mesh
        from ._util import config
        sa = sharp_angle if sharp_angle is not None else (self.shade if self.shade is not None else config.sharp_angle)
        return Mesh.from_solid(self, sharp_angle=sa)


# ====================================================================== booleans

def _check_solids(objs, op):
    for o in objs:
        if not isinstance(o, Solid):
            from .group import Group
            if isinstance(o, Group):
                raise GeomError(f"{op}: got a Group", "use group.merged() to turn it into a single Solid first")
            raise GeomError(f"{op}: expected Solid, got {type(o).__name__}",
                            "open Meshes cannot be used in booleans; build closed geometry or use mesh.to_solid()")


def _merge_tags(objs) -> dict:
    tags = {}
    for o in objs:
        tags.update(o.tags)
    return tags


def main_material(s: "Solid") -> Material:
    """The solid's primary material: first non-default material (booleans keep the target's first)."""
    for t in s.tags.values():
        if t.material.name != "default":
            return t.material
    for t in s.tags.values():
        return t.material
    return _material(None)


def _inherit(cutter: "Solid", mat: Material) -> "Solid":
    """Cutter regions without an explicit material take the target's material (cut faces match)."""
    if not any(t.material.name == "default" for t in cutter.tags.values()):
        return cutter
    tags = {k: (Tag(mat, t.has_uv) if t.material.name == "default" else t) for k, t in cutter.tags.items()}
    return Solid(cutter.m, tags, cutter.anchors, cutter.name)


def union(*objs) -> Solid:
    """Union of solids (accepts lists). Disjoint inputs are allowed (the result has several components)."""
    objs = _flatten(objs)
    if not objs:
        return Solid.empty()
    _check_solids(objs, "union")
    if len(objs) == 1:
        return objs[0]
    mm = main_material(objs[0])
    objs = [objs[0]] + [_inherit(o, mm) for o in objs[1:]]
    m = m3.Manifold.batch_boolean([o.m for o in objs], m3.OpType.Add)
    anchors = {}
    for o in reversed(objs):
        anchors.update(o.anchors)
    out = Solid(m, _merge_tags(objs), anchors, objs[0].name)
    out.shade = objs[0].shade
    return out


def _bbox_overlap(a: Solid, b: Solid, tol: float = 0.0) -> bool:
    A, B = a.bbox, b.bbox
    return bool(np.all(A.min <= B.max + tol) and np.all(B.min <= A.max + tol))


def difference(a: Solid, *cutters) -> Solid:
    """a minus every cutter. Warns when a cutter misses `a` entirely (a common placement mistake)."""
    cutters = _flatten(cutters)
    _check_solids([a] + cutters, "difference")
    if not cutters:
        return a
    for i, c in enumerate(cutters):
        if not c.is_empty() and not _bbox_overlap(a, c):
            diag.warn(f"difference: cutter #{i} {fmt_vec(c.bbox.center)} does not touch the target "
                      f"(target bbox {fmt_vec(a.bbox.min)}..{fmt_vec(a.bbox.max)})",
                      "check the cutter position/units; it has no effect")
    mm = main_material(a)
    cutters = [_inherit(c, mm) for c in cutters]
    _coplanar_check(a, cutters)
    m = m3.Manifold.batch_boolean([a.m] + [c.m for c in cutters], m3.OpType.Subtract)
    if m.is_empty() and not a.is_empty():
        diag.warn("difference removed everything", "the cutter fully contains the target; check sizes")
    out = Solid(m, _merge_tags([a] + cutters), a.anchors, a.name)
    out.shade = a.shade
    return out


def _coplanar_check(a: "Solid", cutters) -> None:
    """Warn when a cutter's bbox face lies exactly on the target's bbox face (zero-thickness skins / z-fighting)."""
    A = a.bbox
    span = float(np.max(A.size)) or 1.0
    eps = 1e-7 * span
    for i, c in enumerate(cutters):
        if c.is_empty():
            continue
        C = c.bbox
        for ax, nm in enumerate("xyz"):
            for side, (ca, cc) in enumerate(((A.min[ax], C.min[ax]), (A.max[ax], C.max[ax]))):
                if abs(ca - cc) < eps and C.size[ax] > eps:
                    other = [k for k in range(3) if k != ax]
                    if all(C.min[k] < A.max[k] and C.max[k] > A.min[k] for k in other):
                        diag.warn(f"difference: cutter #{i} face is flush with the target's {nm}_{'max' if side else 'min'}"
                                  f" face at {nm}={ca:.6g}", "extend the cutter past the surface (e.g. +1 mm) to avoid a"
                                  " zero-thickness skin")
                        return


def intersection(*objs) -> Solid:
    objs = _flatten(objs)
    _check_solids(objs, "intersection")
    if len(objs) == 1:
        return objs[0]
    mm = main_material(objs[0])
    objs = [objs[0]] + [_inherit(o, mm) for o in objs[1:]]
    m = m3.Manifold.batch_boolean([o.m for o in objs], m3.OpType.Intersect)
    if m.is_empty() and not _QUIET_EMPTY:
        diag.warn("intersection is empty", "the inputs do not overlap; check their positions (overlap(a, b) checks quietly)")
    out = Solid(m, _merge_tags(objs), objs[0].anchors, objs[0].name)
    out.shade = objs[0].shade
    return out


_QUIET_EMPTY = False


def hull(*objs, points=None) -> Solid:
    """Convex hull of solids and/or a point cloud."""
    objs = _flatten(objs)
    ms = [o.m for o in objs]
    if points is not None:
        ms.append(m3.Manifold.hull_points(np.asarray(points, dtype=float)))
    if not ms:
        raise GeomError("hull needs solids or points")
    m = m3.Manifold.batch_hull(ms) if len(ms) > 1 else ms[0].hull()
    mat = objs[0].materials[0] if objs and objs[0].materials else None
    return Solid.from_manifold(m, mat)


# ====================================================================== builder

def _edge_report(tris: np.ndarray, verts: np.ndarray) -> str:
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    open_e = u[cnt == 1]
    nm = u[cnt > 2]
    parts = []
    if len(open_e):
        parts.append(f"{len(open_e)} open (boundary) edges, e.g. near {fmt_vec(verts[open_e[0, 0]])}")
    if len(nm):
        parts.append(f"{len(nm)} non-manifold edges (shared by >2 triangles), e.g. near {fmt_vec(verts[nm[0, 0]])}")
    return "; ".join(parts) or "edge topology looks closed (maybe inconsistent winding)"


def solid_from_arrays(verts, tris, *, uv=None, corner_uv=None, material=None, name: str | None = None,
                      weld_tol: float | None = None) -> Solid:
    """Build a Solid from an indexed triangle mesh (CCW = outward). Vertices shared by index.

    uv: per-vertex (V,2); corner_uv: per-corner (T,3,2) for UV seams (vertices get split automatically).
    weld_tol: merge positions closer than this first (use when the arrays have duplicated seam vertices).
    """
    v = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
    t = np.ascontiguousarray(np.asarray(tris, dtype=np.int64))
    if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3:
        raise GeomError(f"bad mesh arrays: verts {v.shape}, tris {t.shape}", "need verts (V,3) and tris (T,3)")
    if weld_tol:
        v, t = weld(v, t, weld_tol)
        if corner_uv is None and uv is not None:
            raise GeomError("per-vertex uv cannot be combined with weld_tol", "pass corner_uv instead")
    # drop degenerate (repeated-index) triangles
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    if corner_uv is not None:
        corner_uv = np.asarray(corner_uv, dtype=np.float64)[ok]
    t = t[ok]
    if corner_uv is not None:
        key = np.concatenate([t.reshape(-1, 1).astype(np.float64), corner_uv.reshape(-1, 2)], axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        pos_idx = uniq[:, 0].astype(np.int64)
        props = np.zeros((len(uniq), NUM_PROP), dtype=np.float64)
        props[:, :3] = v[pos_idx]
        props[:, UV:UV + 2] = uniq[:, 1:3]
        tri_p = inv.reshape(-1, 3)
        # merge vectors: every prop-vert -> first prop-vert with the same position index
        first = np.full(len(v), -1, dtype=np.int64)
        order = np.arange(len(uniq))[::-1]
        first[pos_idx[order]] = order
        mf = np.nonzero(first[pos_idx] != np.arange(len(uniq)))[0]
        mt = first[pos_idx[mf]]
        mesh = m3.Mesh64(props, tri_p.astype(np.uint64), mf.astype(np.uint64), mt.astype(np.uint64))
        has_uv = True
    else:
        props = np.zeros((len(v), NUM_PROP), dtype=np.float64)
        props[:, :3] = v
        has_uv = uv is not None
        if uv is not None:
            props[:, UV:UV + 2] = np.asarray(uv, dtype=np.float64)
        mesh = m3.Mesh64(props, t.astype(np.uint64))
    man = m3.Manifold(mesh)
    if man.status() != m3.Error.NoError:
        raise GeomError(f"generated surface is not a closed manifold ({man.status().name}): "
                        f"{_edge_report(t, v)}",
                        "the profile/path may be degenerate or self-touching; for open surfaces use a Mesh")
    if man.volume() < 0:
        return solid_from_arrays(v, t[:, ::-1], uv=uv, corner_uv=None if corner_uv is None else corner_uv[:, ::-1],
                                 material=material, name=name)
    man = man.as_original() if man.original_id() < 0 else man
    return Solid(man, {man.original_id(): Tag(_material(material), has_uv)}, None, name)


def weld(verts: np.ndarray, tris: np.ndarray, tol: float = 1e-9, *, return_rep: bool = False):
    """Merge vertices closer than tol. Returns (verts, tris) with remapped indices (+ rep: new vertex -> the
    original vertex it was taken from, with return_rep=True)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(verts).query_pairs(tol, output_type="ndarray")
    n = len(verts)
    if len(pairs) == 0:
        return (verts, tris, np.arange(n)) if return_rep else (verts, tris)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    # representative = first vertex of each label
    rep = np.full(lab.max() + 1, -1)
    rep[lab[::-1]] = np.arange(n)[::-1]
    newv = verts[rep]
    return (newv, lab[tris], rep) if return_rep else (newv, lab[tris])


def mesh_arrays(s: Solid, sharp_angle: float = 35.0):
    """(positions, tris, normals, uv, tri_ids, uv_valid, tint) from a Solid with normals split at sharp edges.
    tint: (V,4) vertex-colour layer (r, g, b, weight) or None when the solid was never tinted.

    Normals are computed in numpy from welded positions (angle-weighted, split above sharp_angle)."""
    from .mesh import corner_normals
    if s.m.is_empty():
        z = np.zeros((0, 3))
        return z, np.zeros((0, 3), np.int64), z, np.zeros((0, 2)), np.zeros(0, np.int64), np.zeros(0, bool), None
    mg = s.m.to_mesh64()
    vp = np.asarray(mg.vert_properties, dtype=np.float64)
    tv = np.asarray(mg.tri_verts, dtype=np.int64)
    pos = vp[:, :3]
    uv = vp[:, UV:UV + 2] if vp.shape[1] >= UV + 2 else np.zeros((len(vp), 2))
    canon = np.arange(len(vp))
    mf = np.asarray(mg.merge_from_vert, dtype=np.int64)
    mt = np.asarray(mg.merge_to_vert, dtype=np.int64)
    if len(mf):
        canon[mf] = mt
    cn = corner_normals(pos, canon[tv], sharp_angle)  # (T,3,3)
    key = np.concatenate([tv.reshape(-1, 1).astype(np.float64), np.round(cn.reshape(-1, 3), 5)], axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    src = uniq[:, 0].astype(np.int64)
    pos2, uv2 = pos[src], uv[src]
    tint = vp[src, 8:12] if vp.shape[1] >= 12 and np.any(vp[:, 11] > 0) else None
    nrm = uniq[:, 1:4]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    tv2 = inv.reshape(-1, 3)
    ri = np.asarray(mg.run_index, dtype=np.int64)
    rid = np.asarray(mg.run_original_id, dtype=np.int64)
    tri_ids = np.repeat(rid, np.diff(ri) // 3) if len(rid) else np.zeros(len(tv), np.int64)
    if len(tri_ids) != len(tv):
        tri_ids = np.resize(tri_ids, len(tv))
    if len(tri_ids):
        uids, inv2 = np.unique(tri_ids, return_inverse=True)
        flags = np.array([s.tags[int(i)].has_uv if int(i) in s.tags else False for i in uids], dtype=bool)
        uv_valid = flags[inv2.reshape(-1)]
    else:
        uv_valid = np.zeros(0, bool)
    return pos2, tv2, nrm, uv2, tri_ids, uv_valid, tint
