"""Group: a named assembly of Solids/Meshes/Groups with transforms (exported as a USD prim tree)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._util import GeomError, fmt_vec
from .base import BBox, Placeable


@dataclass
class Child:
    name: str
    obj: object  # Solid | Mesh | Group
    matrix: np.ndarray  # 4x4 placing obj inside the group
    tint: tuple | None = None  # per-instance colour multiplier (r, g, b); instancing is kept


class Group(Placeable):
    """Assembly. Children keep their own identity (separate USD prims / materials / instancing).

    g = Group("chair")
    g.add("seat", seat)
    g.add("leg", leg, at=[m1, m2, m3, m4])   # instanced: one mesh, four nodes (names leg_0..leg_3)
    """

    def __init__(self, name: str = "group", children=None, anchors=None):
        if isinstance(name, dict):          # Group({"seat": seat, "leg": leg})
            name, children = "group", name
        if not isinstance(name, str):
            raise GeomError(f"Group name must be a string, got {type(name).__name__}",
                            "Group('chair') or Group('chair', {'seat': seat, 'leg': leg}) or Group({...})")
        self.name = name
        self.children: list[Child] = []
        if isinstance(children, dict):
            for k, v in children.items():
                self.add(k, v)
        else:
            self.children = list(children or [])
        self.anchors = dict(anchors or {})
        self.allow: list[tuple[str, str]] = []  # intended overlaps (globs, relative to this group)
        self.clips: list = []     # animation clips (anim.Clip); node paths relative to this group
        self.skins: dict = {}     # child name -> anim.Skin (skinned Mesh child)
        self._piece = None        # cache key of the piece this group came from (provenance on export)
        self._inst = None         # (base Group, 4x4) when this is a rigidly moved copy: add() keeps the base's
                                  # own origin as the node pivot instead of baking the move into its children

    def _meta_from(self, src: "Group", piece: bool = True) -> "Group":
        """Copy what travels with an assembly through rigid copies: overlaps, clips, skins (and provenance)."""
        self.allow = list(getattr(src, "allow", []))
        self.clips = list(getattr(src, "clips", []))
        self.skins = dict(getattr(src, "skins", {}))
        if piece:
            self._piece = getattr(src, "_piece", None)
        return self

    def allow_overlap(self, a: str, b: str) -> "Group":
        """Declare an intended interpenetration between parts matching globs a and b (e.g. a tap driven into
        a stave). contacts() in this group and every parent assembly ignores it. Returns self."""
        self.allow.append((a, b))
        self._inst = None
        return self

    def add(self, name: str, obj, at=None, tint=None) -> "Group":
        """Add a child. `at` = 4x4 matrix, or a list of matrices for instances. Returns self.
        tint = colour multiplier (r, g, b) — or one per instance (e.g. rand.tints(n)) — for per-instance colour
        variation that keeps the mesh shared (stones, planks, leaves, bricks)."""
        from .solid import Solid
        from .mesh import Mesh
        if not isinstance(obj, (Solid, Mesh, Group)):
            raise GeomError(f"Group.add({name!r}): expected Solid/Mesh/Group, got {type(obj).__name__}")
        self._inst = self._piece = None     # an edited piece is this assembly's own geometry from now on
        if isinstance(obj, Group) and obj._inst is not None and obj._unchanged_since_move():
            base, M = obj._inst              # a moved/mated group: keep its own frame, place it with a node matrix
            obj = base
            if at is None:
                at = M
            elif isinstance(at, (list, tuple)) and len(at) and np.asarray(at[0]).shape == (4, 4):
                at = [np.asarray(a, float) @ M for a in at]
            else:
                at = np.asarray(at, float) @ M
        if any(c.name == name for c in self.children):
            raise GeomError(f"Group {self.name!r} already has a child named {name!r}", "use unique child names")
        many = isinstance(at, (list, tuple)) and len(at) and np.asarray(at[0]).shape == (4, 4)
        tints = None
        if tint is not None:
            t = np.asarray(tint, float)
            if t.ndim == 2:
                if not many or len(t) != len(at):
                    raise GeomError("Group.add: a list of tints needs one per instance matrix")
                tints = [tuple(map(float, x[:3])) for x in t]
            else:
                tints = tuple(map(float, t[:3]))
        if at is None:
            self.children.append(Child(name, obj, np.eye(4), tints if not isinstance(tints, list) else None))
        elif many:
            for i, m in enumerate(at):
                m = np.asarray(m, float)
                if not np.all(np.isfinite(m)):
                    raise GeomError(f"Group.add({name!r}): instance matrix {i} contains NaN/inf",
                                    "a placement query (height_at/drop) probably missed the surface")
                tt = tints[i] if isinstance(tints, list) else tints
                self.children.append(Child(f"{name}_{i}", obj, m, tt))
        else:
            m = np.asarray(at, dtype=float)
            if m.shape != (4, 4):
                raise GeomError("Group.add: `at` must be a 4x4 matrix or list of them",
                                "or just pass an already-moved object without `at`")
            self.children.append(Child(name, obj, m, tints if not isinstance(tints, list) else None))
        return self

    # ------------------------------------------------------------------ animation
    def animate(self, clip) -> "Group":
        """Attach an animation clip (anim.Clip; node paths relative to this group). Returns self.
        Exported as time-sampled USD nodes; evaluate it with pose(clip, t) for renders and probes."""
        from .anim import validate_clip
        validate_clip(self, clip)
        self.clips = [c for c in self.clips if c is not clip] + [clip]
        self._inst = self._piece = None
        return self

    def clip_names(self) -> list[str]:
        """Names of the clips on this group and its sub-groups."""
        from .anim import clip_names
        return clip_names(self)

    def pose(self, clip: str | None = None, t: float = 0.0) -> "Group":
        """Static copy posed at time t of a clip (skins deformed, hidden frames dropped) — render/probe that."""
        from .anim import pose
        return pose(self, clip, t)

    def skin(self, mesh: str, joints, weights=None, indices=None) -> "Group":
        """Skin the Mesh child `mesh` to joint nodes (paths in this group; empty Groups work as bones).
        weights: (n_verts, n_joints) dense, or (n_verts, 4) with indices=(n_verts, 4); None -> auto_weights.
        Exported as UsdSkel (a Skeleton, joint indices and weights); pose() deforms it. Returns self."""
        from ._modules import require
        from .anim import Skin, auto_weights, path_matrix
        from .mesh import Mesh
        require("rig", "Group.skin")
        c = next((c for c in self.children if c.name == mesh), None)
        if c is None or not isinstance(c.obj, Mesh):
            raise GeomError(f"Group.skin: {mesh!r} is not a Mesh child of {self.name!r}",
                            "skin a Mesh (solid.to_mesh()) added directly to this group")
        joints = list(joints)
        for j in joints:
            path_matrix(self, j)
        n = len(c.obj.verts)
        if weights is None:
            indices, weights = auto_weights(c.obj, self, joints, mesh_path=mesh)
        else:
            w = np.asarray(weights, float)
            if indices is None:
                if w.shape != (n, len(joints)):
                    raise GeomError(f"Group.skin: dense weights must be (n_verts={n}, n_joints={len(joints)}), "
                                    f"got {w.shape}")
                k = min(4, len(joints))
                indices = np.argsort(-w, axis=1)[:, :k]
                w = np.take_along_axis(w, indices, 1)
                if k < 4:
                    indices = np.pad(indices, ((0, 0), (0, 4 - k)))
                    w = np.pad(w, ((0, 0), (0, 4 - k)))
            weights = w
            indices = np.asarray(indices, np.int64)
            if weights.shape != (n, 4) or indices.shape != (n, 4):
                raise GeomError(f"Group.skin: weights/indices must be (n_verts={n}, 4)")
        s = weights.sum(1, keepdims=True)
        if np.any(s <= 0):
            raise GeomError("Group.skin: some vertices have no weight", "every vertex needs at least one influence")
        self.skins[mesh] = Skin.from_arrays(joints, indices, weights / s)
        self._inst = self._piece = None
        return self

    def child(self, name: str, local: bool = False):
        """Child with its placement in this group applied (local=False), or the raw child object as it was
        added, before its `at` matrix (local=True — use that as an instance source). Nested: 'a/b'."""
        head, _, rest = name.partition("/")
        for c in self.children:
            if c.name == head:
                if local and not rest:
                    return c.obj
                o = c.obj.transform(c.matrix) if not np.allclose(c.matrix, np.eye(4)) else c.obj
                return o.child(rest, local) if rest else o
        raise GeomError(f"group {self.name!r} has no child {head!r}",
                        f"children: {', '.join(c.name for c in self.children)}")

    def __getitem__(self, name: str):
        return self.child(name)

    def names(self) -> list[str]:
        return [c.name for c in self.children]

    def transform(self, m) -> "Group":
        m = np.asarray(m, dtype=float)
        g = Group(self.name, [Child(c.name, c.obj, m @ c.matrix, c.tint) for c in self.children],
                  self._anchors_transformed(m))
        g._meta_from(self)
        base, prev = self._inst if self._inst is not None and self._unchanged_since_move() else (self, np.eye(4))
        g._inst = (base, m @ prev)
        return g

    def _unchanged_since_move(self) -> bool:
        """The moved copy still has its base's children (neither was edited after the move)."""
        base, M = self._inst
        return len(base.children) == len(self.children) and all(
            a.name == b.name and a.obj is b.obj and np.allclose(M @ a.matrix, b.matrix)
            for a, b in zip(base.children, self.children))

    def remove(self, name: str) -> "Group":
        g = Group(self.name, [c for c in self.children if c.name != name], self.anchors)
        g._meta_from(self, piece=False)
        g.skins = {k: v for k, v in g.skins.items() if k != name}
        return g

    def flatten(self, prefix: str = "", matrix=None) -> list[tuple[str, object, np.ndarray]]:
        """[(path, Solid|Mesh, world_matrix)] for every leaf."""
        M = np.eye(4) if matrix is None else matrix
        out = []
        for c in self.children:
            path = f"{prefix}{c.name}"
            if isinstance(c.obj, Group):
                out.extend(c.obj.flatten(path + "/", M @ c.matrix))
            else:
                out.append((path, c.obj, M @ c.matrix))
        return out

    def flatten_tinted(self, prefix: str = "", matrix=None, tint=None):
        """[(path, Solid|Mesh, world_matrix, colour multiplier or None)] — tints compose down the tree."""
        M = np.eye(4) if matrix is None else matrix
        out = []
        for c in self.children:
            path = f"{prefix}{c.name}"
            t = tint
            if c.tint is not None:
                t = tuple(np.multiply(t, c.tint)) if t is not None else c.tint
            if isinstance(c.obj, Group):
                out.extend(c.obj.flatten_tinted(path + "/", M @ c.matrix, t))
            else:
                out.append((path, c.obj, M @ c.matrix, t))
        return out

    def leaves(self) -> list[tuple[str, object]]:
        """[(path, placed Solid|Mesh)] with transforms applied."""
        return [(p, o.transform(m) if not np.allclose(m, np.eye(4)) else o) for p, o, m in self.flatten()]

    @property
    def bbox(self) -> BBox:
        """Exact bounds of all leaves (transformed geometry, not transformed boxes)."""
        from .solid import Solid
        bb = None
        for _, o, m in self.flatten():
            if np.allclose(m, np.eye(4)):
                b = o.bbox
            elif isinstance(o, Solid):
                if o.m.is_empty():
                    continue
                r = o.m.transform(np.ascontiguousarray(m[:3, :4])).bounding_box()
                b = BBox(r[:3], r[3:])
            else:
                v = o.verts[np.unique(o.tris)] if len(o.tris) else o.verts
                if len(v) == 0:
                    continue
                v = v @ m[:3, :3].T + m[:3, 3]
                b = BBox(v.min(0), v.max(0))
            bb = b if bb is None else bb.union(b)
        return bb if bb is not None else BBox(np.zeros(3), np.zeros(3))

    @property
    def size(self):
        return self.bbox.size

    def merged(self):
        """Union of all solid leaves into one Solid (meshes are skipped)."""
        from .solid import Solid, union
        sol = [o for _, o in self.leaves() if isinstance(o, Solid)]
        return union(sol)

    def to_mesh(self, sharp_angle: float = 35.0):
        from .mesh import Mesh
        parts = []
        for _, o in self.leaves():
            parts.append(o if isinstance(o, Mesh) else o.to_mesh(sharp_angle))
        return Mesh.concat(parts, name=self.name)

    @property
    def materials(self):
        seen = {}
        for _, o, _ in self.flatten():
            for m in o.materials:
                seen.setdefault(m.name, m)
        return list(seen.values())

    def stats(self, digits: int = 4) -> dict:
        from .solid import Solid
        leaves = self.flatten()
        tris = 0
        for _, o, _ in leaves:
            tris += o.num_tris
        return {"type": "group", "bbox": self.bbox.describe(digits), "parts": len(leaves), "tris": tris,
                "children": [c.name for c in self.children], "materials": [m.name for m in self.materials]}

    def __repr__(self):
        return f"<Group {self.name!r} children={len(self.children)} size={fmt_vec(self.size)}>"
