"""Shared placement machinery: anchors, bounding boxes and transform helpers for Solid/Mesh/Group."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._util import (GeomError, X, Z, Y, apply_m, apply_m_dir, any_perp, fmt_vec, m_mirror, m_rotate, m_scale,
                    m_translate, rot_align, m_rot, unit, vec3)


@dataclass(frozen=True)
class Anchor:
    """A named attachment frame: position, outward normal, and an 'up' reference perpendicular to it."""
    pos: np.ndarray
    normal: np.ndarray
    up: np.ndarray

    @staticmethod
    def make(pos, normal="+z", up=None) -> "Anchor":
        p = vec3(pos, "anchor pos")
        n = unit(normal, "anchor normal")
        if up is None:
            u = Z - np.dot(Z, n) * n
            if np.linalg.norm(u) < 1e-6:
                u = Y - np.dot(Y, n) * n
        else:
            u = vec3(up, "anchor up")
            u = u - np.dot(u, n) * n
            if np.linalg.norm(u) < 1e-9:
                u = any_perp(n)
        return Anchor(p, n, u / np.linalg.norm(u))

    def transformed(self, m: np.ndarray) -> "Anchor":
        p = apply_m(m, self.pos[None])[0]
        # normals transform with inverse-transpose; for rigid+uniform scale this equals the rotation
        lin = m[:3, :3]
        try:
            nt = np.linalg.inv(lin).T
        except np.linalg.LinAlgError:
            nt = lin
        n = nt @ self.normal
        u = lin @ self.up
        n /= max(np.linalg.norm(n), 1e-300)
        u = u - np.dot(u, n) * n
        u /= max(np.linalg.norm(u), 1e-300)
        return Anchor(p, n, u)

    @property
    def right(self) -> np.ndarray:
        """In-plane 'right' axis: what you see as +x when looking AT the face from outside with `up` up."""
        return np.cross(self.up, self.normal)

    def frame(self) -> np.ndarray:
        """4x4 face frame, columns (right, up, normal, pos): local x=right, y=up, z=out of the face.
        Profiles/objects authored in this local space land on the face (see place_on, pocket, emboss)."""
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = self.right, self.up, self.normal, self.pos
        return m

    def at(self, u: float = 0.0, v: float = 0.0, w: float = 0.0) -> "Anchor":
        """Anchor shifted in its own face coordinates: u along right, v along up, w along the normal."""
        return Anchor(self.pos + u * self.right + v * self.up + w * self.normal, self.normal, self.up)

    def offset(self, d: float) -> "Anchor":
        """Anchor moved by d along its normal."""
        return Anchor(self.pos + d * self.normal, self.normal, self.up)

    def flipped(self) -> "Anchor":
        """Same point, opposite normal (same up)."""
        return Anchor(self.pos, -self.normal, self.up)

    def describe(self, digits=4) -> dict:
        return {"pos": fmt_vec(self.pos, digits), "normal": fmt_vec(self.normal, 3), "up": fmt_vec(self.up, 3)}

    def __repr__(self):
        return f"Anchor(pos={fmt_vec(self.pos)}, normal={fmt_vec(self.normal, 3)}, up={fmt_vec(self.up, 3)})"


class BBox:
    """Axis-aligned bounding box with readable accessors: bb.min, bb.max, bb.size, bb.center,
    bb.x_min ... bb.z_max, bb.top/bottom (z), bb.corners()."""

    __slots__ = ("min", "max")

    def __init__(self, lo, hi):
        self.min = np.asarray(lo, dtype=float)
        self.max = np.asarray(hi, dtype=float)

    @property
    def size(self):
        return self.max - self.min

    @property
    def center(self):
        return (self.max + self.min) / 2

    x_min = property(lambda s: float(s.min[0]))
    y_min = property(lambda s: float(s.min[1]))
    z_min = property(lambda s: float(s.min[2]))
    x_max = property(lambda s: float(s.max[0]))
    y_max = property(lambda s: float(s.max[1]))
    z_max = property(lambda s: float(s.max[2]))
    top = z_max
    bottom = z_min

    def corners(self) -> np.ndarray:
        lo, hi = self.min, self.max
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def union(self, o: "BBox") -> "BBox":
        return BBox(np.minimum(self.min, o.min), np.maximum(self.max, o.max))

    def transformed(self, m) -> "BBox":
        c = apply_m(m, self.corners())
        return BBox(c.min(0), c.max(0))

    def is_empty(self) -> bool:
        return bool(np.any(self.max < self.min))

    def describe(self, digits=4) -> dict:
        return {"min": fmt_vec(self.min, digits), "max": fmt_vec(self.max, digits), "size": fmt_vec(self.size, digits)}

    def __repr__(self):
        return f"BBox(min={fmt_vec(self.min)}, max={fmt_vec(self.max)}, size={fmt_vec(self.size)})"

    def __iter__(self):
        yield self.min
        yield self.max


_BBOX_ANCHORS = {
    "top": (2, 1, "+z", "+y"), "bottom": (2, 0, "-z", "+y"),
    "right": (0, 1, "+x", "+z"), "left": (0, 0, "-x", "+z"),
    "back": (1, 1, "+y", "+z"), "front": (1, 0, "-y", "+z"),
}


class Placeable:
    """Mixin: subclasses implement transform(m) and bbox; anchors in self.anchors (dict)."""

    anchors: dict

    def transform(self, m: np.ndarray):  # pragma: no cover
        raise NotImplementedError

    @property
    def bbox(self) -> BBox:  # pragma: no cover
        raise NotImplementedError

    # -- basic transforms (all return new objects)
    def move(self, x=0.0, y=0.0, z=0.0):
        """Translate. move(0.1, 0, 0) or move((0.1, 0, 0))."""
        if not np.isscalar(x) or isinstance(x, str):
            return self.transform(m_translate(x))
        return self.transform(m_translate((x, y, z)))

    translate = move

    def rotate(self, x: float = 0.0, y: float = 0.0, z: float = 0.0, *, axis=None, angle=None, about=None):
        """Rotate in degrees: rotate(z=90) or rotate(axis='x', angle=30, about=(0,0,1)).
        x/y/z are applied in order X, then Y, then Z (world axes). about defaults to the origin."""
        return self.transform(m_rotate(x, y, z, axis=axis, angle=angle, about=about))

    def scale(self, s, about=None):
        """Scale uniformly (number) or per axis (sx, sy, sz). about=point to scale around (default origin)."""
        m = m_scale(s)
        if about is not None:
            p = vec3(about, "about")
            m = m_translate(p) @ m @ m_translate(-p)
        return self.transform(m)

    def mirror(self, normal="x", origin=(0, 0, 0)):
        """Mirror across the plane through origin with given normal. mirror('x') maps x -> -x."""
        return self.transform(m_mirror(normal, origin))

    def align(self, src, dst, about=None):
        """Rotate so local direction src points along dst (e.g. align('z', 'x') lays a Z-up cylinder along X)."""
        return self.transform(m_rot(rot_align(src, dst), about))

    def at(self, *, x=None, y=None, z=None, x_min=None, x_max=None, y_min=None, y_max=None, z_min=None,
           z_max=None):
        """Translate so the bounding box hits targets: at(x=0, y=0, z_min=0) centers XY and sits on the floor."""
        bb = self.bbox
        d = np.zeros(3)
        for i, (c, lo, hi) in enumerate(((x, x_min, x_max), (y, y_min, y_max), (z, z_min, z_max))):
            given = [v is not None for v in (c, lo, hi)]
            if sum(given) > 1:
                raise GeomError("at(): give only one target per axis", "e.g. at(z_min=0) or at(z=0.5), not both")
            if c is not None:
                d[i] = c - bb.center[i]
            elif lo is not None:
                d[i] = lo - bb.min[i]
            elif hi is not None:
                d[i] = hi - bb.max[i]
        return self.move(d)

    def center(self, axes: str = "xyz"):
        """Move the bbox center to the origin along the given axes."""
        return self.at(**{a: 0.0 for a in axes})

    def on_floor(self):
        """Move so the lowest point sits at z=0."""
        return self.at(z_min=0.0)

    # -- anchors
    def add_anchor(self, name: str, pos, normal="+z", up=None):
        """Attach a named anchor (outward normal + up). pos may also be an Anchor. Returns self (chaining).
        up=None derives up = world +Z projected onto the face plane (+Y if the normal is vertical)."""
        self.anchors[name] = pos if isinstance(pos, Anchor) else Anchor.make(pos, normal, up)
        return self

    def face(self, name: str) -> Anchor:
        """Alias of anchor(): bbox faces top/bottom/left/right/front/back with a defined right/up frame."""
        return self.anchor(name)

    def place_on(self, anchor: "Anchor", *, u: float = 0.0, v: float = 0.0, spin: float = 0.0, offset: float = 0.0):
        """Map this object from FACE-LOCAL coords (x = right, y = up, z = out of the face) onto an anchor/face.
        Build bolts, vents, plates around the origin with +Z as 'outward', then:
            bolt.place_on(crate.face("front"), u=0.2, v=-0.1)
        u/v shift along the face's right/up, offset along its normal, spin rotates about the normal (deg)."""
        if not isinstance(anchor, Anchor):
            raise GeomError("place_on needs an Anchor", "e.g. target.face('front') or target.anchor('mount')")
        m = anchor.at(u, v, offset).frame()
        if spin:
            m = m @ m_rotate(z=spin)
        return self.transform(m)

    def orient(self, *, x=None, y=None, z=None, about=None):
        """Rotate so the object's local axes point along world directions. Give two axes for a fully defined
        rotation (e.g. orient(z="x", x="y") lays local Z along world X and local X along world Y), or one
        for the minimal rotation (same as align)."""
        given = {k: unit(v, k) for k, v in (("x", x), ("y", y), ("z", z)) if v is not None}
        if not given:
            return self
        if len(given) == 1:
            k, v = next(iter(given.items()))
            return self.align({"x": X, "y": Y, "z": Z}[k], v, about=about)
        cols = dict(given)
        keys = list(cols)
        a, b = keys[0], keys[1]
        va = cols[a]
        vb = cols[b] - np.dot(cols[b], va) * va
        if np.linalg.norm(vb) < 1e-9:
            raise GeomError("orient: the two target directions are parallel")
        vb /= np.linalg.norm(vb)
        cols[b] = vb
        order = "xyz"
        missing = next(c for c in order if c not in cols)
        # right-handed completion
        if missing == "z":
            cols["z"] = np.cross(cols["x"], cols["y"])
        elif missing == "x":
            cols["x"] = np.cross(cols["y"], cols["z"])
        else:
            cols["y"] = np.cross(cols["z"], cols["x"])
        R = np.column_stack([cols["x"], cols["y"], cols["z"]])
        return self.transform(m_rot(R, about))

    def span(self, a: str | Anchor, b: str | Anchor, p1, p2, *, up=None):
        """Rigidly place the object so anchor a sits at p1 and the a->b direction points at p2 (pistons,
        braces, cables). Does not stretch: compare measure(a, b) with |p2 - p1| yourself."""
        A = a if isinstance(a, Anchor) else self.anchor(a)
        B = b if isinstance(b, Anchor) else self.anchor(b)
        P1 = p1.pos if isinstance(p1, Anchor) else vec3(p1)
        P2 = p2.pos if isinstance(p2, Anchor) else vec3(p2)
        d0 = B.pos - A.pos
        if np.linalg.norm(d0) < 1e-12 or np.linalg.norm(P2 - P1) < 1e-12:
            raise GeomError("span: anchors or target points coincide")
        R = rot_align(d0, P2 - P1)
        if up is not None:
            # roll about the axis so the object's +Z (after R) is as close as possible to `up`
            axis = unit(P2 - P1)
            cur = R @ Z
            cur = cur - np.dot(cur, axis) * axis
            want = vec3(up) - np.dot(vec3(up), axis) * axis
            if np.linalg.norm(cur) > 1e-9 and np.linalg.norm(want) > 1e-9:
                cur, want = cur / np.linalg.norm(cur), want / np.linalg.norm(want)
                ang = np.degrees(np.arctan2(np.dot(np.cross(cur, want), axis), np.dot(cur, want)))
                R = m_rotate(axis=axis, angle=ang)[:3, :3] @ R
        m = m_rot(R)
        m[:3, 3] = P1 - R @ A.pos
        return self.transform(m)

    def anchor(self, name: str) -> Anchor:
        """Get an anchor. Built-in bbox anchors always exist: top, bottom, left, right, front, back, center."""
        if name in self.anchors:
            return self.anchors[name]
        if "/" in name:
            child, rest = name.split("/", 1)
            if hasattr(self, "child"):
                return self.child(child).anchor(rest)  # type: ignore[attr-defined]
        if name in _BBOX_ANCHORS or name == "center":
            bb = self.bbox
            if name == "center":
                return Anchor.make(bb.center, "+z", "+y")
            ax, side, n, u = _BBOX_ANCHORS[name]
            p = bb.center.copy()
            p[ax] = bb.max[ax] if side else bb.min[ax]
            return Anchor.make(p, n, u)
        avail = sorted(self.anchors) + ["top", "bottom", "left", "right", "front", "back", "center"]
        raise GeomError(f"no anchor named {name!r}", f"available: {', '.join(avail)}")

    def mate(self, my_anchor: str | Anchor, to: Anchor | np.ndarray, *, gap: float = 0.0, spin: float = 0.0,
             flip: bool = True, slide: bool = False):
        """Rotate+move so my anchor sits on the target anchor: normals facing each other (flip=True) and
        ups aligned. gap: distance along the target normal. spin: extra rotation in degrees about the target
        normal, right-hand rule (positive = counter-clockwise when looking at the target face from outside).
        flip=False makes the normals point the same way (hinge chains: give both joint anchors the pin
        axis as normal, then spin = joint angle).
        slide=True only fixes orientation and the distance along the target normal (the object keeps its
        position within the target plane): "put the bookshelf against that wall, wherever it is now".
        """
        a = my_anchor if isinstance(my_anchor, Anchor) else self.anchor(my_anchor)
        if not isinstance(to, Anchor):
            return self.snap(a, to)
        tn = -to.normal if flip else to.normal
        # rotation taking (a.normal, a.up) -> (tn, to.up)
        src = np.column_stack([a.normal, a.up, np.cross(a.normal, a.up)])
        up_t = to.up - np.dot(to.up, tn) * tn
        if np.linalg.norm(up_t) < 1e-9:
            up_t = any_perp(tn)
        up_t /= np.linalg.norm(up_t)
        dst = np.column_stack([tn, up_t, np.cross(tn, up_t)])
        R = dst @ src.T
        m = m_rot(R)
        if spin:
            m = m_rotate(axis=to.normal, angle=spin) @ m
        moved_pos = apply_m(m, a.pos[None])[0]
        target = to.pos + gap * to.normal
        delta = target - moved_pos
        if slide:
            delta = np.dot(delta, to.normal) * to.normal
        m = m_translate(delta) @ m
        return self.transform(m)

    def local_face(self, name: str) -> Anchor:
        """Like face(), but from the object's OWN box before it was rotated/placed (oriented box): a wall rotated
        90° still has its 'back' on its original back side. Falls back to face() when the history is unknown."""
        inst = getattr(self, "_inst", None)
        if inst is None:
            return self.anchor(name)
        base, T = inst
        return base.anchor(name).transformed(T)

    def snap(self, my_anchor: str | Anchor, to) -> "Placeable":
        """Translate only, so my anchor's position lands on `to` (a point or an Anchor)."""
        a = my_anchor if isinstance(my_anchor, Anchor) else self.anchor(my_anchor)
        p = to.pos if isinstance(to, Anchor) else vec3(to, "target")
        return self.move(p - a.pos)

    def _anchors_transformed(self, m) -> dict:
        return {k: v.transformed(m) for k, v in self.anchors.items()}
