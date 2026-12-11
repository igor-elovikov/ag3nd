"""Animation as data: clips of keyframes on node paths, posing at a time t, skins and flipbooks.

A clip is attached to a Group and names its nodes by path relative to that group ('door_L', 'arm/forearm').
Every delta is applied in the node's OWN frame (the frame the part was built in, pivot at its origin):

    node(t) = child_matrix @ translate(move(t)) @ rotate(axis, angle(t)) @ scale(scale(t))

so a part built around its joint turns about the joint. The export writes time-sampled USD nodes;
`Group.pose(clip, t)` evaluates the same data into a static Group for renders, probes and contacts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._util import GeomError

_AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}
_MAX_ROT_STEP = 60.0   # deg between export samples, so slerp follows the authored rotation
_FLIPBOOK_CAP = 240


def _axis(a) -> np.ndarray:
    if isinstance(a, str):
        if a.lower() not in _AXES:
            raise GeomError(f"unknown axis {a!r}", "use 'x', 'y', 'z', '-x', '-y', '-z' or a 3-vector")
        return np.array(_AXES[a.lower()], float)
    v = np.asarray(a, float).reshape(3)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise GeomError("rotation axis has zero length")
    return v / n


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    x, y, z = axis
    a = np.radians(deg)
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    M = np.eye(4)
    M[:3, :3] = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                 [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                 [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]
    return M


@dataclass
class Track:
    path: str
    kind: str                 # rotate | move | scale | visible | xform
    times: np.ndarray
    values: np.ndarray        # rotate: (n,) deg; move/scale: (n, 3); visible: (n,) 0/1;
                              # xform: (n, 10) translate, quaternion xyzw, scale (read back from time-sampled USD)
    axis: np.ndarray | None = None
    interp: str = "linear"    # linear | step

    def at(self, t: float):
        ts, vs = self.times, self.values
        if self.interp == "step" or len(ts) == 1:
            i = int(np.searchsorted(ts, t, side="right")) - 1
            return vs[max(i, 0)]
        if vs.ndim == 1:
            return float(np.interp(t, ts, vs))
        return np.array([np.interp(t, ts, vs[:, k]) for k in range(vs.shape[1])])

    def to_dict(self) -> dict:
        d = {"path": self.path, "kind": self.kind, "times": self.times.tolist(), "values": self.values.tolist(),
             "interp": self.interp}
        if self.axis is not None:
            d["axis"] = self.axis.tolist()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Track":
        return Track(d["path"], d["kind"], np.asarray(d["times"], float), np.asarray(d["values"], float),
                     None if d.get("axis") is None else np.asarray(d["axis"], float), d.get("interp", "linear"))


@dataclass
class Clip:
    """A named animation clip: keyframes per node path. Build it, then `group.animate(clip)`.

    door = Clip("open").rotate("door_L", [(0, 0), (1.5, 95)], axis="z")
    piston = Clip("cycle").move("rod", [(0, (0, 0, 0)), (0.5, (0, 0, 0.12)), (1, (0, 0, 0))])
    """
    name: str
    loop: bool = True
    tracks: list = field(default_factory=list)

    @staticmethod
    def _interp(interp: str) -> str:
        if interp not in ("linear", "step"):
            raise GeomError(f"interp {interp!r}", "use 'linear' or 'step' (add keys for easing)")
        return interp

    def _keys(self, keys, width: int | None):
        if not keys:
            raise GeomError(f"clip {self.name!r}: a track needs at least one key (time, value)")
        ks = sorted(((float(t), v) for t, v in keys), key=lambda kv: kv[0])
        ts = np.array([t for t, _ in ks])
        if np.any(np.diff(ts) <= 0):
            raise GeomError(f"clip {self.name!r}: key times must be distinct", f"got {ts.tolist()}")
        if width is None:
            vs = np.array([float(v) for _, v in ks])
        else:
            vs = np.array([np.broadcast_to(np.asarray(v, float), (width,)) for _, v in ks])
        return ts, vs

    def rotate(self, path: str, keys, axis="z", interp: str = "linear") -> "Clip":
        """Rotation in degrees about `axis` of the node's own frame, through its origin (the pivot)."""
        ts, vs = self._keys(keys, None)
        self.tracks.append(Track(path, "rotate", ts, vs, _axis(axis), self._interp(interp)))
        return self

    def move(self, path: str, keys, interp: str = "linear") -> "Clip":
        """Translation offsets (dx, dy, dz) in the node's own frame (a piston rod along its own axis)."""
        ts, vs = self._keys(keys, 3)
        self.tracks.append(Track(path, "move", ts, vs, None, self._interp(interp)))
        return self

    def scale(self, path: str, keys, interp: str = "linear") -> "Clip":
        """Scale factors (s or (sx, sy, sz)) in the node's own frame."""
        ts, vs = self._keys(keys, 3)
        self.tracks.append(Track(path, "scale", ts, vs, None, self._interp(interp)))
        return self

    def visible(self, path: str, keys) -> "Clip":
        """Show/hide a node: [(t, True|False)], stepped (exported as USD visibility)."""
        ts, vs = self._keys([(t, 1.0 if v else 0.0) for t, v in keys], None)
        self.tracks.append(Track(path, "visible", ts, vs, None, "step"))
        return self

    @property
    def duration(self) -> float:
        return max((float(tr.times[-1]) for tr in self.tracks), default=0.0)

    def paths(self) -> list[str]:
        out = []
        for tr in self.tracks:
            if tr.path not in out:
                out.append(tr.path)
        return out

    def delta(self, path: str, t: float, visible: bool = True) -> np.ndarray | None:
        """4x4 local delta of `path` at time t (move @ rotations @ scale), or None if the path is not animated.
        visible=False leaves out visibility (the export writes it into the scale channel separately)."""
        trs = [tr for tr in self.tracks if tr.path == path]
        if not trs:
            return None
        T, R, S = np.eye(4), np.eye(4), np.ones(3)
        for tr in trs:
            v = tr.at(t)
            if tr.kind == "rotate":
                R = R @ _rot(tr.axis, v)
            elif tr.kind == "move":
                T[:3, 3] += v
            elif tr.kind == "scale":
                S = S * v
            elif tr.kind == "visible" and visible:
                S = S * float(v)
            elif tr.kind == "xform":
                from scipy.spatial.transform import Rotation
                T[:3, 3] += v[:3]
                Q = np.eye(4)
                Q[:3, :3] = Rotation.from_quat(v[3:7] / max(np.linalg.norm(v[3:7]), 1e-12)).as_matrix()
                R = R @ Q
                S = S * v[7:10]
        return T @ R @ np.diag([*S, 1.0])

    def visibility(self, path: str, t: float) -> float:
        """1.0 or 0.0 from the path's visible tracks (1.0 when it has none)."""
        v = 1.0
        for tr in self.tracks:
            if tr.path == path and tr.kind == "visible":
                v *= float(tr.at(t))
        return v

    def sample_times(self, path: str) -> tuple[np.ndarray, str]:
        """Export sample times for a path and the glTF interpolation (rotations subdivided so slerp follows)."""
        trs = [tr for tr in self.tracks if tr.path == path]
        ts = set()
        step_only = all(tr.interp == "step" for tr in trs)
        for tr in trs:
            ts.update(tr.times.tolist())
            if tr.interp == "step" and not step_only:   # emulate a step inside a linear sampler
                ts.update((tr.times[1:] - 1e-4).tolist())
            if tr.kind == "rotate" and tr.interp != "step":
                for (t0, a0), (t1, a1) in zip(zip(tr.times, tr.values), zip(tr.times[1:], tr.values[1:])):
                    n = int(np.ceil(abs(a1 - a0) / _MAX_ROT_STEP))
                    ts.update(np.linspace(t0, t1, n + 1)[1:-1].tolist())
        return np.array(sorted(ts)), ("STEP" if step_only else "LINEAR")

    def to_dict(self) -> dict:
        return {"name": self.name, "loop": self.loop, "tracks": [tr.to_dict() for tr in self.tracks]}

    @staticmethod
    def from_dict(d: dict) -> "Clip":
        return Clip(d["name"], d.get("loop", True), [Track.from_dict(x) for x in d["tracks"]])


@dataclass
class Skin:
    """Linear-blend skin of a Mesh child: joints are node paths of the same group; 4 influences per vertex."""
    joints: list
    indices: np.ndarray       # (n_verts, 4) int
    weights: np.ndarray       # (n_verts, 4) float, rows sum to 1

    def to_dict(self) -> dict:
        return {"joints": list(self.joints)}

    @staticmethod
    def from_arrays(joints, indices, weights) -> "Skin":
        return Skin(list(joints), np.asarray(indices, np.int64), np.asarray(weights, float))


# ====================================================================== group helpers

def path_matrix(group, path: str) -> np.ndarray:
    """Rest matrix of a node path relative to `group` (product of child matrices along the path)."""
    M = np.eye(4)
    g = group
    parts = path.split("/")
    for i, nm in enumerate(parts):
        from .group import Group
        if not isinstance(g, Group):
            raise GeomError(f"path {path!r}: {'/'.join(parts[:i])!r} is not a group")
        c = next((c for c in g.children if c.name == nm), None)
        if c is None:
            raise GeomError(f"no node {path!r} in group {group.name!r}",
                            f"children of {g.name!r}: {', '.join(x.name for x in g.children)}")
        M = M @ c.matrix
        g = c.obj
    return M


def _leaf_obj(group, path: str):
    g = group
    for nm in path.split("/"):
        g = next(c for c in g.children if c.name == nm).obj
    return g


def validate_clip(group, clip: Clip) -> None:
    for p in clip.paths():
        path_matrix(group, p)


def clip_names(group) -> list[str]:
    from .group import Group
    out = []

    def rec(g):
        for c in getattr(g, "clips", []):
            if c.name not in out:
                out.append(c.name)
        for ch in g.children:
            if isinstance(ch.obj, Group):
                rec(ch.obj)
    rec(group)
    return out


def pose(group, clip: str | None = None, t: float = 0.0):
    """Static copy of `group` posed at time t of `clip` (clips of that name on nested groups too); skinned meshes
    are deformed, hidden nodes (visible/scale 0) dropped. clip=None works when the tree has exactly one clip name."""
    from .group import Child, Group
    names = clip_names(group)
    if clip is None:
        if len(names) != 1:
            raise GeomError(f"pose(): name the clip", f"clips: {names or 'none'}")
        clip = names[0]
    elif clip not in names:
        raise GeomError(f"no clip {clip!r} in {group.name!r}", f"clips: {names or 'none'}")

    def deltas_of(g) -> dict:
        out: dict = {}
        for c in getattr(g, "clips", []):
            if c.name != clip:
                continue
            for p in c.paths():
                d = c.delta(p, t)
                out[p] = out[p] @ d if p in out else d
        return out

    def rebuild(g, ds: dict, prefix: str = ""):
        # own clips first (paths relative to g), then the ancestors' deltas that reach into g
        own = deltas_of(g)
        kids = []
        for c in g.children:
            p = f"{prefix}{c.name}"
            M = c.matrix
            for d in (own.get(c.name), ds.get(p)):
                if d is not None:
                    M = M @ d
            if np.abs(np.linalg.det(M[:3, :3])) < 1e-12:
                continue    # hidden (visible False / scale 0)
            obj = c.obj
            if isinstance(obj, Group):
                inner = {k[len(p) + 1:]: v for k, v in ds.items() if k.startswith(p + "/")}
                inner.update({k[len(c.name) + 1:]: v for k, v in own.items() if k.startswith(c.name + "/")})
                obj = rebuild(obj, inner)
            kids.append(Child(c.name, obj, M, c.tint))
        out = Group(g.name, kids, dict(g.anchors))
        out.allow = list(getattr(g, "allow", []))
        # skins: deform with posed joints (relative to g)
        for mesh_name, sk in getattr(g, "skins", {}).items():
            idx = next((i for i, k in enumerate(kids) if k.name == mesh_name), None)
            if idx is None:
                continue
            kids[idx] = Child(mesh_name, _skin_deform(g, out, mesh_name, sk), kids[idx].matrix, kids[idx].tint)
        out.children = kids
        return out

    return rebuild(group, {})


def rest_visible(obj):
    """What the rest pose shows: a copy without the nodes a clip hides at t=0 (`visible` False at the start, e.g.
    flipbook frames, muzzle flashes) — the export hides them at rest too. Dicts and lists are mapped."""
    from .group import Child, Group
    if isinstance(obj, dict):
        return {k: rest_visible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(rest_visible(v) for v in obj)
    if not isinstance(obj, Group):
        return obj
    hidden: set = set()

    def collect(g, prefix):
        for c in getattr(g, "clips", []):
            for tr in c.tracks:
                if tr.kind == "visible" and float(tr.at(0.0)) == 0.0:
                    hidden.add(prefix + tr.path)
        for ch in g.children:
            if isinstance(ch.obj, Group):
                collect(ch.obj, f"{prefix}{ch.name}/")
    collect(obj, "")
    if not hidden:
        return obj

    def rebuild(g, prefix):
        kids = []
        for c in g.children:
            p = prefix + c.name
            if p in hidden:
                continue
            kids.append(Child(c.name, rebuild(c.obj, p + "/") if isinstance(c.obj, Group) else c.obj, c.matrix, c.tint))
        out = Group(g.name, kids, dict(g.anchors))
        out.allow = list(getattr(g, "allow", []))
        return out
    return rebuild(obj, "")


def _safe_path_matrix(g, p):
    try:
        return path_matrix(g, p)
    except GeomError:
        return None


def _skin_deform(rest_g, posed_g, mesh_name: str, sk: Skin):
    mesh = _leaf_obj(rest_g, mesh_name)
    Mr = path_matrix(rest_g, mesh_name)
    Mp = path_matrix(posed_g, mesh_name)
    v = mesh.verts @ Mr[:3, :3].T + Mr[:3, 3]           # group frame, rest
    out = np.zeros_like(v)
    for j, jp in enumerate(sk.joints):
        Jr = path_matrix(rest_g, jp)
        Jp = _safe_path_matrix(posed_g, jp)
        if Jp is None:
            Jp = Jr
        K = Jp @ np.linalg.inv(Jr)
        w = (sk.weights * (sk.indices == j)).sum(1)
        if not np.any(w):
            continue
        out += w[:, None] * (v @ K[:3, :3].T + K[:3, 3])
    Mi = np.linalg.inv(Mp)
    loc = out @ Mi[:3, :3].T + Mi[:3, 3]
    return mesh.copy(verts=loc, normals=None)


def auto_weights(mesh, group, joints, *, mesh_path: str | None = None, power: float = 4.0,
                 influences: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Skin weights by distance to bone segments (joint origin -> its child joint, or along +Z for end joints).
    Returns (indices, weights) for Group.skin(). Good for tubes and limbs; refine weights where limbs touch."""
    if mesh_path is not None:
        M = path_matrix(group, mesh_path)
        v = mesh.verts @ M[:3, :3].T + M[:3, 3]
    else:
        v = np.asarray(mesh.verts, float)
    mats = [path_matrix(group, j) for j in joints]
    heads = np.array([m[:3, 3] for m in mats])
    tails = []
    for i, j in enumerate(joints):
        kids = [k for k, jj in enumerate(joints) if jj.startswith(j + "/") and "/" not in jj[len(j) + 1:]]
        if kids:
            tails.append(heads[kids].mean(0))
        else:
            lengths = [np.linalg.norm(heads[k] - heads[i]) for k in range(len(joints)) if k != i]
            L = 0.5 * float(np.median(lengths)) if lengths else 0.1
            tails.append(heads[i] + mats[i][:3, 2] * L)
    tails = np.array(tails)
    d = np.zeros((len(v), len(joints)))
    for k in range(len(joints)):
        a, b = heads[k], tails[k]
        ab = b - a
        t = np.clip(((v - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        d[:, k] = np.linalg.norm(v - (a + t[:, None] * ab), axis=1)
    w = 1.0 / np.maximum(d, 1e-5) ** power
    n = min(influences, len(joints))
    idx = np.argsort(-w, axis=1)[:, :n]
    ww = np.take_along_axis(w, idx, 1)
    ww /= ww.sum(1, keepdims=True)
    if n < 4:
        idx = np.pad(idx, ((0, 0), (0, 4 - n)))
        ww = np.pad(ww, ((0, 0), (0, 4 - n)))
    return idx.astype(np.int64), ww


def flipbook(frames, fps: float = 12.0, name: str = "flipbook", clip: str = "cycle", loop: bool = True):
    """Animation from per-frame geometry (poses re-meshed per frame, e.g. bone-attached SDF): one child per frame,
    shown in turn by a stepped visibility clip. Rest state (and pose t=0) shows frame 0."""
    from .group import Group
    frames = list(frames)
    if not frames:
        raise GeomError("flipbook needs at least one frame")
    if len(frames) > _FLIPBOOK_CAP:
        raise GeomError(f"flipbook with {len(frames)} frames", f"keep it under {_FLIPBOOK_CAP}: sample fewer poses")
    dt = 1.0 / float(fps)
    n = len(frames)
    g = Group(name)
    c = Clip(clip, loop=loop)
    for i, f in enumerate(frames):
        nm = f"frame_{i:03d}"
        g.add(nm, f)
        keys = [(0.0, i == 0)]
        if i > 0:
            keys.append((i * dt, True))
        keys.append(((i + 1) * dt, False) if i < n - 1 else (n * dt, True))
        c.visible(nm, keys)
    g.clips.append(c)
    return g
