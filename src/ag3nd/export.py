"""GLB export/import (an interchange format) and export/load by file suffix: .glb/.gltf/.obj/.stl/.ply here, other
suffixes through an installed client (ag3nd-studio: .usd/.usda/.usdc/.usdz). Internal Z-up (front -Y) is converted to glTF
Y-up (front +Z) here and only here."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

from ._util import GeomError, config
from .group import Group
from .material import Material
from .mesh import Mesh
from .solid import Solid

_TRIMESH_SUFFIXES = (".glb", ".gltf", ".obj", ".stl", ".ply")

# Z-up (x, y, z) -> glTF Y-up (x, z, -y)
_ZUP_TO_YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)


def _srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class _Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors, self.meshes, self.materials, self.nodes = [], [], [], [], []
        self.mat_index: dict[str, int] = {}
        self.extensions: set[str] = set()

    def _view(self, data: bytes, target=None) -> int:
        while len(self.bin) % 4:
            self.bin += b"\0"
        off = len(self.bin)
        self.bin += data
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        self.views.append(v)
        return len(self.views) - 1

    def _acc(self, arr: np.ndarray, kind: str, comp: int, target=None, minmax=False) -> int:
        view = self._view(arr.tobytes(), target)
        a = {"bufferView": view, "componentType": comp, "count": int(arr.shape[0]), "type": kind}
        if minmax:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        self.accessors.append(a)
        return len(self.accessors) - 1

    def material(self, m: Material, vertex_colors: bool = False) -> int:
        key = m.name + ("+vc" if vertex_colors else "")
        if key in self.mat_index:
            return self.mat_index[key]
        # with vertex colours the colour lives in COLOR_0 (glTF multiplies baseColorFactor * COLOR_0)
        col = ([1.0, 1.0, 1.0] if vertex_colors else list(_srgb_to_linear(m.color[:3]))) + [m.color[3]]
        d = {"name": key, "pbrMetallicRoughness": {"baseColorFactor": [float(x) for x in col],
                                                       "metallicFactor": float(m.metallic),
                                                       "roughnessFactor": float(m.roughness)}}
        if any(m.emissive):
            e = np.asarray(m.emissive, float)
            peak = float(e.max())
            if peak > 1.0:  # glTF limits emissiveFactor to [0,1]: normalise + KHR_materials_emissive_strength
                d["emissiveFactor"] = [float(x) for x in _srgb_to_linear(e / peak)]
                d["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": peak}}
                self.extensions.add("KHR_materials_emissive_strength")
            else:
                d["emissiveFactor"] = [float(x) for x in _srgb_to_linear(e)]
        if m.color[3] < 1:
            d["alphaMode"] = "BLEND"
        if m.double_sided:
            d["doubleSided"] = True
        self.materials.append(d)
        self.mat_index[key] = len(self.materials) - 1
        return self.mat_index[key]

    def mesh(self, mesh: Mesh, name: str, skin=None) -> int:
        src_verts = mesh.verts
        if mesh.normals is None:
            mesh = mesh.compute_normals(config.sharp_angle)
        vmap = None
        if skin is not None and len(mesh.verts) != len(src_verts):   # normals split vertices: map back by position
            from scipy.spatial import cKDTree
            vmap = cKDTree(src_verts).query(mesh.verts)[1]
        prims = []
        for mi in np.unique(mesh.tri_mat) if len(mesh.tris) else []:
            sel = mesh.tri_mat == mi
            t = mesh.tris[sel]
            used, inv = np.unique(t, return_inverse=True)
            tl = inv.reshape(-1, 3).astype(np.uint32)
            pos = mesh.verts[used].astype(np.float32)
            attrs = {"POSITION": self._acc(pos, "VEC3", 5126, 34962, True)}
            attrs["NORMAL"] = self._acc(mesh.normals[used].astype(np.float32), "VEC3", 5126, 34962)
            if mesh.uv is not None:
                uv = mesh.uv[used].astype(np.float32).copy()
                uv[:, 1] = -uv[:, 1]  # glTF v points down
                attrs["TEXCOORD_0"] = self._acc(uv, "VEC2", 5126, 34962)
            mat = mesh.mats[int(mi)]
            vc = False
            if getattr(mesh, "tint", None) is not None:
                tn = mesh.tint[used]
                if np.any(tn[:, 3] > 1e-4):
                    w = np.clip(tn[:, 3:4], 0, 1)
                    srgb = (1 - w) * np.asarray(mat.color[:3], float)[None] + w * tn[:, :3]
                    attrs["COLOR_0"] = self._acc(_srgb_to_linear(np.clip(srgb, 0, 1)).astype(np.float32), "VEC3", 5126, 34962)
                    vc = True
            if skin is not None:
                src = used if vmap is None else vmap[used]
                attrs["JOINTS_0"] = self._acc(skin.indices[src].astype(np.uint16), "VEC4", 5123, 34962)
                attrs["WEIGHTS_0"] = self._acc(skin.weights[src].astype(np.float32), "VEC4", 5126, 34962)
            idx = self._acc(tl.reshape(-1), "SCALAR", 5125, 34963)
            prims.append({"attributes": attrs, "indices": idx, "material": self.material(mat, vc)})
        self.meshes.append({"name": name, "primitives": prims})
        return len(self.meshes) - 1


_UNNAMED = re.compile(r"^(|group|model|node|mesh|object|obj|part|child|solid|piece)(_?\d+)?$", re.I)
_PIVOT_ANCHORS = re.compile(r"(pivot|hinge|joint|axle|axis)", re.I)


def _piece_of(o) -> str | None:
    k = getattr(o, "_piece", None)
    if k is None and getattr(o, "_inst", None) is not None:
        k = getattr(o._inst[0], "_piece", None)
    return k


def _trs(M: np.ndarray):
    """(translation, quaternion xyzw, scale) of an affine matrix without shear; mirrors go into scale x."""
    from scipy.spatial.transform import Rotation
    t = M[:3, 3].copy()
    A = M[:3, :3].copy()
    s = np.linalg.norm(A, axis=0)
    s = np.where(s < 1e-9, 1e-9, s)
    R = A / s
    if np.linalg.det(R) < 0:
        s[0] = -s[0]
        R[:, 0] = -R[:, 0]
    q = Rotation.from_matrix(R).as_quat()
    return t, q, s


class GltfWriter(_Builder):
    """Multi-scene glTF writer: node trees with instancing (shared meshes, content-deduplicated), piece provenance
    (`extras.piece`), anchors, animation clips (node TRS channels), skins and embedded PNG/JPEG images."""

    def __init__(self, sharp_angle: float | None = None):
        super().__init__()
        self.sharp_angle = sharp_angle
        self._by_id: dict = {}
        self._by_hash: dict = {}
        self._src: dict = {}
        self.scenes: list[dict] = []
        self.images: list[dict] = []
        self.skins: list[dict] = []
        self.anims: dict[str, dict] = {}
        self.lint: list[str] = []
        self._skin_mesh: dict[int, tuple] = {}   # mesh node -> (source mesh, tint, skin); written per scene
        self._pending_skins: list[dict] = []

    # ------------------------------------------------------------ meshes
    def mesh_for(self, o, nm, tint=None, skin=None, shade: float | None = None) -> int:
        """glTF mesh of `o`. shade= the normal split angle of the placed copy when it differs from its instancing
        base (`use(x).rotate(...).shade_flat()`): instances are shared per (base, angle)."""
        eff = self.sharp_angle if self.sharp_angle is not None else shade
        key = (id(o), id(skin) if skin is not None else None, eff)
        if key not in self._by_id:
            sa = config.sharp_angle if eff is None else eff
            if isinstance(o, Solid):
                m = o.to_mesh(eff)
            else:
                m = o
                if m.normals is None and (o.shade is not None or eff is not None):
                    m = m.compute_normals(eff if eff is not None else (o.shade if o.shade is not None else sa))
            h = None
            if skin is None:   # identical geometry from separately loaded caches -> one glTF mesh
                import hashlib
                hh = hashlib.sha1()
                for arr in (m.verts, m.tris, m.tri_mat, m.uv, m.normals, getattr(m, "tint", None)):
                    hh.update(b"|" if arr is None else np.ascontiguousarray(arr).tobytes())
                hh.update(json.dumps([(x.name, list(x.color), x.metallic, x.roughness, list(x.emissive))
                                      for x in m.mats]).encode())
                h = hh.hexdigest()
            if h is not None and h in self._by_hash:
                idx = self._by_hash[h]
            else:
                idx = self.mesh(m, nm, skin)
                if h is not None:
                    self._by_hash[h] = idx
            self._src[idx] = m
            self._by_id[key] = idx
        base_idx = self._by_id[key]
        if tint is None:
            return base_idx
        tk = (key, tuple(np.round(tint, 3)))
        if tk not in self._by_id:
            src = self._src[base_idx]
            if src.tint is not None or skin is not None:   # vertex colours change per tint -> own accessors
                self._by_id[tk] = self.mesh(src.tinted(tint), nm, skin)
            else:                         # share geometry accessors, only the materials differ
                base = self.meshes[base_idx]
                tm = src.tinted(tint)
                prims = []
                for pr, mi in zip(base["primitives"], [int(x) for x in np.unique(src.tri_mat)] if len(src.tris) else []):
                    q = dict(pr)
                    q["material"] = self.material(tm.mats[mi])
                    prims.append(q)
                self.meshes.append({"name": nm, "primitives": prims})
                self._by_id[tk] = len(self.meshes) - 1
        return self._by_id[tk]

    # ------------------------------------------------------------ nodes
    def node(self, o, nm, matrix=None, tint=None, *, skin=None, pathmap=None, path="", full="",
             piece: str | None = None) -> int:
        n: dict = {"name": nm}
        M = np.eye(4) if matrix is None else np.asarray(matrix, float)
        post = np.eye(4)
        if not isinstance(o, Group) and getattr(o, "_inst", None) is not None:
            base, post = o._inst          # rigidly placed copy of `base` -> share its mesh (instancing)
            o_mesh = base
        else:
            o_mesh = o
        L = M @ post
        if not np.allclose(L, np.eye(4)):
            n["matrix"] = L.T.reshape(-1).tolist()
        full = full or nm
        if _UNNAMED.match(nm or ""):
            self.lint.append(f"unnamed node {full!r}: name parts for what they are (wheel_FL, door_L/handle)")
        sub: dict = {}
        if isinstance(o, Group):
            kids = []
            for c in o.children:
                ct = c.tint if tint is None else (tuple(np.multiply(tint, c.tint)) if c.tint is not None else tint)
                kids.append(self.node(c.obj, c.name, c.matrix, ct, skin=o.skins.get(c.name), pathmap=sub,
                                      path=c.name, full=f"{full}/{c.name}"))
            if kids:
                n["children"] = kids
        elif skin is not None:
            n["mesh"] = -1   # written in add_scene: skinned meshes go to the scene root in world space
        else:
            own = getattr(o, "shade", None) if o is not o_mesh else None
            n["mesh"] = self.mesh_for(o_mesh, nm, tint, shade=own if own != getattr(o_mesh, "shade", None) else None)
        extras: dict = {}
        ax = _anchor_extras(o if isinstance(o, Group) else o_mesh)
        if ax:
            extras["anchors"] = ax
        pk = piece or _piece_of(o)
        if pk:
            extras["piece"] = pk
        if extras:
            n["extras"] = extras
        self.nodes.append(n)
        idx = len(self.nodes) - 1
        if skin is not None and not isinstance(o, Group):
            self._skin_mesh[idx] = (o_mesh, tint, skin, nm)
        if pathmap is not None:
            pathmap[path] = (idx, M, post, o, full)
            for p, v in sub.items():
                pathmap[f"{path}/{p}"] = v
        if isinstance(o, Group):
            if o.skins:
                self._emit_skins(o, sub)
            if o.clips:
                self._emit_clips(o, sub)
        return idx

    def _emit_skins(self, g, sub: dict) -> None:
        for mesh_name, sk in g.skins.items():
            if mesh_name not in sub:
                continue
            joints = []
            for jp in sk.joints:
                if jp not in sub:
                    raise GeomError(f"skin of {mesh_name!r}: joint {jp!r} is not a node of {g.name!r}")
                joints.append(sub[jp][0])
            self._pending_skins.append({"node": sub[mesh_name][0], "joints": joints, "name": f"{g.name}/{mesh_name}"})

    @staticmethod
    def _local(n: dict) -> np.ndarray:
        if "matrix" in n:
            return np.asarray(n["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        if "rotation" in n:
            from scipy.spatial.transform import Rotation
            M[:3, :3] = Rotation.from_quat(n["rotation"]).as_matrix()
        if "scale" in n:
            M[:3, :3] = M[:3, :3] * np.asarray(n["scale"], float)[None, :]
        if "translation" in n:
            M[:3, 3] = n["translation"]
        return M

    def _write_skins(self, scene: dict) -> None:
        """Skinned meshes as root nodes with world-space (Y-up) vertices and inverse bind matrices from the joints'
        global rest transforms: the layout every viewer agrees on (a skinned node's own transform is ignored)."""
        if not self._pending_skins:
            return
        parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}
        memo: dict[int, np.ndarray] = {}

        def glob(i: int) -> np.ndarray:
            if i not in memo:
                L = self._local(self.nodes[i])
                memo[i] = glob(parent[i]) @ L if i in parent else L
            return memo[i]

        for item in self._pending_skins:
            i = item["node"]
            src, tint, sk, nm = self._skin_mesh[i]
            Gm = glob(i)
            m = src.tinted(tint) if tint is not None else src
            if m.normals is None:
                m2 = m.compute_normals(src.shade if src.shade is not None else config.sharp_angle)
                if len(m2.verts) != len(m.verts):   # sharp edges split vertices: carry the weights over by position
                    from scipy.spatial import cKDTree
                    from .anim import Skin
                    vi = cKDTree(m.verts).query(m2.verts)[1]
                    sk = Skin(sk.joints, sk.indices[vi], sk.weights[vi])
                m = m2
            mw = m.transform(Gm)
            mw._inst = None
            node = self.nodes[i]
            node["mesh"] = self.mesh(mw, nm, sk)
            for k in ("matrix", "translation", "rotation", "scale"):
                node.pop(k, None)
            if i in parent:
                par = self.nodes[parent[i]]
                par["children"] = [c for c in par["children"] if c != i]
                if not par["children"]:
                    par.pop("children")
            scene["nodes"].append(i)
            ibms = [np.linalg.inv(glob(j)).T.reshape(-1) for j in item["joints"]]
            acc = self._acc(np.asarray(ibms, np.float32), "MAT4", 5126)
            self.skins.append({"joints": item["joints"], "inverseBindMatrices": acc, "name": item["name"]})
            node["skin"] = len(self.skins) - 1
        self._pending_skins = []

    def _emit_clips(self, g, sub: dict) -> None:
        for clip in g.clips:
            a = self.anims.setdefault(clip.name, {"name": clip.name, "channels": [], "samplers": [],
                                                  "extras": {"loop": clip.loop, "duration": 0.0}})
            a["extras"]["duration"] = max(a["extras"]["duration"], clip.duration)
            for p in clip.paths():
                if p not in sub:
                    continue
                n_idx, pre, post, obj, full = sub[p]
                ts, interp = clip.sample_times(p)
                T, Q, S = [], [], []
                for t in ts:
                    D = clip.delta(p, t, visible=False)
                    tr, q, sc = _trs(pre @ D @ post)
                    if Q and np.dot(Q[-1], q) < 0:
                        q = -q
                    T.append(tr)
                    Q.append(q)
                    S.append(sc * clip.visibility(p, t))
                node = self.nodes[n_idx]
                if "matrix" in node or "translation" not in node:   # animated nodes need TRS, not a matrix
                    tr, q, sc = _trs(pre @ post)
                    node.pop("matrix", None)
                    node["translation"], node["rotation"] = tr.tolist(), q.tolist()
                    node["scale"] = (sc * clip.visibility(p, 0.0)).tolist()
                inp = self._acc(np.asarray(ts, np.float32).reshape(-1, 1), "SCALAR", 5126, minmax=True)
                for path_kind, vals, kind in (("translation", T, "VEC3"), ("rotation", Q, "VEC4"),
                                              ("scale", S, "VEC3")):
                    out = self._acc(np.asarray(vals, np.float32), kind, 5126)
                    a["samplers"].append({"input": inp, "output": out, "interpolation": interp})
                    a["channels"].append({"sampler": len(a["samplers"]) - 1,
                                          "target": {"node": n_idx, "path": path_kind}})
                if any(tr.kind == "rotate" for tr in clip.tracks if tr.path == p):
                    self._lint_pivot(obj, post, full)

    def _lint_pivot(self, obj, post, full: str) -> None:
        try:
            bb = obj.bbox
        except Exception:
            return
        lo, hi = np.asarray(bb.min, float), np.asarray(bb.max, float)
        d = float(np.linalg.norm(np.maximum(0, np.maximum(lo, -hi))))
        diag = float(np.linalg.norm(hi - lo))
        if d > max(0.01, 0.25 * diag):
            self.lint.append(f"rotating node {full!r} has its pivot {d:.3f} m away from its geometry: it orbits "
                             "instead of turning; build the part in its joint frame (origin on the axis)")
        for k, a in getattr(obj, "anchors", {}).items():
            if _PIVOT_ANCHORS.search(k) and np.linalg.norm(a.pos) > 1e-3:
                self.lint.append(f"rotating node {full!r}: anchor {k!r} is at {np.round(a.pos, 4).tolist()}, not at "
                                 "the node origin, so the part does not turn about it")

    # ------------------------------------------------------------ scenes, images, output
    def add_scene(self, obj, name: str | None = None, extras: dict | None = None, piece: str | None = None) -> int:
        """One glTF scene: a `zup_to_yup` root holding the object's node tree. piece= tags the root node."""
        root_name = name or getattr(obj, "name", None) or "model"
        inner_key = _piece_of(obj)
        if piece and inner_key and inner_key != piece:   # the piece returns another piece unchanged: wrap it
            inner = self.node(obj, root_name, full=root_name)
            self.nodes.append({"name": root_name, "children": [inner], "extras": {"piece": piece}})
            inner = len(self.nodes) - 1
        else:
            inner = self.node(obj, root_name, full=root_name, piece=piece)
        self.nodes.append({"name": "zup_to_yup", "matrix": _ZUP_TO_YUP.T.reshape(-1).tolist(), "children": [inner]})
        sc = {"name": root_name, "nodes": [len(self.nodes) - 1]}
        if extras:
            sc["extras"] = extras
        self._write_skins(sc)
        self.scenes.append(sc)
        return len(self.scenes) - 1

    def add_image(self, data: bytes, name: str) -> int:
        """Embed an image (PNG/JPEG kept; anything else converted to PNG). Returns its index in images[]."""
        mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg" if data[:3] == b"\xff\xd8\xff" else None
        if mime is None:
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.open(io.BytesIO(data)).save(buf, "PNG")
            data, mime = buf.getvalue(), "image/png"
        self.images.append({"bufferView": self._view(data), "mimeType": mime, "name": name})
        return len(self.images) - 1

    def glb(self, root_extras: dict | None = None, scene: int = 0) -> bytes:
        gltf = {"asset": {"version": "2.0", "generator": "ag3nd"}, "scene": scene, "scenes": self.scenes,
                "nodes": self.nodes, "meshes": self.meshes, "materials": self.materials,
                "accessors": self.accessors, "bufferViews": self.views,
                "buffers": [{"byteLength": len(self.bin)}]}
        if self.images:
            gltf["images"] = self.images
        if self.skins:
            gltf["skins"] = self.skins
        if self.anims:
            gltf["animations"] = [a for a in self.anims.values() if a["channels"]]
        for k in [k for k, v in gltf.items() if isinstance(v, list) and not v]:
            gltf.pop(k)
        if root_extras:
            gltf["extras"] = root_extras
        if self.extensions:
            gltf["extensionsUsed"] = sorted(self.extensions)
        js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        while len(self.bin) % 4:
            self.bin += b"\0"
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        out = struct.pack("<III", 0x46546C67, 2, total)
        out += struct.pack("<II", len(js), 0x4E4F534A) + js
        out += struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin)
        return out


def hierarchy_lint(obj, name: str | None = None) -> list[str]:
    """Warnings about the node tree: unnamed nodes, rotating nodes whose pivot is not on their joint."""
    out: list[str] = []

    def pivot(o, full):
        w = GltfWriter.__new__(GltfWriter)
        w.lint = out
        w._lint_pivot(o, None, full)

    def walk(o, nm, full):
        if _UNNAMED.match(nm or ""):
            out.append(f"unnamed node {full!r}: name parts for what they are (wheel_FL, door_L/handle)")
        if not isinstance(o, Group):
            return
        for c in o.children:
            walk(c.obj, c.name, f"{full}/{c.name}")
        for clip in o.clips:
            for p in clip.paths():
                if any(tr.kind == "rotate" for tr in clip.tracks if tr.path == p):
                    cur = o
                    for part in p.split("/"):
                        cur = next((c.obj for c in cur.children if c.name == part), None)
                        if cur is None:
                            break
                    if cur is not None:
                        base = cur._inst[0] if not isinstance(cur, Group) and getattr(cur, "_inst", None) else cur
                        pivot(base if not isinstance(cur, Group) else cur, f"{full}/{p}")

    root = name or getattr(obj, "name", None) or "model"
    walk(obj, root, root)
    return list(dict.fromkeys(out))


def _anchor_extras(obj) -> dict:
    return {k: {"pos": a.pos.tolist(), "normal": a.normal.tolist(), "up": a.up.tolist()}
            for k, a in getattr(obj, "anchors", {}).items()}


def export_glb(obj, path, *, name: str | None = None, sharp_angle: float | None = None,
               extras: dict | None = None, lint: list | None = None) -> Path:
    """Write Solid | Mesh | Group to a .glb (Y-up, meters). Groups become a node tree; repeated
    objects become instanced meshes; clips become glTF animations and skins glTF skins. Anchors (Z-up coordinates)
    and piece provenance are stored in node extras. lint= (a list) collects hierarchy warnings."""
    w = GltfWriter(sharp_angle)
    w.add_scene(obj, name, extras)
    from ._util import atomic_write
    p = Path(path)
    atomic_write(p, w.glb())
    if lint is not None:
        lint.extend(dict.fromkeys(w.lint))
    return p


def read_glb(path) -> tuple[dict, bytes]:
    """(glTF JSON, binary chunk) of a .glb file."""
    data = Path(path).read_bytes()
    magic, _, total = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise GeomError(f"{path} is not a GLB file")
    off, js, bin_ = 12, None, b""
    while off < total:
        ln, kind = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + ln]
        if kind == 0x4E4F534A:
            js = json.loads(chunk.decode())
        elif kind == 0x004E4942:
            bin_ = chunk
        off += 8 + ln
    return js, bin_


def glb_view(gltf: dict, bin_: bytes, view: int) -> bytes:
    v = gltf["bufferViews"][view]
    o = v.get("byteOffset", 0)
    return bin_[o: o + v["byteLength"]]


def _linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def load(path, *, material=None, y_up: bool | None = None):
    """Load a file as geometry in Z-up meters. glb/gltf/obj/stl/ply (via trimesh) load as one Mesh: y_up defaults to
    True for glTF files (converted to Z-up), glTF materials (base colour, metallic, roughness, emissive, alpha) and
    vertex colours (COLOR_0, as a tint layer) are kept, one material per glTF material; material= overrides them all.
    Other formats go through the installed client for the suffix (ag3nd-studio: USD keeps its hierarchy, Mesh or Group)."""
    import trimesh
    from .material import Material
    p = Path(path)
    if not p.exists():
        raise GeomError(f"file not found: {p}")
    if p.suffix.lower() not in _TRIMESH_SUFFIXES:
        from . import clients
        c = clients.for_file(p)
        if c is None:
            raise GeomError(f"no loader for {p.suffix or 'folder'} files: {p}",
                            f"ag3nd loads {', '.join(_TRIMESH_SUFFIXES)}; other formats need a client (ag3nd-studio for USD)")
        return c.load(p)
    sc = trimesh.load(str(p), force="scene")
    if y_up is None:
        y_up = p.suffix.lower() in (".glb", ".gltf")
    R = np.linalg.inv(_ZUP_TO_YUP[:3, :3]) if y_up else np.eye(3)
    V, T, TM, UV, TN, mats, mat_idx = [], [], [], [], [], [], {}
    off, any_uv, any_tint = 0, False, False

    def unit(c):
        c = np.asarray(c, float)
        return c / 255.0 if c.size and c.max() > 1.0 else c

    for node in sc.graph.nodes_geometry:
        M, gname = sc.graph[node]
        g = sc.geometry[gname]
        if not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        v = (np.asarray(g.vertices, float) @ M[:3, :3].T + M[:3, 3]) @ R.T
        vis = getattr(g, "visual", None)
        m = getattr(vis, "material", None)
        name = str(getattr(m, "name", None) or "default")
        vc = name.endswith("+vc")
        base = unit(getattr(m, "baseColorFactor", None) if m is not None and getattr(m, "baseColorFactor", None)
                    is not None else [1.0, 1.0, 1.0, 1.0])
        if base.size < 4:
            base = np.concatenate([base, [1.0]])
        col = _linear_to_srgb(base[:3])
        cols = None
        attrs = getattr(vis, "vertex_attributes", None) or {}
        if "color" in attrs and len(attrs["color"]) == len(v):
            lin = unit(attrs["color"])[:, :3] * base[None, :3]
            cols = _linear_to_srgb(lin)
            if vc:
                col = np.median(cols, axis=0)
        key = name[:-3] if vc else name
        if material is None:
            look = (key,) if vc else (key, tuple(np.round(col, 3)))
            if look not in mat_idx:
                kw = dict(color=(float(col[0]), float(col[1]), float(col[2]), float(base[3])))
                for attr, fld in (("metallicFactor", "metallic"), ("roughnessFactor", "roughness")):
                    val = getattr(m, attr, None) if m is not None else None
                    if val is not None:
                        kw[fld] = float(val)
                em = getattr(m, "emissiveFactor", None) if m is not None else None
                if em is not None and np.any(unit(em) > 0):
                    kw["emissive"] = tuple(float(x) for x in _linear_to_srgb(unit(em)[:3]))
                name_k = key if key not in [mm.name for mm in mats] else f"{key}_{len(mats)}"
                mat_idx[look] = len(mats)
                mats.append(Material(name_k, **kw))
            mi = mat_idx[look]
        else:
            mi = 0
        uv = getattr(vis, "uv", None)
        if uv is not None and len(uv) == len(v):
            any_uv = True
            UV.append(np.asarray(uv, float))
        else:
            UV.append(np.zeros((len(v), 2)))
        if cols is not None:
            any_tint = True
            TN.append(np.column_stack([cols, np.ones(len(v))]))
        else:
            TN.append(np.zeros((len(v), 4)))
        f = np.asarray(g.faces, np.int64)
        V.append(v)
        T.append(f + off)
        TM.append(np.full(len(f), mi, np.int64))
        off += len(v)
    if not V:
        raise GeomError(f"no triangle geometry in {p}")
    out = Mesh(np.vstack(V), np.vstack(T), uv=np.vstack(UV) if any_uv else None,
               tri_mat=np.concatenate(TM), mats=[material] if material is not None else mats,
               tint=np.vstack(TN) if any_tint else None, name=p.stem)
    if material is not None:
        out = Mesh(out.verts, out.tris, uv=out.uv, material=material, tint=out.tint, name=p.stem)
    return out


def export(obj, path, **kw) -> Path:
    """Export by extension: .glb (hierarchy, materials, anchors, clips, skins; Y-up), .stl/.obj/.ply (via trimesh, one
    mesh, Z-up kept); other suffixes through the installed client for them (ag3nd-studio: .usd/.usda/.usdc/.usdz)."""
    p = Path(path)
    if p.suffix.lower() == ".glb":
        return export_glb(obj, p, **kw)
    if p.suffix.lower() not in _TRIMESH_SUFFIXES:
        from . import clients
        c = clients.for_file(p)
        if c is None:
            raise GeomError(f"cannot export {p.suffix or 'without a suffix'}: {p}",
                            "ag3nd writes .glb, .stl, .obj, .ply; other formats need a client (ag3nd-studio for USD)")
        return c.export(obj, p, **kw)
    import trimesh
    m = obj.to_mesh() if not isinstance(obj, Mesh) else obj
    tm = trimesh.Trimesh(m.verts, m.tris, process=False)
    p.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(p))
    return p
