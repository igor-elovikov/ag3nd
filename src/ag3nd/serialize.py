"""Lossless cache format (.npz) for Solid / Mesh / Group, preserving materials, UVs and anchors.

Manifold original IDs are process-local, so they are remapped to freshly reserved IDs on load.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import manifold3d as m3
import numpy as np

from .base import Anchor
from .group import Child, Group
from .material import Material
from .mesh import Mesh
from .solid import Solid, Tag


def _mat_d(m: Material) -> dict:
    return {"name": m.name, "color": list(m.color), "metallic": m.metallic, "roughness": m.roughness,
            "emissive": list(m.emissive), "double_sided": m.double_sided}


def _mat_l(d: dict) -> Material:
    return Material(d["name"], tuple(d["color"]), d["metallic"], d["roughness"], tuple(d["emissive"]),
                    d.get("double_sided", False))


def _anc_d(a: dict) -> dict:
    return {k: {"pos": v.pos.tolist(), "normal": v.normal.tolist(), "up": v.up.tolist()} for k, v in a.items()}


def _anc_l(d: dict) -> dict:
    return {k: Anchor(np.array(v["pos"]), np.array(v["normal"]), np.array(v["up"])) for k, v in d.items()}


def save(obj, path) -> None:
    arrays: dict[str, np.ndarray] = {}
    objs: dict[int, int] = {}
    nodes: list[dict] = []

    _live: dict[int, object] = {}

    def enc(o) -> int:
        if id(o) in objs:
            return objs[id(o)]
        _live[id(o)] = o
        inst = getattr(o, "_inst", None)
        if inst is not None and isinstance(o, (Solid, Mesh)):
            kb = enc(inst[0])           # placed copy of a shared base -> keep instancing across the cache
            k = len(nodes)
            objs[id(o)] = k
            nodes.append({"type": "inst", "base": kb, "m": np.asarray(inst[1]).tolist(), "name": o.name,
                          "anchors": _anc_d(o.anchors), "shade": o.shade})
            return k
        k = len(nodes)
        objs[id(o)] = k
        nodes.append({})
        if isinstance(o, Solid):
            mg = o.m.to_mesh64()
            arrays[f"{k}_vp"] = np.asarray(mg.vert_properties, np.float64)
            arrays[f"{k}_tv"] = np.asarray(mg.tri_verts, np.uint64)
            arrays[f"{k}_mf"] = np.asarray(mg.merge_from_vert, np.uint64)
            arrays[f"{k}_mt"] = np.asarray(mg.merge_to_vert, np.uint64)
            arrays[f"{k}_ri"] = np.asarray(mg.run_index, np.uint64)
            arrays[f"{k}_ro"] = np.asarray(mg.run_original_id, np.uint32)
            nodes[k] = {"type": "solid", "name": o.name, "anchors": _anc_d(o.anchors), "shade": o.shade,
                        "tags": {str(i): {"mat": _mat_d(t.material), "uv": t.has_uv} for i, t in o.tags.items()}}
        elif isinstance(o, Mesh):
            arrays[f"{k}_v"] = o.verts
            arrays[f"{k}_t"] = o.tris
            arrays[f"{k}_tm"] = o.tri_mat
            if o.uv is not None:
                arrays[f"{k}_uv"] = o.uv
            if o.normals is not None:
                arrays[f"{k}_n"] = o.normals
            if getattr(o, "tint", None) is not None:
                arrays[f"{k}_ti"] = o.tint
            nodes[k] = {"type": "mesh", "name": o.name, "anchors": _anc_d(o.anchors), "shade": o.shade,
                        "mats": [_mat_d(m) for m in o.mats]}
        elif isinstance(o, Group):
            kids = []
            for c in o.children:
                kids.append({"name": c.name, "obj": enc(c.obj), "m": np.asarray(c.matrix).tolist(), "t": c.tint})
            nodes[k] = {"type": "group", "name": o.name, "anchors": _anc_d(o.anchors), "children": kids,
                        "allow": [list(a) for a in getattr(o, "allow", [])]}
            if getattr(o, "clips", None):
                nodes[k]["clips"] = [c.to_dict() for c in o.clips]
            if getattr(o, "skins", None):
                sk = {}
                for i, (cname, s) in enumerate(o.skins.items()):
                    arrays[f"{k}_sk{i}_i"] = np.asarray(s.indices, np.int64)
                    arrays[f"{k}_sk{i}_w"] = np.asarray(s.weights, np.float64)
                    sk[cname] = {"joints": list(s.joints), "i": i}
                nodes[k]["skins"] = sk
        else:
            raise TypeError(f"cannot serialize {type(o).__name__}")
        return k

    root = enc(obj)
    for o_id, k in objs.items():   # provenance of pieces placed from use() (see workspace._stamp)
        pk = getattr(_live[o_id], "_piece", None)
        if pk:
            nodes[k]["piece"] = pk
    meta = json.dumps({"root": root, "nodes": nodes}).encode()
    arrays["meta"] = np.frombuffer(meta, np.uint8)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    import os
    import threading
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")   # unique: parallel builds
    np.savez(tmp, **arrays)
    tmp.replace(p)


def load(path):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    nodes = meta["nodes"]
    built: dict[int, object] = {}

    def dec(k: int):
        if k not in built:
            obj = _dec(k)
            if nodes[k].get("piece"):
                obj._piece = nodes[k]["piece"]
        return built[k]

    def _dec(k: int):
        if k in built:
            return built[k]
        n = nodes[k]
        if n["type"] == "inst":
            base = dec(n["base"])
            obj = base.transform(np.array(n["m"]))
            if getattr(base, "_piece", None):     # placed relative to the piece itself, not to what the piece was moved from
                obj._inst = (base, np.array(n["m"]))
            obj.anchors = _anc_l(n["anchors"])
            obj.name = n["name"]
            obj.shade = n.get("shade")
            built[k] = obj
            return obj
        if n["type"] == "solid":
            ro = z[f"{k}_ro"].astype(np.int64)
            tags_in = {int(i): Tag(_mat_l(t["mat"]), t["uv"]) for i, t in n["tags"].items()}
            if len(ro):
                uniq = np.unique(ro)
                first = m3.Manifold.reserve_ids(len(uniq))
                remap = {int(u): first + i for i, u in enumerate(uniq)}
                ro2 = np.array([remap[int(x)] for x in ro], np.uint32)
                tags = {remap[i]: t for i, t in tags_in.items() if i in remap}
            else:
                ro2 = ro.astype(np.uint32)
                tags = tags_in
            # NB: face_id is deliberately not restored — per-triangle face ids block Manifold.simplify()
            mesh = m3.Mesh64(z[f"{k}_vp"].astype(np.float64), z[f"{k}_tv"].astype(np.uint64),
                             z[f"{k}_mf"].astype(np.uint64), z[f"{k}_mt"].astype(np.uint64),
                             z[f"{k}_ri"].astype(np.uint64), ro2)
            obj = Solid(m3.Manifold(mesh), tags, _anc_l(n["anchors"]), n["name"])
            obj.shade = n.get("shade")
        elif n["type"] == "mesh":
            obj = Mesh(z[f"{k}_v"], z[f"{k}_t"], uv=z[f"{k}_uv"] if f"{k}_uv" in z else None,
                       normals=z[f"{k}_n"] if f"{k}_n" in z else None, tri_mat=z[f"{k}_tm"],
                       tint=z[f"{k}_ti"] if f"{k}_ti" in z else None,
                       mats=[_mat_l(m) for m in n["mats"]], anchors=_anc_l(n["anchors"]), name=n["name"])
            obj.shade = n.get("shade")
        else:
            obj = Group(n["name"], [Child(c["name"], dec(c["obj"]), np.array(c["m"]),
                                          tuple(c["t"]) if c.get("t") else None) for c in n["children"]],
                        _anc_l(n["anchors"]))
            obj.allow = [tuple(a) for a in n.get("allow", [])]
            if n.get("clips") or n.get("skins"):
                from .anim import Clip, Skin
                obj.clips = [Clip.from_dict(c) for c in n.get("clips", [])]
                obj.skins = {cn: Skin.from_arrays(d["joints"], z[f"{k}_sk{d['i']}_i"], z[f"{k}_sk{d['i']}_w"])
                             for cn, d in n.get("skins", {}).items()}
        built[k] = obj
        return obj

    return dec(meta["root"])


def geometry_hash(obj) -> str:
    """Content hash of geometry (positions+topology), for determinism checks."""
    import hashlib
    h = hashlib.sha256()
    buf = io.BytesIO()
    if isinstance(obj, Group):
        for p, o, m in obj.flatten():
            h.update(p.encode())
            h.update(np.round(np.asarray(m), 9).tobytes())
            h.update(geometry_hash(o).encode())
        return h.hexdigest()[:16]
    if isinstance(obj, Solid):
        mg = obj.m.to_mesh64()
        h.update(np.round(np.asarray(mg.vert_properties), 9).tobytes())
        h.update(np.asarray(mg.tri_verts).tobytes())
    else:
        h.update(obj.verts.tobytes())
        h.update(obj.tris.tobytes())
    return h.hexdigest()[:16]


# ====================================================================== data pieces (contracts)

def _enc_data(v, where: str = "data"):
    from .curves import BSpline, Bezier, CatmullRom, Composite, Curve, Polyline
    if isinstance(v, (Solid, Mesh, Group)):
        raise TypeError(f"{where}: geometry inside a data piece — return it from its own piece")
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if not isinstance(k, str):
                raise TypeError(f"{where}: dict keys must be strings, got {k!r}")
            out[k] = _enc_data(x, f"{where}.{k}")
        return out
    if isinstance(v, (list, tuple)):
        return [_enc_data(x, f"{where}[{i}]") for i, x in enumerate(v)]
    if isinstance(v, np.ndarray):
        return {"__nd__": v.tolist(), "dtype": str(v.dtype)}
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Anchor):
        return {"__anchor__": {"pos": v.pos.tolist(), "normal": v.normal.tolist(), "up": v.up.tolist()}}
    if isinstance(v, Curve):
        kind = type(v).__name__
        if isinstance(v, Composite):
            return {"__curve__": "Composite", "parts": [_enc_data(c, where) for c in v.parts], "closed": v.closed}
        if isinstance(v, (Polyline, CatmullRom, Bezier, BSpline)):
            d = {"__curve__": kind, "points": v._p.tolist(), "closed": v.closed}
            if isinstance(v, CatmullRom):
                d["alpha"] = v.alpha
            if isinstance(v, BSpline):
                d["degree"] = v.k
            return d
        from . import diag
        n = max(64, v.auto_count(2.0))
        diag.warn(f"{where}: {kind} stored as a polyline of {n} points (analytic curves are not serializable)")
        return {"__curve__": "Polyline", "points": v.sample(n).tolist(), "closed": v.closed}
    raise TypeError(f"{where}: cannot store {type(v).__name__} in a data piece",
                    )


def _dec_data(v):
    if isinstance(v, list):
        return [_dec_data(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "__nd__" in v:
        return np.asarray(v["__nd__"], dtype=v.get("dtype"))
    if "__anchor__" in v:
        a = v["__anchor__"]
        return Anchor(np.array(a["pos"]), np.array(a["normal"]), np.array(a["up"]))
    if "__curve__" in v:
        from . import curves as C
        kind = v["__curve__"]
        if kind == "Composite":
            return C.Composite([_dec_data(c) for c in v["parts"]], closed=v["closed"])
        kw = {"closed": v["closed"]}
        if kind == "CatmullRom":
            kw["alpha"] = v["alpha"]
        if kind == "BSpline":
            kw["degree"] = v["degree"]
        return getattr(C, kind)(np.asarray(v["points"]), **kw)
    return {k: _dec_data(x) for k, x in v.items()}


def save_data(obj, path) -> None:
    try:
        text = json.dumps(_enc_data(obj), indent=1)
    except TypeError as e:
        from ._util import GeomError
        raise GeomError(f"data piece: {e}", "data pieces hold numbers, strings, lists, dicts, numpy arrays, curves "
                        "and anchors") from None
    from ._util import atomic_write
    atomic_write(path, text)


def load_data(path):
    return _dec_data(json.loads(Path(path).read_text()))


def data_hash(obj) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(_enc_data(obj), sort_keys=True).encode()).hexdigest()[:16]
