"""CAD with build123d (OpenCascade B-rep), mixed with ag3nd's direct modelling.

Model precise parts in build123d — sketches, extrudes, revolves, lofts, sweeps, real fillets and chamfers, shells,
threads, exact booleans — and tessellate them into ag3nd, where they meet direct modelling (booleans with ag3nd
solids, deforms, sculpting, placement, assemblies, export):

    from build123d import *
    from ag3nd.brep import from_brep, brep_anchor, use_brep

    with BuildPart() as p:
        Box(0.12, 0.08, 0.04)
        fillet(p.edges(), 0.006)
        offset(amount=-0.002, openings=p.faces().sort_by(Axis.Z)[-1])     # shell, open at the top
    housing = from_brep(p, material="plastic_white")                      # -> Solid (booleans etc.)
    housing.add_anchor("rim", brep_anchor(p.part.faces().sort_by(Axis.Z)[-1]))

A piece may return the build123d shape itself: it is tessellated automatically, and its exact B-rep is cached so
other pieces get it back with `use_brep("name")` for more CAD work. Assemblies (a Compound with labelled
children) become Groups with those names. Everything ends as triangles: tolerances decide the tessellation.

Units: ag3nd works in meters and build123d is unitless — model in meters, or pass units="mm".
"""
from __future__ import annotations

import numpy as np

from ._util import GeomError
from .base import Anchor
from .solid import Solid, solid_from_arrays

_UNITS = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254}


def is_brep(obj) -> bool:
    """A build123d shape (Part, Solid, Compound, ...) or a BuildPart context."""
    mod = type(obj).__module__ or ""
    return mod.startswith("build123d") and (hasattr(obj, "tessellate") or hasattr(obj, "part"))


def _shape(obj):
    if hasattr(obj, "part") and not hasattr(obj, "tessellate"):   # BuildPart context
        obj = obj.part
    if not hasattr(obj, "tessellate"):
        raise GeomError(f"expected a build123d shape, got {type(obj).__name__}",
                        "pass a Part/Solid/Compound or a BuildPart context")
    return obj


def _scale(units) -> float:
    if isinstance(units, (int, float)):
        return float(units)
    if units not in _UNITS:
        raise GeomError(f"units {units!r}", f"use one of {', '.join(_UNITS)} or a number (meters per unit)")
    return _UNITS[units]


def _material(shape, material):
    if material is not None:
        return material
    c = getattr(shape, "color", None)
    if c is not None:
        r, g, b, a = (float(x) for x in tuple(c))
        from .material import material as mk
        kw = {"alpha": a} if a < 1 else {}
        if getattr(shape, "label", None):
            kw["name"] = shape.label
        return mk((r, g, b), **kw)
    return None


def _fresh_mesh(shape) -> None:
    """Drop the triangulation OpenCascade caches on the shape: otherwise a shape meshed once (a render, an earlier
    from_brep) keeps that tessellation and new tolerances are silently ignored."""
    from OCP.BRepTools import BRepTools
    BRepTools.Clean_s(shape.wrapped)


def _default_tolerance(shape) -> float:
    bb = shape.bounding_box()
    return 5e-4 * max(bb.size.X, bb.size.Y, bb.size.Z, 1e-9)


def from_brep(shape, *, tolerance: float | None = None, angular_tolerance: float = 0.2, units="m", material=None,
              mesh: bool = False, name: str | None = None, anchors: dict | None = None):
    """Tessellate a build123d shape (or BuildPart) into ag3nd.

    Returns a watertight Solid (booleans with ag3nd solids, deforms, assembly), or with mesh=True a Mesh with exact
    CAD shading: smooth inside each B-rep face, crisp across face borders. An assembly (a Compound with children)
    becomes a Group named by the children's labels. tolerance: chordal deviation in the shape's units (default
    0.05 % of its size); angular_tolerance: radians (smaller = more segments on fillets and holes). A shape's
    build123d colour becomes its material unless material= is given. anchors={"top": face | edge | Location | Plane}
    adds anchors via brep_anchor()."""
    obj = _shape(shape)
    k = _scale(units)
    kids = list(getattr(obj, "children", None) or [])
    if kids:                                   # an assembly: one Group child per labelled part
        from .group import Group
        g = Group(name or getattr(obj, "label", None) or "assembly")
        used: dict[str, int] = {}
        for i, ch in enumerate(kids):
            nm = getattr(ch, "label", None) or f"part_{i}"
            used[nm] = used.get(nm, 0) + 1
            nm = nm if used[nm] == 1 else f"{nm}_{used[nm] - 1}"
            g.add(nm, from_brep(ch.moved(obj.location), tolerance=tolerance, angular_tolerance=angular_tolerance,
                                units=units, material=material, mesh=mesh, name=nm))
        for an, ref in (anchors or {}).items():
            g.anchors[an] = brep_anchor(ref, units=units)
        return g
    tol = _default_tolerance(obj) if tolerance is None else float(tolerance)
    mat = _material(obj, material)
    _fresh_mesh(obj)
    if mesh:
        out = _face_mesh(obj, tol, angular_tolerance, k, mat)
    else:
        verts, tris = obj.tessellate(tol, angular_tolerance)
        v = np.array([[p.X, p.Y, p.Z] for p in verts], dtype=np.float64) * k
        t = np.asarray(tris, dtype=np.int64)
        if len(t) == 0:
            raise GeomError("tessellation produced no triangles", "is the shape a solid (not a sketch or face)?")
        # OCC tessellation duplicates vertices along face boundaries: weld them into a closed manifold
        size = float(np.ptp(v, axis=0).max())
        try:
            out = solid_from_arrays(v, t, material=mat, weld_tol=max(size, 1e-9) * 1e-7)
        except GeomError as e:
            raise GeomError(f"from_brep: the tessellation is not a closed solid ({e})",
                            "check shape.is_valid in build123d (open shells, faces), or use mesh=True") from None
        from .primitives import _with_box_uv
        out = _with_box_uv(out)
    if name or getattr(obj, "label", None):
        out.name = name or obj.label
    for an, ref in (anchors or {}).items():
        out.anchors[an] = brep_anchor(ref, units=units)
    return out


def _face_mesh(obj, tol, ang, k, mat):
    """Per-face tessellation: normals smoothed within each B-rep face, split along face borders."""
    from .mesh import Mesh, corner_normals
    V, T, N = [], [], []
    off = 0
    for f in obj.faces():
        fv, ft = f.tessellate(tol, ang)
        if not ft:
            continue
        v = np.array([[p.X, p.Y, p.Z] for p in fv], dtype=np.float64) * k
        t = np.asarray(ft, dtype=np.int64)
        cn = corner_normals(v, t, 180.0)                      # one smooth patch per face
        n = np.zeros_like(v)
        np.add.at(n, t.reshape(-1), cn.reshape(-1, 3))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        V.append(v)
        T.append(t + off)
        N.append(n)
        off += len(v)
    if not V:
        raise GeomError("tessellation produced no triangles", "is the shape a solid or a face set?")
    return Mesh(np.vstack(V), np.vstack(T), normals=np.vstack(N), material=mat)


def brep_anchor(ref, *, units="m", up=None) -> Anchor:
    """An ag3nd Anchor from a build123d Face (centre, outward normal), Edge (midpoint, tangent as the normal: a
    hinge or axle axis), Location or Plane (origin, local Z)."""
    import build123d as bd
    k = _scale(units)
    if isinstance(ref, bd.Face):
        c = ref.center()
        pos, nrm = c, ref.normal_at(c)
    elif isinstance(ref, bd.Edge):
        pos, nrm = ref.position_at(0.5), ref.tangent_at(0.5)
    elif isinstance(ref, bd.Plane):
        pos, nrm = ref.origin, ref.z_dir
    elif isinstance(ref, bd.Location):
        pl = bd.Plane(ref)
        pos, nrm = pl.origin, pl.z_dir
    else:
        raise GeomError(f"brep_anchor: expected a Face, Edge, Plane or Location, got {type(ref).__name__}")
    p = np.array([pos.X, pos.Y, pos.Z]) * k
    n = np.array([nrm.X, nrm.Y, nrm.Z], float)
    n /= max(np.linalg.norm(n), 1e-30)
    if up is None:
        up = (0, 0, 1) if abs(n[2]) < 0.9 else (0, 1, 0)
    u = np.asarray(up, float)
    u = u - n * float(u @ n)
    return Anchor(p, n, u / max(np.linalg.norm(u), 1e-30))


def use_brep(name: str, **params):
    """The exact B-rep of a piece that returned a build123d shape (built or cached; recorded as a dependency like
    use()) — for further CAD operations in another piece."""
    import build123d as bd
    from .workspace import project
    proj = project()
    _, card = proj.build(name, params)
    d = proj.load_def(name)
    key = proj.key(name, proj.resolve_params(d, params))
    f = proj.entry_dir(name, key) / "shape.brep"
    if not f.exists():
        raise GeomError(f"piece {name!r} has no B-rep", "only pieces that return a build123d shape cache one; "
                        "use('{name}') for its ag3nd geometry")
    return bd.import_brep(str(f))


def to_brep(solid: Solid):  # pragma: no cover - rarely needed
    """Not supported: meshes cannot be converted back to exact B-rep."""
    raise GeomError("to_brep is not supported", "keep the build123d model as the source and call from_brep again")
