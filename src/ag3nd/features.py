"""Hard-surface features authored on faces: pocket / engrave / emboss / boss / panel_line / hole.

Profiles are drawn in FACE-LOCAL 2D coordinates (x = face right, y = face up, as seen looking at the face
from outside) — no rotation chains. `at` is an Anchor or a face name of the target ('front', 'top', ...).

    crate = pocket(crate, rect(0.4, 0.25, corner_radius=0.02), at="front", depth=0.01, chamfer=0.004)
    crate = emboss(crate, text("A-17", 0.06), at="top", u=0.1, height=0.002, material="hazard_yellow")
"""
from __future__ import annotations

import numpy as np

from ._util import GeomError, unit, vec3
from .base import Anchor
from .ops import offset_stack
from .shape2d import Shape, circle
from .solid import Solid, main_material, union


def _anchor(target, at, u: float = 0.0, v: float = 0.0, surface: bool = True):
    """Resolve `at` to (anchor, u, v). Face names are snapped to the REAL surface under (u, v) (a ray from outside),
    keeping the face orientation, so features land on curved/offset surfaces instead of the bbox plane."""
    if isinstance(at, Anchor):
        return at, u, v
    if isinstance(at, str):
        fa = target.anchor(at)
        if surface and at in ("top", "bottom", "left", "right", "front", "back"):
            from .surfq import surface_anchor
            try:
                sa = surface_anchor(target, face=at, u=u, v=v)
                # same orientation as the face, origin moved onto the surface point under (u, v)
                return Anchor(sa.pos, fa.normal, fa.up), 0.0, 0.0
            except GeomError:
                pass
        return fa, u, v
    raise GeomError(f"`at` must be an Anchor or a face name, got {type(at).__name__}",
                    "use at='front' / at=obj.anchor('panel') / surface_anchor(obj, face='top', u=, v=)")


def _size(target) -> float:
    return float(np.max(target.bbox.size)) or 1.0


def pocket(target: Solid, shape: Shape, *, at, depth: float, u: float = 0.0, v: float = 0.0, spin: float = 0.0,
           chamfer: float = 0.0, through: bool = False, conform: bool = False, material=None) -> Solid:
    """Cut `shape` into the face `at`, `depth` deep. Face names snap to the real surface under (u, v), and the
    cutter overshoots the surface automatically (no coplanar skins). chamfer > 0 flares the rim.
    through=True cuts all the way through. conform=True makes the floor follow a curved surface at constant
    depth (recess in a hull). material: pocket walls/floor colour (default: the target's own material).
    Warns if nothing was removed (feature placed off the body)."""
    a, u, v = _anchor(target, at, u, v)
    size = _size(target)
    # overshoot clears the surface across the whole footprint: on curved/faceted shells the surface rises above the
    # anchor's tangent plane by the sagitta of the footprint (facet ridges otherwise leave wedges in the opening)
    sb = np.asarray(shape.bounds[1], float) - np.asarray(shape.bounds[0], float)
    over = max(depth * 0.05, 1e-4 * size, 1e-5, 0.15 * float(np.linalg.norm(sb))) if not through else size * 0.01
    d = size * 2.5 if through else float(depth)
    if d <= 0:
        raise GeomError("pocket depth must be > 0")
    mat = material if material is not None else main_material(target)
    if conform and not through:
        reach = size * 0.6
        prism = offset_stack(shape, [(-reach, 0.0), (reach, 0.0)]).place_on(a, u=u, v=v, spin=spin)
        layer = (target - target.offset(-d)) & prism
        out = target - layer.material(mat)
    else:
        if chamfer > 0:
            if chamfer >= d:
                raise GeomError("pocket chamfer must be smaller than the depth")
            layers = [(-d, 0.0), (-chamfer, 0.0), (over, -(chamfer + over))]
        else:
            layers = [(-d, 0.0), (over, 0.0)]
        cutter = offset_stack(shape, layers).material(mat)
        out = target - cutter.place_on(a, u=u, v=v, spin=spin)
    if abs(out.volume - target.volume) <= 1e-12 * max(target.volume, 1e-12) + 1e-15:
        from . import diag
        diag.warn(f"pocket at {at if isinstance(at, str) else 'anchor'} (u={u:g}, v={v:g}) removed nothing",
                  "the feature is off the body or above its surface; use surface_anchor()/conform=True")
    return out


def engrave(target: Solid, shape: Shape, *, at, depth: float = 0.001, **kw) -> Solid:
    """Shallow pocket (text, logos, panel seams). Same arguments as pocket()."""
    return pocket(target, shape, at=at, depth=depth, **kw)


def emboss(target: Solid, shape: Shape, *, at, height: float, u: float = 0.0, v: float = 0.0, spin: float = 0.0,
           bevel: float = 0.0, conform: bool = False, material=None, sink: float | None = None) -> Solid:
    """Raise `shape` off the face `at` by `height` (plates, ribs, raised letters, bosses). Face names snap to the
    real surface under (u, v); the base is sunk slightly so it fuses. bevel chamfers the top rim.
    conform=True makes the raised feature follow a curved surface (decals/plates on hulls)."""
    a, u, v = _anchor(target, at, u, v)
    size = _size(target)
    sk = sink if sink is not None else max(height * 0.05, 1e-4 * size, 1e-5)
    mat = material if material is not None else main_material(target)
    if conform:
        reach = size * 0.6
        prism = offset_stack(shape, [(-reach, 0.0), (reach, 0.0)]).place_on(a, u=u, v=v, spin=spin)
        skin = (target.offset(height) - target.offset(-sk)) & prism
        return target | skin.material(mat)
    if bevel > 0:
        if bevel >= height:
            raise GeomError("emboss bevel must be smaller than the height")
        layers = [(-sk, 0.0), (height - bevel, 0.0), (height, bevel)]
    else:
        layers = [(-sk, 0.0), (height, 0.0)]
    raised = offset_stack(shape, layers).material(mat)
    return target | raised.place_on(a, u=u, v=v, spin=spin)


def boss(target: Solid, *, at, radius: float, height: float, hole: float = 0.0, u: float = 0.0, v: float = 0.0,
         bevel: float = 0.0, material=None) -> Solid:
    """Cylindrical boss on a face (optionally with a central hole of diameter `hole` through the boss)."""
    a, u, v = _anchor(target, at, u, v)
    out = emboss(target, circle(radius), at=a, height=height, u=u, v=v, bevel=bevel, material=material)
    if hole > 0:
        out = pocket(out, circle(hole / 2), at=a.at(u, v, height), depth=height + hole)
    return out


def hole(target: Solid, *, at, diameter: float, depth: float | None = None, u: float = 0.0, v: float = 0.0,
         counterbore: tuple[float, float] | None = None, countersink: float | None = None, chamfer: float = 0.0,
         material=None) -> Solid:
    """Drilled hole into a face: through when depth=None. counterbore=(diameter, depth); countersink=diameter
    of the 90-degree cone at the surface."""
    a, u, v = _anchor(target, at, u, v)
    out = pocket(target, circle(diameter / 2), at=a, depth=depth if depth else 1.0, through=depth is None, u=u, v=v,
                 chamfer=chamfer, material=material)
    if counterbore:
        cd, cdep = counterbore
        out = pocket(out, circle(cd / 2), at=a, depth=cdep, u=u, v=v, material=material)
    if countersink:
        R, r = countersink / 2, diameter / 2
        over = max(R * 0.05, 1e-5)
        cs = offset_stack(circle(R), [(-(R - r), R - r), (over, -over)])
        cs = cs.material(material if material is not None else main_material(target))
        out = out - cs.place_on(a, u=u, v=v)
    return out


def panel_line(target: Solid, *, point, normal, width: float = 0.003, depth: float = 0.002, material=None) -> Solid:
    """Groove where the plane (point, normal) crosses the surface — wraps around any shape (panel seams).
    Uses an inward offset of the target (Solid.offset), so keep depth small vs the wall features."""
    from .primitives import box
    p = vec3(point, "point")
    n = unit(normal, "normal")
    L = _size(target) * 3
    slab = box(L, L, width).align("z", n).move(p)
    inner = target.offset(-depth)
    cutter = slab - inner
    cutter = cutter.material(material if material is not None else main_material(target))
    return target - cutter


def bolt_pattern(*, count: int, radius: float = 0.0, spacing=None, grid=None, angle: float = 0.0) -> list:
    """(u, v) positions for repeated features: circular (count + radius), linear (count + spacing=(du, dv)),
    or grid=(nu, nv, du, dv). Use with pocket/emboss/place_on: for u, v in bolt_pattern(...): ..."""
    if grid is not None:
        nu, nv, du, dv = grid
        us = (np.arange(nu) - (nu - 1) / 2) * du
        vs = (np.arange(nv) - (nv - 1) / 2) * dv
        return [(float(a), float(b)) for a in us for b in vs]
    if spacing is not None:
        du, dv = spacing
        k = np.arange(count) - (count - 1) / 2
        return [(float(i * du), float(i * dv)) for i in k]
    t = np.radians(angle) + np.arange(count) * 2 * np.pi / count
    return [(float(radius * np.cos(a)), float(radius * np.sin(a))) for a in t]
