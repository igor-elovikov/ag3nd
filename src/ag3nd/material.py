"""PBR materials (glTF metallic-roughness) with a small preset library."""
from __future__ import annotations

import colorsys
import hashlib
from dataclasses import dataclass, field

import numpy as np

from ._util import GeomError


@dataclass(frozen=True)
class Material:
    name: str
    color: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)  # sRGB 0..1 + alpha
    metallic: float = 0.0
    roughness: float = 0.6
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    double_sided: bool = False

    def with_(self, **kw) -> "Material":
        """Copy with changed fields. Keys: name, color, alpha, metallic, roughness, emissive, double_sided.
        emissive accepts True (glow in the base color), a strength number, or a color."""
        valid = {"name", "color", "alpha", "metallic", "roughness", "emissive", "double_sided"}
        bad = set(kw) - valid
        if bad:
            raise GeomError(f"unknown material field(s) {sorted(bad)}", f"valid: {sorted(valid)}")
        d = dict(name=self.name, color=self.color, metallic=self.metallic, roughness=self.roughness,
                 emissive=self.emissive, double_sided=self.double_sided)
        if "color" in kw:
            d["color"] = _rgba(kw["color"])
        if "alpha" in kw:
            d["color"] = tuple(d["color"][:3]) + (float(kw["alpha"]),)
        for k in ("name", "metallic", "roughness", "double_sided"):
            if k in kw:
                d[k] = kw[k]
        if "metallic" in kw or "roughness" in kw:
            for k in ("metallic", "roughness"):
                v = float(d[k])
                if not 0 <= v <= 1:
                    raise GeomError(f"material {k} must be in 0..1, got {v}")
                d[k] = v
        if "emissive" in kw:
            e = kw["emissive"]
            if e is True:
                d["emissive"] = tuple(d["color"][:3])
            elif e is False or e is None:
                d["emissive"] = (0.0, 0.0, 0.0)
            elif np.isscalar(e) and not isinstance(e, str):
                d["emissive"] = tuple(float(e) * c for c in d["color"][:3])
            else:
                d["emissive"] = tuple(_rgba(e)[:3])
        return Material(**d)

    def describe(self) -> str:
        r, g, b, a = self.color
        s = f"{self.name} #{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
        if a < 1:
            s += f" a={a:.2f}"
        if self.metallic:
            s += f" metal={self.metallic:g}"
        s += f" rough={self.roughness:g}"
        if any(self.emissive):
            s += " emissive"
        return s


def _hex(h: str) -> tuple[float, float, float, float]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) not in (6, 8):
        raise GeomError(f"bad hex color {h!r}", "use '#rrggbb' or '#rrggbbaa'")
    v = [int(h[i:i + 2], 16) / 255 for i in range(0, len(h), 2)]
    return tuple(v + [1.0] * (4 - len(v)))  # type: ignore


def _rgba(c) -> tuple[float, float, float, float]:
    if isinstance(c, str):
        if c.startswith("#"):
            return _hex(c)
        if c in NAMED_COLORS:
            return _hex(NAMED_COLORS[c])
        raise GeomError(f"unknown color {c!r}", "use '#rrggbb', an (r,g,b) tuple in 0..1, or a named color")
    t = tuple(float(x) for x in c)
    if any(x > 1.0 for x in t):
        t = tuple(x / 255 for x in t)
    if len(t) == 3:
        t = t + (1.0,)
    if len(t) != 4:
        raise GeomError(f"color needs 3 or 4 components, got {c!r}")
    return t  # type: ignore


NAMED_COLORS = {
    "white": "#f2f2f2", "black": "#151515", "gray": "#808080", "grey": "#808080", "red": "#c0392b",
    "green": "#2e8b57", "blue": "#2f6db5", "yellow": "#e8c547", "orange": "#e67e22", "purple": "#8e44ad",
    "brown": "#7b5233", "cyan": "#2bb3c0", "pink": "#e88aa8",
}

PRESETS: dict[str, Material] = {m.name: m for m in [
    Material("default", (0.75, 0.75, 0.75, 1.0), 0.0, 0.6),
    Material("steel", (0.62, 0.63, 0.65, 1.0), 1.0, 0.35),
    Material("dark_steel", (0.25, 0.26, 0.28, 1.0), 1.0, 0.45),
    Material("iron", (0.36, 0.35, 0.34, 1.0), 1.0, 0.6),
    Material("aluminum", (0.85, 0.86, 0.88, 1.0), 1.0, 0.3),
    Material("brass", (0.80, 0.62, 0.30, 1.0), 1.0, 0.3),
    Material("gold", (1.0, 0.77, 0.34, 1.0), 1.0, 0.2),
    Material("copper", (0.86, 0.50, 0.36, 1.0), 1.0, 0.3),
    Material("silver", (0.93, 0.93, 0.95, 1.0), 1.0, 0.2),
    Material("wood", (0.55, 0.38, 0.22, 1.0), 0.0, 0.7),
    Material("dark_wood", (0.30, 0.19, 0.11, 1.0), 0.0, 0.7),
    Material("light_wood", (0.78, 0.63, 0.42, 1.0), 0.0, 0.65),
    Material("plastic", (0.85, 0.85, 0.85, 1.0), 0.0, 0.45),
    Material("plastic_black", (0.07, 0.07, 0.08, 1.0), 0.0, 0.4),
    Material("plastic_white", (0.92, 0.92, 0.92, 1.0), 0.0, 0.4),
    Material("rubber", (0.10, 0.10, 0.10, 1.0), 0.0, 0.9),
    Material("glass", (0.85, 0.92, 0.95, 0.3), 0.0, 0.05),
    Material("stone", (0.55, 0.53, 0.50, 1.0), 0.0, 0.9),
    Material("dark_stone", (0.32, 0.31, 0.30, 1.0), 0.0, 0.9),
    Material("brick", (0.60, 0.28, 0.20, 1.0), 0.0, 0.85),
    Material("concrete", (0.66, 0.66, 0.64, 1.0), 0.0, 0.95),
    Material("plaster", (0.90, 0.88, 0.84, 1.0), 0.0, 0.9),
    Material("roof_tile", (0.55, 0.22, 0.15, 1.0), 0.0, 0.8),
    Material("leather", (0.40, 0.23, 0.13, 1.0), 0.0, 0.65),
    Material("cloth", (0.55, 0.15, 0.15, 1.0), 0.0, 0.95),
    Material("bone", (0.89, 0.85, 0.74, 1.0), 0.0, 0.6),
    Material("skin", (0.85, 0.65, 0.53, 1.0), 0.0, 0.6),
    Material("bark", (0.33, 0.24, 0.17, 1.0), 0.0, 0.95),
    Material("foliage", (0.25, 0.50, 0.20, 1.0), 0.0, 0.8),
    Material("grass", (0.35, 0.58, 0.25, 1.0), 0.0, 0.9),
    Material("dirt", (0.42, 0.32, 0.22, 1.0), 0.0, 1.0),
    Material("sand", (0.85, 0.76, 0.55, 1.0), 0.0, 0.95),
    Material("water", (0.20, 0.45, 0.65, 0.7), 0.0, 0.1),
    Material("crystal", (0.55, 0.80, 0.95, 0.85), 0.0, 0.1, (0.05, 0.15, 0.25)),
    Material("emissive", (1.0, 0.9, 0.6, 1.0), 0.0, 0.5, (1.0, 0.9, 0.6)),
    Material("screen", (0.03, 0.04, 0.05, 1.0), 0.0, 0.15),
]}


_REGISTRY: dict[str, "Material"] = {}   # materials given an explicit look in the current piece build
_WARNED: set[str] = set()


def material(spec=None, **kw) -> Material:
    """Resolve a material: Material | preset name ('steel', 'wood', ...) | '#rrggbb' | (r,g,b[,a]).

    Keywords override fields: name, color, alpha, metallic (0..1), roughness (0..1), emissive (True |
    strength | color), double_sided. e.g. material('steel', roughness=0.2), material('#ff3b2f',
    name='led', emissive=True). Unknown names become a new material with a stable auto color
    (so 'hull_paint' just works); a hex color is named after the hex unless name= is given.
    """
    if spec is None:
        base = PRESETS["default"]
    elif isinstance(spec, str) and spec in _REGISTRY:
        base = _REGISTRY[spec]          # defined earlier in this piece (custom colour/finish) -> reuse it
    elif isinstance(spec, Material):
        base = spec
    elif isinstance(spec, str) and spec in PRESETS:
        base = PRESETS[spec]
    elif isinstance(spec, str) and (spec.startswith("#") or spec in NAMED_COLORS):
        base = Material(kw.pop("name", spec.lstrip("#") if spec.startswith("#") else spec), _rgba(spec))
    elif isinstance(spec, str):
        base = Material(spec, auto_color(spec))
        if "color" not in kw and spec not in _WARNED:
            _WARNED.add(spec)
            from . import diag
            diag.warn(f"material {spec!r} has no colour: an automatic colour was assigned",
                      f"define it once with material({spec!r}, color=..., roughness=...) — later uses by name reuse it")
    else:
        base = Material(kw.pop("name", "color"), _rgba(spec))
    out = base.with_(**kw) if kw else base
    if kw or isinstance(spec, Material) or (isinstance(spec, str) and spec.startswith("#")):
        prev = _REGISTRY.get(out.name)
        if prev is not None and _look(prev) != _look(out) and "redef:" + out.name not in _WARNED:
            _WARNED.add("redef:" + out.name)
            from . import diag
            diag.warn(f"material {out.name!r} redefined with a different look in this piece: materials are identified "
                      "by name (export, booleans and paint keep one of them)",
                      f"give each look its own name, e.g. material({out.name!r}, ..., name='{out.name}_2')")
        _REGISTRY[out.name] = out
    return out


def _look(m) -> tuple:
    return (tuple(np.round(np.asarray(m.color, float), 4)), round(float(m.metallic), 4), round(float(m.roughness), 4))


def auto_color(name: str) -> tuple[float, float, float, float]:
    h = int(hashlib.md5(name.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    r, g, b = colorsys.hls_to_rgb(h, 0.55, 0.45)
    return (r, g, b, 1.0)


def id_color(i: int) -> tuple[float, float, float]:
    """Distinct categorical color for part/piece ID renders (golden-ratio hue walk)."""
    h = (i * 0.618033988749895 + 0.13) % 1.0
    l = 0.55 if i % 2 == 0 else 0.42
    s = 0.65 if (i // 2) % 2 == 0 else 0.85
    return colorsys.hls_to_rgb(h, l, s)
