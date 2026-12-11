"""2D regions (profiles) built on Manifold's CrossSection (Clipper2): booleans, offsets, fillets.

A Shape is a set of non-overlapping polygons with holes, in the XY plane (meters). Outer contours
are CCW, holes CW. Shapes are the input for extrude / revolve / sweep / loft.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import manifold3d as m3
import numpy as np

from ._util import GeomError, fmt, fmt_vec, segments_for
from .curves import Curve, Polyline

_JOIN = {"round": m3.JoinType.Round, "miter": m3.JoinType.Miter, "square": m3.JoinType.Square,
         "bevel": m3.JoinType.Bevel}


def _segs(r: float, segments: int | None) -> int:
    return segments_for(r, segments)


class Shape:
    """2D region. Combine with | (union), - (difference), & (intersection)."""

    __slots__ = ("cs",)

    def __init__(self, cs: m3.CrossSection | None = None):
        self.cs = cs if cs is not None else m3.CrossSection()

    # ------------------------------------------------------------- constructors
    @staticmethod
    def from_polygons(polys: Sequence, fill: str = "positive") -> "Shape":
        """From contours [(N,2) arrays]. Orientation is fixed automatically with fill='nonzero'/'evenodd'."""
        rule = {"positive": m3.FillRule.Positive, "nonzero": m3.FillRule.NonZero,
                "evenodd": m3.FillRule.EvenOdd, "negative": m3.FillRule.Negative}[fill]
        arrs = [np.ascontiguousarray(np.asarray(p, dtype=float)[:, :2]) for p in polys]
        return Shape(m3.CrossSection(arrs, rule))

    @staticmethod
    def from_curve(curve: Curve, spacing: float | None = None, count: int | None = None) -> "Shape":
        """Region enclosed by a closed 2D curve. Default: adaptive flattening (polyline vertices exact,
        arcs/Beziers by radius). spacing/count: uniform by length (corners kept)."""
        if curve.dim != 2:
            raise GeomError("Shape.from_curve needs a 2D curve", "build the profile with (x, y) points")
        if spacing is None and count is None:
            pts = curve.flatten()
        else:
            pts = curve.resample(spacing=spacing, count=count).pts
        if len(pts) > 2 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        return Shape.from_polygons([pts], fill="nonzero")

    # ------------------------------------------------------------- booleans
    def __or__(self, o: "Shape") -> "Shape":
        return Shape(self.cs + _cs(o))

    def __add__(self, o):
        return self.__or__(o)

    def __sub__(self, o: "Shape") -> "Shape":
        return Shape(self.cs - _cs(o))

    def __and__(self, o: "Shape") -> "Shape":
        return Shape(self.cs ^ _cs(o))

    # ------------------------------------------------------------- transforms
    def move(self, x: float = 0.0, y: float = 0.0) -> "Shape":
        if not np.isscalar(x):
            x, y = x[0], x[1]
        return Shape(self.cs.translate((float(x), float(y))))

    def rotate(self, deg: float, about=None) -> "Shape":
        if about is None:
            return Shape(self.cs.rotate(float(deg)))
        ax, ay = about
        return Shape(self.cs.translate((-ax, -ay)).rotate(float(deg)).translate((ax, ay)))

    def scale(self, sx: float, sy: float | None = None) -> "Shape":
        sy = sx if sy is None else sy
        out = Shape(self.cs.scale((float(sx), float(sy))))
        return out

    def mirror(self, axis: str = "x") -> "Shape":
        """Mirror across an axis line: 'x' flips x (mirror about the Y axis), 'y' flips y."""
        n = (1.0, 0.0) if axis == "x" else (0.0, 1.0)
        return Shape(self.cs.mirror(n))

    def symmetrize(self, axis: str = "x") -> "Shape":
        """Union with its mirror image (draw half a profile, get a symmetric one)."""
        return self | self.mirror(axis)

    def warp(self, fn) -> "Shape":
        """Apply vectorized fn((N,2) points) -> (N,2) to every vertex."""
        return Shape(self.cs.warp_batch(lambda p: np.asarray(fn(np.asarray(p)), dtype=float)))

    # ------------------------------------------------------------- offsets / rounding
    def offset(self, d: float, join: str = "round", segments: int | None = None, miter_limit: float = 2.0) -> "Shape":
        """Grow (d>0) or shrink (d<0) the region. join: round | miter | square | bevel."""
        if join not in _JOIN:
            raise GeomError(f"unknown join {join!r}", "use round, miter, square or bevel")
        seg = _segs(abs(d), segments) if join == "round" else 0
        return Shape(self.cs.offset(float(d), _JOIN[join], miter_limit, seg))

    def fillet(self, r: float, *, convex: bool = True, concave: bool = True, segments: int | None = None,
               where=None) -> "Shape":
        """Round corners with radius r (segments = per full circle, default by radius).

        Without `where`: morphological rounding (robust, also merges tiny features): convex corners by
        opening, concave corners by closing.
        where=fn(points (N,2)) -> bool mask: round only the selected contour vertices (exact arcs, other
        corners stay sharp), e.g. where=lambda p: p[:, 1] > 0 rounds only the top corners.
        """
        if where is not None:
            polys = []
            for c in self.polygons():
                mask = np.asarray(where(c), dtype=bool).reshape(-1)
                if mask.shape != (len(c),):
                    raise GeomError("fillet where= must return one bool per vertex")
                polys.append(_fillet_contour(c, r, mask, convex, concave, segments))
            return Shape.from_polygons(polys).simplify(max(r * 2e-5, 1e-7))
        s = self
        if convex:
            s = s.offset(-r, "miter", miter_limit=1e6).offset(r, "round", segments)
        if concave:
            s = s.offset(r, "miter", miter_limit=1e6).offset(-r, "round", segments)
        if s.is_empty() and not self.is_empty():
            raise GeomError(f"fillet({r:g}) erased the whole shape (radius larger than half its narrowest width)",
                            "use a smaller radius, or fillet(r, where=...) to round only selected corners")
        if not self.is_empty() and s.area < 0.5 * self.area:
            from . import diag
            diag.warn(f"fillet({r:g}) removed {100 * (1 - s.area / self.area):.0f}% of the shape's area",
                      "thin parts narrower than 2r disappear; use a smaller radius or fillet(where=)")
        # the offsets leave micro-edges (µm) where arcs meet straight edges; they collapse first in later bevels
        return s.simplify(max(r * 2e-5, 1e-7))

    def chamfer(self, d: float) -> "Shape":
        """Cut convex corners with 45-degree-ish chamfers of size ~d."""
        return self.offset(-d, "miter", miter_limit=1e6).offset(d, "bevel").simplify(max(d * 2e-5, 1e-7))

    def hull(self) -> "Shape":
        return Shape(self.cs.hull())

    def simplify(self, eps: float = 1e-6) -> "Shape":
        return Shape(self.cs.simplify(eps))

    def resample(self, spacing: float) -> "Shape":
        """Subdivide long edges so no edge exceeds `spacing` (corners kept). Useful before deforming."""
        polys = [Polyline(p, closed=True).resample(spacing=spacing).pts for p in self.polygons()]
        return Shape.from_polygons(polys)

    # ------------------------------------------------------------- queries
    def polygons(self) -> list[np.ndarray]:
        """Contours as (N,2) arrays. Outer CCW, holes CW."""
        return [np.asarray(p, dtype=float) for p in self.cs.to_polygons()]

    def parts(self) -> list["Shape"]:
        return [Shape(c) for c in self.cs.decompose()]

    @property
    def area(self) -> float:
        return float(self.cs.area())

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        b = self.cs.bounds()
        return np.array(b[:2]), np.array(b[2:])

    @property
    def size(self) -> np.ndarray:
        lo, hi = self.bounds
        return hi - lo

    @property
    def center(self) -> np.ndarray:
        lo, hi = self.bounds
        return (lo + hi) / 2

    def is_empty(self) -> bool:
        return self.cs.is_empty()

    def contains(self, pts) -> np.ndarray:
        """Vectorized point-in-region test for (N,2) points (nonzero winding over all contours)."""
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        w = np.zeros(len(p), dtype=int)
        for poly in self.polygons():
            a = poly
            b = np.roll(poly, -1, axis=0)
            ay, by = a[None, :, 1], b[None, :, 1]
            px, py = p[:, 0:1], p[:, 1:2]
            cross = (b[None, :, 0] - a[None, :, 0]) * (py - ay) - (px - a[None, :, 0]) * (by - ay)
            up = (ay <= py) & (by > py) & (cross > 0)
            down = (ay > py) & (by <= py) & (cross < 0)
            w += up.sum(1) - down.sum(1)
        return w != 0

    def describe(self, digits: int = 4) -> dict:
        lo, hi = self.bounds
        return {"area": fmt(self.area, digits), "bounds": [fmt_vec(lo, digits), fmt_vec(hi, digits)],
                "contours": len(self.polygons()), "verts": int(self.cs.num_vert())}

    def __repr__(self):
        d = self.describe()
        return f"<Shape area={d['area']} bounds={d['bounds']} contours={d['contours']}>"

    # ------------------------------------------------------------- 3D convenience
    def extrude(self, height: float, **kw):
        from .ops import extrude
        return extrude(self, height=height, **kw)

    def revolve(self, **kw):
        from .ops import revolve
        return revolve(self, **kw)


def _fillet_contour(c: np.ndarray, r: float, mask, convex: bool, concave: bool, segments) -> np.ndarray:
    """Replace selected corners of a closed contour by tangent arcs (radius clamped to half the edges)."""
    n = len(c)
    ccw = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]) > 0
    nfull = _segs(r, segments)
    out = []
    for i in range(n):
        a, b, d = c[i - 1], c[i], c[(i + 1) % n]
        if not mask[i]:
            out.append(b[None]); continue
        u1, u2 = a - b, d - b
        l1, l2 = np.linalg.norm(u1), np.linalg.norm(u2)
        if l1 < 1e-12 or l2 < 1e-12:
            out.append(b[None]); continue
        u1, u2 = u1 / l1, u2 / l2
        cross = (b - a)[0] * (d - b)[1] - (b - a)[1] * (d - b)[0]
        is_convex = (cross > 0) == ccw
        if (is_convex and not convex) or (not is_convex and not concave):
            out.append(b[None]); continue
        theta = math.acos(float(np.clip(np.dot(u1, u2), -1, 1)))
        if theta > math.pi - 1e-3:
            out.append(b[None]); continue
        tl = min(r / math.tan(theta / 2), 0.5 * l1, 0.5 * l2)
        rr = tl * math.tan(theta / 2)
        t1, t2 = b + u1 * tl, b + u2 * tl
        bis = (u1 + u2) / np.linalg.norm(u1 + u2)
        ctr = b + bis * (rr / math.sin(theta / 2))
        turn = math.pi - theta
        k = max(1, int(math.ceil(turn / (2 * math.pi) * nfull)))
        v1, v2 = t1 - ctr, t2 - ctr
        w = np.linspace(0, 1, k + 1)[:, None]
        out.append(ctr + (np.sin((1 - w) * turn) * v1 + np.sin(w * turn) * v2) / math.sin(turn))
    return np.vstack(out)


def _cs(o) -> m3.CrossSection:
    if isinstance(o, Shape):
        return o.cs
    raise GeomError(f"expected a Shape, got {type(o).__name__}", "2D booleans only combine Shape objects")


# ================================================================= 2D primitives

def rect(w: float, h: float, *, center=True, corner_radius: float = 0.0, segments: int | None = None) -> Shape:
    """Rectangle w x h. center=True centers at origin, False puts the min corner at origin.
    corner_radius rounds the four corners."""
    if w <= 0 or h <= 0:
        raise GeomError(f"rect needs positive size, got {w} x {h}")
    if corner_radius > 0:
        r = min(corner_radius, w / 2 - 1e-9, h / 2 - 1e-9)
        s = Shape(m3.CrossSection.square((w - 2 * r, h - 2 * r), True)).offset(r, "round", segments)
    else:
        s = Shape(m3.CrossSection.square((w, h), True))
    return s if center else s.move(w / 2, h / 2)


def rounded_rect(w: float, h: float, r: float, *, center=True, segments: int | None = None) -> Shape:
    return rect(w, h, center=center, corner_radius=r, segments=segments)


def circle(r: float, *, segments: int | None = None, center=(0.0, 0.0)) -> Shape:
    if r <= 0:
        raise GeomError(f"circle radius must be > 0, got {r}")
    return Shape(m3.CrossSection.circle(float(r), _segs(r, segments))).move(*center)


def ellipse(rx: float, ry: float, *, segments: int | None = None) -> Shape:
    n = _segs(max(rx, ry), segments)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return Shape.from_polygons([np.column_stack([rx * np.cos(t), ry * np.sin(t)])])


def polygon(points, *, fill: str = "nonzero") -> Shape:
    """Region from one contour [(x,y), ...]. Orientation does not matter."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or len(p) < 3:
        raise GeomError("polygon needs >= 3 (x, y) points")
    return Shape.from_polygons([p[:, :2]], fill=fill)


def ngon(n: int, r: float, *, rotation: float = 0.0, inscribed: bool = False) -> Shape:
    """Regular n-gon with circumradius r (or inradius when inscribed=True). One vertex at +x (rotation=0)."""
    R = r / math.cos(math.pi / n) if inscribed else r
    t = np.radians(rotation) + np.arange(n) * 2 * np.pi / n
    return polygon(np.column_stack([R * np.cos(t), R * np.sin(t)]))


def star(n: int, r_outer: float, r_inner: float, *, rotation: float = 90.0) -> Shape:
    t = np.radians(rotation) + np.arange(2 * n) * np.pi / n
    r = np.where(np.arange(2 * n) % 2 == 0, r_outer, r_inner)
    return polygon(np.column_stack([r * np.cos(t), r * np.sin(t)]))


def slot(length: float, width: float, *, segments: int | None = None) -> Shape:
    """Stadium/obround: total length along x (including round ends), width along y. Centered."""
    r = width / 2
    if length < width:
        raise GeomError("slot length must be >= width")
    return Shape(m3.CrossSection.square((length - width, 1e-9), True)).offset(r, "round", segments) if length > width \
        else circle(r, segments=segments)


def ring(r_outer: float, r_inner: float, *, segments: int | None = None) -> Shape:
    """Annulus."""
    if r_inner >= r_outer:
        raise GeomError("ring needs r_inner < r_outer")
    n = _segs(r_outer, segments)
    return circle(r_outer, segments=n) - circle(r_inner, segments=n)


def sector(r: float, start: float, end: float, *, r_inner: float = 0.0, segments: int | None = None) -> Shape:
    """Pie slice / annular sector between angles (degrees, CCW from +x)."""
    n = max(2, int(math.ceil(_segs(r, segments) * abs(end - start) / 360)))
    t = np.radians(np.linspace(start, end, n + 1))
    outer = np.column_stack([r * np.cos(t), r * np.sin(t)])
    if r_inner > 0:
        inner = np.column_stack([r_inner * np.cos(t[::-1]), r_inner * np.sin(t[::-1])])
        return polygon(np.vstack([outer, inner]))
    return polygon(np.vstack([[[0.0, 0.0]], outer]))


def stroke(curve, width: float, *, join: str = "round", cap: str = "round", spacing: float | None = None) -> Shape:
    """Thicken an open or closed 2D curve/polyline into a region of given width."""
    if isinstance(curve, Curve):
        pts = curve.points() if spacing is None else curve.resample(spacing=spacing).pts
        closed = curve.closed
    else:
        pts = np.asarray(curve, dtype=float)
        closed = False
    r = width / 2
    segs = []
    n = len(pts)
    rng = range(n) if closed else range(n - 1)
    for i in rng:
        a, b = pts[i], pts[(i + 1) % n]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-12:
            continue
        nrm = np.array([-d[1], d[0]]) / L * r
        segs.append(m3.CrossSection([np.array([a - nrm, b - nrm, b + nrm, a + nrm])]))
    out = m3.CrossSection.batch_boolean(segs, m3.OpType.Add) if segs else m3.CrossSection()
    if join == "round":
        joints = pts if (closed or cap == "round") else pts[1:-1]
        circ = [m3.CrossSection.circle(r, _segs(r, None)).translate(tuple(p)) for p in joints]
        if circ:
            out = m3.CrossSection.batch_boolean([out] + circ, m3.OpType.Add)
    elif join == "miter" and n > 2:
        # fill joint wedges with the convex hull of the two quads' end caps
        wedges = []
        jr = range(n) if closed else range(1, n - 1)
        for i in jr:
            p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % n]
            d1, d2 = p1 - p0, p2 - p1
            if np.linalg.norm(d1) < 1e-12 or np.linalg.norm(d2) < 1e-12:
                continue
            n1 = np.array([-d1[1], d1[0]]) / np.linalg.norm(d1) * r
            n2 = np.array([-d2[1], d2[0]]) / np.linalg.norm(d2) * r
            wedges.append(m3.CrossSection([np.array([p1 - n1, p1 + n1, p1 - n2, p1 + n2])]).hull())
        if wedges:
            out = m3.CrossSection.batch_boolean([out] + wedges, m3.OpType.Add)
    if not closed and cap == "square":
        for a, b in ((pts[0], pts[1]), (pts[-1], pts[-2])):
            d = (a - b) / np.linalg.norm(a - b)
            nrm = np.array([-d[1], d[0]]) * r
            out = out + m3.CrossSection([np.array([a - nrm, a + d * r - nrm, a + d * r + nrm, a + nrm])])
    elif not closed and cap == "round" and join != "round":
        for p in (pts[0], pts[-1]):
            out = out + m3.CrossSection.circle(r, _segs(r, None)).translate(tuple(p))
    return Shape(out)


def gear(*, teeth: int, module: float, pressure_angle: float = 20.0, bore: float = 0.0,
         clearance: float = 0.25, backlash: float = 0.0, points_per_flank: int = 6) -> Shape:
    """Involute spur gear profile centred at the origin. Pitch diameter = module * teeth, tip radius =
    pitch + module, root radius = pitch - (1 + clearance) * module. Phase: a TOOTH is centred on +X.
    backlash (m) thins every tooth by that arc length at the pitch circle (0 = tight mesh).
    Mesh two gears with gear_mesh()."""
    z = int(teeth)
    if z < 6:
        raise GeomError("gear needs at least 6 teeth")
    mdl = float(module)
    rp = mdl * z / 2
    rb = rp * math.cos(math.radians(pressure_angle))
    ra = rp + mdl
    rf = max(rp - (1 + clearance) * mdl, 0.5 * rb)

    def inv(a):
        return math.tan(a) - a

    # angle where involute reaches pitch radius
    ap = math.acos(rb / rp)
    half_tooth = math.pi / (2 * z) + inv(ap) - (backlash / 2) / rp  # half angular thickness at base circle
    r_start = max(rb, rf)
    rs = np.linspace(r_start, ra, points_per_flank)
    al = np.arccos(np.clip(rb / rs, -1, 1))
    th = np.tan(al) - al  # involute polar angle
    pts = []
    for k in range(z):
        c = 2 * math.pi * k / z
        right = c - half_tooth + th  # flank going up (CCW side)
        left = c + half_tooth - th
        flank1 = np.column_stack([rs * np.cos(right), rs * np.sin(right)])
        flank2 = np.column_stack([rs * np.cos(left), rs * np.sin(left)])[::-1]
        root_a = c - half_tooth
        pts.append(np.array([[rf * math.cos(root_a), rf * math.sin(root_a)]]))
        pts.append(flank1)
        pts.append(flank2)
        root_b = c + half_tooth
        pts.append(np.array([[rf * math.cos(root_b), rf * math.sin(root_b)]]))
    s = polygon(np.vstack(pts))
    if bore > 0:
        s = s - circle(bore / 2)
    return s


def text_unsupported(*_a, **_k):  # pragma: no cover
    raise GeomError("text is not supported", "draw letters from strokes: stroke(polyline(...), width)")


_FONTS = {}


def _font_path(font: str | None) -> str:
    from importlib.resources import files
    if font is None or font in ("sans", "regular"):
        return str(files("ag3nd") / "fonts" / "DejaVuSans.ttf")
    if font == "bold":
        return str(files("ag3nd") / "fonts" / "DejaVuSans-Bold.ttf")
    return font


def text(s: str, size: float = 0.1, *, font: str | None = None, align: str = "left", valign: str = "baseline",
         letter_spacing: float = 0.0, line_spacing: float = 1.2, curve_points: int = 4) -> Shape:
    """Text outline as a Shape. size = em height in meters (capital letters are ~0.73*size tall).
    font: None/'sans', 'bold', or a path to a .ttf/.otf. align: left|center|right; valign: baseline|bottom|
    center|top. Multi-line with '\n'. Engrave/emboss it with pocket()/emboss() or extrude()."""
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont
    path = _font_path(font)
    ft = _FONTS.get(path)
    if ft is None:
        try:
            ft = _FONTS[path] = TTFont(path)
        except Exception as e:
            raise GeomError(f"cannot load font {path!r}: {e}", "use font=None, 'bold' or a valid .ttf path") from e
    gs = ft.getGlyphSet()
    cmap = ft.getBestCmap()
    upem = ft["head"].unitsPerEm
    sc = size / upem
    hmtx = ft["hmtx"]

    class _Pen(BasePen):
        def __init__(self, glyphset):
            super().__init__(glyphset)
            self.contours, self.cur = [], []

        def _moveTo(self, p):
            self.cur = [p]

        def _lineTo(self, p):
            self.cur.append(p)

        def _curveToOne(self, p1, p2, p3):
            p0 = np.array(self.cur[-1], float)
            P = np.array([p1, p2, p3], float)
            for t in np.linspace(0, 1, curve_points + 1)[1:]:
                q = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * P[0] + 3 * (1 - t) * t * t * P[1] + t ** 3 * P[2]
                self.cur.append(tuple(q))

        def _qCurveToOne(self, p1, p2):
            p0 = np.array(self.cur[-1], float)
            a, b = np.array(p1, float), np.array(p2, float)
            for t in np.linspace(0, 1, curve_points + 1)[1:]:
                self.cur.append(tuple((1 - t) ** 2 * p0 + 2 * (1 - t) * t * a + t * t * b))

        def _closePath(self):
            if len(self.cur) > 2:
                self.contours.append(np.array(self.cur, float))
            self.cur = []

        _endPath = _closePath

    lines = s.split("\n")
    all_shapes = []
    widths = []
    for li, line in enumerate(lines):
        x = 0.0
        polys = []
        for ch in line:
            gname = cmap.get(ord(ch))
            if gname is None:
                gname = ".notdef"
            pen = _Pen(gs)
            gs[gname].draw(pen)
            for c in pen.contours:
                polys.append(c * sc + np.array([x, -li * line_spacing * size]))
            x += hmtx[gname][0] * sc + letter_spacing * size
        widths.append(x)
        all_shapes.append(Shape.from_polygons(polys, fill="nonzero") if polys else Shape())
    out = Shape()
    for li, sh in enumerate(all_shapes):
        dx = {"left": 0.0, "center": -widths[li] / 2, "right": -widths[li]}[align]
        out = out | sh.move(dx, 0)
    if out.is_empty():
        return out
    lo, hi = out.bounds
    dy = {"baseline": 0.0, "bottom": -lo[1], "center": -(lo[1] + hi[1]) / 2, "top": -hi[1]}[valign]
    return out.move(0, dy)



def gear_mesh(teeth_a: int, teeth_b: int, *, module: float, angle: float = 0.0):
    """Placement for gear B meshing with gear A (A at the origin, unrotated: tooth on +X).
    angle: direction of B's centre from A's centre (deg, CCW from +X).
    Returns (centre_xy, rotation_deg_for_B):  B = gear(teeth=teeth_b, module=m).rotate(rot).move(*centre)
    (for extruded gears: .rotate(z=rot).move(cx, cy, 0)). Teeth interlock with zero overlap."""
    a = module * (teeth_a + teeth_b) / 2
    th = math.radians(angle)
    centre = (a * math.cos(th), a * math.sin(th))
    pb = 360.0 / teeth_b
    rot = 180.0 + 0.5 * pb + angle + angle * teeth_a / teeth_b
    return centre, rot
