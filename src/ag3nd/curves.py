"""Curves: polylines, splines, arcs, helices, SVG-like paths; robust arc-length resampling; frames.

Every curve is parametric over u in [0, nseg]. Arc length is computed with Gauss-Legendre
quadrature and inverted with safeguarded Newton, so `resample(spacing=...)` yields points
uniformly spaced *by length*. Curves can be 2D (profiles, x/y) or 3D (paths).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ._util import (GeomError, Z, X, Y, apply_m, apply_m_dir, any_perp, m_mirror, m_rotate, m_scale,
                    m_translate, normalize_rows, points3, unit, vec3, ramp)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)
_SUB = 4  # quadrature sub-intervals per segment


class Curve:
    """Base class. Subclasses implement _eval(u), _deriv(u) and nseg; u in [0, nseg]."""

    closed: bool = False
    dim: int = 3

    # -- to implement
    @property
    def nseg(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def _eval(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _deriv(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _corner_knots(self, angle: float) -> list[float]:
        """Parameter values (interior knots) where the tangent is discontinuous by more than `angle` deg."""
        return []

    def _map(self, m: np.ndarray) -> "Curve":  # pragma: no cover
        raise NotImplementedError

    # -- arc length machinery
    def _table(self):
        if getattr(self, "_tab", None) is None:
            n = self.nseg * _SUB
            a = np.arange(n) / _SUB
            b = a + 1.0 / _SUB
            half = (b - a)[:, None] / 2
            mid = (a + b)[:, None] / 2
            u = (mid + half * _GL_X[None, :]).reshape(-1)
            speed = np.linalg.norm(self._deriv(u), axis=1).reshape(n, -1)
            seg_len = (speed * _GL_W[None, :]).sum(1) * half[:, 0]
            cum = np.concatenate([[0.0], np.cumsum(seg_len)])
            self._tab = (np.concatenate([a, [float(self.nseg)]]), cum)
        return self._tab

    @property
    def length(self) -> float:
        return float(self._table()[1][-1])

    def _len_between(self, a: np.ndarray, u: np.ndarray) -> np.ndarray:
        half = (u - a)[:, None] / 2
        mid = (u + a)[:, None] / 2
        x = (mid + half * _GL_X[None, :]).reshape(-1)
        sp = np.linalg.norm(self._deriv(x), axis=1).reshape(len(u), -1)
        return (sp * _GL_W[None, :]).sum(1) * half[:, 0]

    def u_at_length(self, s) -> np.ndarray:
        """Parameter u for arc lengths s (meters from start). Vectorized, safeguarded Newton."""
        knots, cum = self._table()
        s = np.clip(np.asarray(s, dtype=float).reshape(-1), 0.0, cum[-1])
        j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(knots) - 2)
        a = knots[j]
        lo, hi = a.copy(), knots[j + 1].copy()
        base = cum[j]
        span = np.maximum(cum[j + 1] - cum[j], 1e-300)
        u = lo + (hi - lo) * np.clip((s - base) / span, 0, 1)  # linear initial guess
        for _ in range(12):
            g = base + self._len_between(a, u) - s
            hi = np.where(g > 0, u, hi)
            lo = np.where(g <= 0, u, lo)
            d = np.linalg.norm(self._deriv(u), axis=1)
            ok = d > 1e-15
            un = np.where(ok, u - g / np.where(ok, d, 1.0), 0.5 * (lo + hi))
            bad = (un < lo) | (un > hi)
            un = np.where(bad, 0.5 * (lo + hi), un)
            done = np.max(np.abs(un - u), initial=0.0) < 1e-12
            u = un
            if done:
                break
        return u

    def u_at(self, t) -> np.ndarray:
        """Parameter u for normalized arc length t in [0,1]."""
        return self.u_at_length(np.asarray(t, dtype=float) * self.length)

    # -- public evaluation (t = normalized arc length)
    def point(self, t) -> np.ndarray:
        """Point(s) at normalized arc-length t in [0,1] (scalar -> (dim,), array -> (N,dim))."""
        scalar = np.isscalar(t)
        p = self._eval(self.u_at(t))
        return p[0] if scalar else p

    def tangent(self, t) -> np.ndarray:
        scalar = np.isscalar(t)
        d = normalize_rows(self._deriv(self.u_at(t)))
        return d[0] if scalar else d

    @property
    def start(self) -> np.ndarray:
        return self._eval(np.array([0.0]))[0]

    @property
    def end(self) -> np.ndarray:
        return self._eval(np.array([float(self.nseg)]))[0]

    def _spans(self, corners: bool, corner_angle: float) -> list[tuple[float, float]]:
        ks = sorted(set(self._corner_knots(corner_angle))) if corners else []
        b = [0.0] + [k for k in ks if 0 < k < self.nseg] + [float(self.nseg)]
        return list(zip(b[:-1], b[1:]))

    def resample_u(self, *, spacing: float | None = None, count: int | None = None,
                   keep_corners: bool = True, corner_angle: float = 20.0) -> np.ndarray:
        """Parameter values uniformly spaced by arc length; corners (if kept) are always included.

        For open curves the result includes both endpoints. For closed curves the end point (== start)
        is omitted.
        """
        if (spacing is None) == (count is None):
            raise GeomError("resample needs exactly one of spacing= or count=",
                            "e.g. curve.resample(spacing=0.01) or curve.resample(count=64)")
        knots, cum = self._table()
        spans = self._spans(keep_corners, corner_angle)
        span_len = []
        for a, b in spans:
            span_len.append((float(self._len_at_u(a)), float(self._len_at_u(b))))
        total = cum[-1]
        if total <= 0:
            raise GeomError("curve has zero length", "check that the control points are not all identical")
        if spacing is not None:
            if spacing <= 0:
                raise GeomError("spacing must be > 0")
            nseg_span = [max(1, int(round((lb - la) / spacing))) for la, lb in span_len]
        else:
            nsegs_total = count if self.closed else count - 1
            if nsegs_total < len(spans):
                nsegs_total = len(spans)
            raw = np.array([(lb - la) / total * nsegs_total for la, lb in span_len])
            nseg_span = np.maximum(1, np.floor(raw)).astype(int)
            # distribute remainder by largest fractional part
            rem = nsegs_total - nseg_span.sum()
            order = np.argsort(-(raw - np.floor(raw)))
            for i in range(int(max(rem, 0))):
                nseg_span[order[i % len(order)]] += 1
            nseg_span = list(nseg_span)
        targets = []
        for (la, lb), k in zip(span_len, nseg_span):
            targets.append(np.linspace(la, lb, k + 1)[:-1])
        targets.append([total])
        s = np.concatenate(targets)
        u = self.u_at_length(s)
        # snap corners / ends exactly
        u[0] = 0.0
        u[-1] = float(self.nseg)
        idx = np.cumsum([0] + list(nseg_span))
        for (a, _), i in zip(spans, idx[:-1]):
            u[i] = a
        if self.closed:
            u = u[:-1]
        return u

    def _len_at_u(self, u):
        """Arc length from start to parameter u (scalar or array)."""
        knots, cum = self._table()
        scalar = np.isscalar(u)
        uu = np.atleast_1d(np.asarray(u, dtype=float))
        j = np.clip(np.searchsorted(knots, uu, side="right") - 1, 0, len(knots) - 2)
        out = cum[j] + self._len_between(knots[j], uu)
        return float(out[0]) if scalar else out

    def resample(self, *, spacing: float | None = None, count: int | None = None, keep_corners: bool = True,
                 corner_angle: float = 20.0) -> "Polyline":
        """Polyline with points uniformly spaced by arc length. Corners are preserved when keep_corners."""
        u = self.resample_u(spacing=spacing, count=count, keep_corners=keep_corners, corner_angle=corner_angle)
        return Polyline(self._eval(u), closed=self.closed)

    def sample(self, n: int) -> np.ndarray:
        """n points uniform in *parameter* (not length). Prefer resample() for uniform spacing."""
        u = np.linspace(0, self.nseg, n if not self.closed else n + 1)
        if self.closed:
            u = u[:-1]
        return self._eval(u)

    def points(self, spacing: float | None = None, count: int | None = None) -> np.ndarray:
        """Convenience: resampled points as an (N, dim) array (default ~ 64 points or 1 per 1/64 length)."""
        if spacing is None and count is None:
            count = max(8, 16 * self.nseg if not isinstance(self, Polyline) else len(self._p))
            if isinstance(self, Polyline):
                return self._p.copy()
        return self.resample(spacing=spacing, count=count).pts

    def auto_count(self, angle_step: float = 7.5, max_spacing: float | None = None) -> int:
        """Sample count so the tangent turns at most ~angle_step degrees between samples."""
        n = max(64, 32 * self.nseg)
        u = np.linspace(0, self.nseg, n)
        t = normalize_rows(self._deriv(u))
        turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", t[:-1], t[1:]), -1, 1))).sum()
        cnt = int(math.ceil(turn / angle_step)) + 2
        if max_spacing:
            cnt = max(cnt, int(math.ceil(self.length / max_spacing)) + 1)
        return int(np.clip(cnt, 8, 2000))

    # -- frames
    def frames(self, *, spacing: float | None = None, count: int | None = None, up=Z, mode: str = "rmf",
               twist=0.0, keep_corners: bool = True, corner_angle: float | None = None) -> "Frames":
        """Orientation frames along the curve.

        Frame axes: t = tangent, up, side = t x up (the RIGHT side when looking along the path).
        A profile point (x, y) maps to pos + x*side + y*up.
        mode='rmf' : rotation-minimizing frames (double reflection); `up` only sets the start orientation.
                     Closed curves get the end/start twist mismatch distributed along the length.
        mode='up'  : frames keep `up` as vertical as possible (roads, rails, fences, mouldings).
        twist      : extra roll in degrees: number (total, ramped 0->value), (start,end), keys or f(t).
        Polylines: every vertex is always a sample (mitered joint); spacing/count only add samples between.
        """
        poly = isinstance(self, Polyline)
        ca = (0.5 if poly else 20.0) if corner_angle is None else corner_angle
        if spacing is None and count is None:
            if poly:
                spacing = self.length  # one sample per vertex
            else:
                count = self.auto_count()
        u = self.resample_u(spacing=spacing, count=count, keep_corners=keep_corners, corner_angle=ca)
        return Frames.from_curve(self, u, up=up, mode=mode, twist=twist, corner_angle=ca)

    def flatten(self, *, angle: float | None = None, segments: int | None = None) -> np.ndarray:
        """Adaptive points for drawing/profiles: polyline vertices are kept exactly, curved parts get
        ~segments_for(radius) points per full turn (or a fixed `angle` step in degrees).
        Closed curves omit the repeated end point."""
        if isinstance(self, Polyline):
            return self._p.copy()
        if isinstance(self, Composite):
            out = []
            for k, c in enumerate(self.parts):
                p = c.flatten(angle=angle, segments=segments) if not c.closed else c.flatten(angle=angle,
                                                                                         segments=segments)
                if c.closed:
                    p = np.vstack([p, p[:1]])
                out.append(p if k == 0 else p[1:])
            pts = np.vstack(out)
            if self.closed and len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-12):
                pts = pts[:-1]
            return pts
        fixed = getattr(self, "_fixed_count", None)
        if fixed:
            n = int(fixed)
        else:
            nn = max(64, 32 * self.nseg)
            uu = np.linspace(0, self.nseg, nn)
            tt = normalize_rows(self._deriv(uu))
            turn = float(np.arccos(np.clip(np.einsum("ij,ij->i", tt[:-1], tt[1:]), -1, 1)).sum())
            if turn < 1e-6:
                n = 1
            else:
                if angle is None:
                    from ._util import segments_for
                    radius = self.length / turn
                    step = 2 * math.pi / segments_for(radius, segments)
                else:
                    step = math.radians(angle)
                n = max(1, int(math.ceil(turn / step)), 6 * self.nseg)
        cnt = n if self.closed else n + 1
        return self.resample(count=max(cnt, 3 if self.closed else 2), keep_corners=True).pts

    # -- transforms (control-point based; exact for all supported curve types)
    def _as3(self) -> "Curve":
        return self if self.dim == 3 else self.to3d()

    def transform(self, m: np.ndarray) -> "Curve":
        return _keep(self, self._as3()._map(m))

    def move(self, x=0.0, y=0.0, z=0.0) -> "Curve":
        if not np.isscalar(x):
            return self.transform(m_translate(x))
        if self.dim == 2 and z == 0:
            return _keep(self, self._map2(lambda p: p + np.array([x, y])))
        return self.transform(m_translate((x, y, z)))

    def rotate(self, x=0.0, y=0.0, z=0.0, *, axis=None, angle=None, about=None) -> "Curve":
        if self.dim == 2 and axis is None and x == 0 and y == 0:
            c, s = math.cos(math.radians(z)), math.sin(math.radians(z))
            o = np.zeros(2) if about is None else np.asarray(about, float)[:2]
            R = np.array([[c, -s], [s, c]])
            return _keep(self, self._map2(lambda p: (p - o) @ R.T + o))
        return self.transform(m_rotate(x, y, z, axis=axis, angle=angle, about=about))

    def scale(self, s) -> "Curve":
        if self.dim == 2 and (np.isscalar(s) or len(s) == 2):
            sv = np.array([s, s]) if np.isscalar(s) else np.asarray(s, float)
            return _keep(self, self._map2(lambda p: p * sv))
        return self.transform(m_scale(s))

    def mirror(self, normal="x", origin=(0, 0, 0)) -> "Curve":
        if self.dim == 2:
            n = vec3(normal)[:2]
            n = n / np.linalg.norm(n)
            o = np.asarray(origin, float)[:2]
            return _keep(self, self._map2(lambda p: p - 2 * ((p - o) @ n)[:, None] * n))
        return self.transform(m_mirror(normal, origin))

    def _map2(self, f) -> "Curve":  # pragma: no cover
        raise NotImplementedError

    def to3d(self, plane: str = "xy") -> "Curve":
        """Embed a 2D curve in 3D. plane: 'xy' (z=0), 'xz' (y=0, profile x->X, y->Z), 'yz'."""
        if self.dim == 3:
            return self
        lift = _plane_lift(plane)
        return _keep(self, self._map2_to3(lift))

    def _map2_to3(self, lift) -> "Curve":  # pragma: no cover
        raise NotImplementedError

    def reversed(self) -> "Curve":  # pragma: no cover
        raise NotImplementedError

    def __repr__(self):
        return f"<{type(self).__name__} dim={self.dim} closed={self.closed} length={self.length:.4g}>"


def _keep(src: "Curve", dst: "Curve") -> "Curve":
    """Carry flattening hints (arc segments=) through transforms."""
    fc = getattr(src, "_fixed_count", None)
    if fc:
        dst._fixed_count = fc
    return dst


def _plane_lift(plane: str):
    plane = plane.lower()
    if plane == "xy":
        return lambda p: np.column_stack([p[:, 0], p[:, 1], np.zeros(len(p))])
    if plane == "xz":
        return lambda p: np.column_stack([p[:, 0], np.zeros(len(p)), p[:, 1]])
    if plane == "yz":
        return lambda p: np.column_stack([np.zeros(len(p)), p[:, 0], p[:, 1]])
    raise GeomError(f"unknown plane {plane!r}", "use 'xy', 'xz' or 'yz'")


def _dim_points(points, name="points") -> np.ndarray:
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] not in (2, 3):
        raise GeomError(f"{name} must be an (N,2) or (N,3) array, got shape {a.shape}",
                        "pass a list of (x, y) or (x, y, z) tuples")
    return np.ascontiguousarray(a)


# ====================================================================== Polyline

class Polyline(Curve):
    """Piecewise-linear curve through points. 2D or 3D."""

    def __init__(self, points, closed: bool = False):
        p = _dim_points(points)
        if closed and len(p) > 2 and np.allclose(p[0], p[-1]):
            p = p[:-1]
        if len(p) < 2:
            raise GeomError("polyline needs at least 2 points")
        self._p = p
        self.closed = bool(closed)
        self.dim = p.shape[1]
        self._tab = None

    @property
    def pts(self) -> np.ndarray:
        return self._p

    @property
    def nseg(self) -> int:
        return len(self._p) if self.closed else len(self._p) - 1

    def _seg(self, u):
        u = np.asarray(u, dtype=float)
        i = np.clip(np.floor(u).astype(int), 0, self.nseg - 1)
        f = u - i
        a = self._p[i % len(self._p)]
        b = self._p[(i + 1) % len(self._p)]
        return a, b, f

    def _eval(self, u):
        a, b, f = self._seg(u)
        return a + (b - a) * f[:, None]

    def _deriv(self, u):
        a, b, _ = self._seg(u)
        return b - a

    def _table(self):
        if self._tab is None:
            q = np.vstack([self._p, self._p[:1]]) if self.closed else self._p
            d = np.linalg.norm(np.diff(q, axis=0), axis=1)
            self._tab = (np.arange(self.nseg + 1, dtype=float), np.concatenate([[0.0], np.cumsum(d)]))
        return self._tab

    def u_at_length(self, s):
        knots, cum = self._table()
        s = np.clip(np.asarray(s, dtype=float).reshape(-1), 0, cum[-1])
        return np.interp(s, cum, knots)

    def _len_at_u(self, u):
        knots, cum = self._table()
        r = np.interp(u, knots, cum)
        return float(r) if np.isscalar(u) else r

    def _corner_knots(self, angle):
        p = self._p
        n = len(p)
        if n < 3 and not self.closed:
            return []
        q = np.vstack([p[-1:], p, p[:1]]) if self.closed else p
        din = normalize_rows(q[1:-1] - q[:-2])
        dout = normalize_rows(q[2:] - q[1:-1])
        cosang = np.einsum("ij,ij->i", din, dout)
        idx = np.nonzero(cosang < math.cos(math.radians(angle)))[0]
        if self.closed:
            return [float(i) for i in idx]  # vertex i is at u=i
        return [float(i + 1) for i in idx]

    def _map(self, m):
        return Polyline(apply_m(m, points3(self._p)), self.closed)

    def _map2(self, f):
        return Polyline(f(self._p), self.closed)

    def _map2_to3(self, lift):
        return Polyline(lift(self._p), self.closed)

    def reversed(self):
        return Polyline(self._p[::-1].copy(), self.closed)

    def fillet(self, radius: float, segments: int | None = None, max_angle_step: float = 10.0) -> "Polyline":
        """Round every corner with a circular arc of `radius` (clamped so arcs never overlap)."""
        p = self._p
        n = len(p)
        out = []
        idxs = range(n) if self.closed else range(n)
        for i in idxs:
            if not self.closed and (i == 0 or i == n - 1):
                out.append(p[i][None])
                continue
            a, b, c = p[i - 1], p[i], p[(i + 1) % n]
            d1, d2 = a - b, c - b
            l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
            if l1 < 1e-12 or l2 < 1e-12:
                out.append(b[None]); continue
            u1, u2 = d1 / l1, d2 / l2
            cosang = float(np.clip(np.dot(u1, u2), -1, 1))
            theta = math.acos(cosang)  # interior angle
            if theta > math.pi - 1e-6:
                out.append(b[None]); continue
            tlen = radius / math.tan(theta / 2)
            tlen = min(tlen, 0.5 * l1, 0.5 * l2)
            r = tlen * math.tan(theta / 2)
            t1, t2 = b + u1 * tlen, b + u2 * tlen
            bis = u1 + u2
            bis /= np.linalg.norm(bis)
            center = b + bis * (r / math.sin(theta / 2))
            turn = math.pi - theta
            k = segments if segments else max(2, int(math.ceil(math.degrees(turn) / max_angle_step)))
            v1, v2 = t1 - center, t2 - center
            # slerp between v1 and v2
            w = np.linspace(0, 1, k + 1)[:, None]
            om = turn
            arc = center + (np.sin((1 - w) * om) * v1 + np.sin(w * om) * v2) / math.sin(om)
            out.append(arc)
        return Polyline(np.vstack(out), self.closed)


# ====================================================================== splines

class CatmullRom(Curve):
    """Interpolating spline through the points (centripetal Catmull-Rom by default: alpha=0.5, no cusps)."""

    def __init__(self, points, closed: bool = False, alpha: float = 0.5):
        p = _dim_points(points)
        if closed and len(p) > 2 and np.allclose(p[0], p[-1]):
            p = p[:-1]
        if len(p) < 2:
            raise GeomError("spline needs at least 2 points")
        self._p = p
        self.closed = bool(closed)
        self.alpha = float(alpha)
        self.dim = p.shape[1]
        self._tab = None
        self._prep()

    @property
    def nseg(self):
        return len(self._p) if self.closed else len(self._p) - 1

    def _prep(self):
        p = self._p
        n = len(p)
        if self.closed:
            P = np.vstack([p[-1:], p, p[:2]])
        else:
            P = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        P0, P1, P2, P3 = P[:-3][: self.nseg], P[1:-2][: self.nseg], P[2:-1][: self.nseg], P[3:][: self.nseg]
        eps = 1e-12
        t01 = np.maximum(np.linalg.norm(P1 - P0, axis=1) ** self.alpha, eps)[:, None]
        t12 = np.maximum(np.linalg.norm(P2 - P1, axis=1) ** self.alpha, eps)[:, None]
        t23 = np.maximum(np.linalg.norm(P3 - P2, axis=1) ** self.alpha, eps)[:, None]
        m1 = (P1 - P0) / t01 - (P2 - P0) / (t01 + t12) + (P2 - P1) / t12
        m2 = (P2 - P1) / t12 - (P3 - P1) / (t12 + t23) + (P3 - P2) / t23
        self._h = (P1, P2, m1 * t12, m2 * t12)

    def _loc(self, u):
        u = np.asarray(u, dtype=float)
        i = np.clip(np.floor(u).astype(int), 0, self.nseg - 1)
        return i, (u - i)[:, None]

    def _eval(self, u):
        i, f = self._loc(u)
        P1, P2, m1, m2 = (h[i] for h in self._h)
        f2, f3 = f * f, f * f * f
        return (2 * f3 - 3 * f2 + 1) * P1 + (f3 - 2 * f2 + f) * m1 + (-2 * f3 + 3 * f2) * P2 + (f3 - f2) * m2

    def _deriv(self, u):
        i, f = self._loc(u)
        P1, P2, m1, m2 = (h[i] for h in self._h)
        f2 = f * f
        return (6 * f2 - 6 * f) * P1 + (3 * f2 - 4 * f + 1) * m1 + (-6 * f2 + 6 * f) * P2 + (3 * f2 - 2 * f) * m2

    def _map(self, m):
        return CatmullRom(apply_m(m, points3(self._p)), self.closed, self.alpha)

    def _map2(self, f):
        return CatmullRom(f(self._p), self.closed, self.alpha)

    def _map2_to3(self, lift):
        return CatmullRom(lift(self._p), self.closed, self.alpha)

    def reversed(self):
        return CatmullRom(self._p[::-1].copy(), self.closed, self.alpha)


class Bezier(Curve):
    """Chain of cubic Bezier segments. points = [P0, C0, C1, P1, C2, C3, P2, ...] (3n+1 points)."""

    def __init__(self, points, closed: bool = False):
        p = _dim_points(points)
        if (len(p) - 1) % 3 != 0 or len(p) < 4:
            raise GeomError(f"Bezier needs 3n+1 control points, got {len(p)}",
                            "use [P0, handle0_out, handle1_in, P1, ...]; for a closed chain repeat P0 at the end")
        self._p = p
        self.closed = bool(closed)
        self.dim = p.shape[1]
        self._tab = None

    @property
    def nseg(self):
        return (len(self._p) - 1) // 3

    def _loc(self, u):
        u = np.asarray(u, dtype=float)
        i = np.clip(np.floor(u).astype(int), 0, self.nseg - 1)
        f = (u - i)[:, None]
        k = 3 * i
        return self._p[k], self._p[k + 1], self._p[k + 2], self._p[k + 3], f

    def _eval(self, u):
        a, b, c, d, t = self._loc(u)
        s = 1 - t
        return s ** 3 * a + 3 * s * s * t * b + 3 * s * t * t * c + t ** 3 * d

    def _deriv(self, u):
        a, b, c, d, t = self._loc(u)
        s = 1 - t
        return 3 * s * s * (b - a) + 6 * s * t * (c - b) + 3 * t * t * (d - c)

    def _corner_knots(self, angle):
        out = []
        for k in range(1, self.nseg):
            din = self._p[3 * k] - self._p[3 * k - 1]
            dout = self._p[3 * k + 1] - self._p[3 * k]
            if np.linalg.norm(din) > 0 and np.linalg.norm(dout) > 0:
                c = np.dot(din, dout) / np.linalg.norm(din) / np.linalg.norm(dout)
                if c < math.cos(math.radians(angle)):
                    out.append(float(k))
        return out

    def _map(self, m):
        return Bezier(apply_m(m, points3(self._p)), self.closed)

    def _map2(self, f):
        return Bezier(f(self._p), self.closed)

    def _map2_to3(self, lift):
        return Bezier(lift(self._p), self.closed)

    def reversed(self):
        return Bezier(self._p[::-1].copy(), self.closed)


class BSpline(Curve):
    """Approximating (non-interpolating) uniform B-spline of given degree over control points.
    Open curves are clamped (pass through first/last point). Closed curves are periodic."""

    def __init__(self, points, degree: int = 3, closed: bool = False):
        from scipy.interpolate import BSpline as _BS
        p = _dim_points(points)
        if closed and len(p) > 2 and np.allclose(p[0], p[-1]):
            p = p[:-1]
        k = int(degree)
        if len(p) <= k and not closed:
            raise GeomError(f"B-spline of degree {k} needs > {k} control points, got {len(p)}")
        self._p, self.k, self.closed, self.dim = p, k, bool(closed), p.shape[1]
        self._tab = None
        if closed:
            c = np.vstack([p, p[:k]])
            n = len(c)
            t = np.arange(-k, n + 1, dtype=float)
            self._lo, self._hi = 0.0, float(len(p))
        else:
            c = p
            n = len(c)
            inner = np.arange(1, n - k, dtype=float)
            t = np.concatenate([np.zeros(k + 1), inner, np.full(k + 1, n - k)])
            self._lo, self._hi = 0.0, float(n - k)
        self._bs = _BS(t, c, k)
        self._dbs = self._bs.derivative()

    @property
    def nseg(self):
        return int(round(self._hi - self._lo))

    def _eval(self, u):
        return self._bs(np.clip(u, self._lo, self._hi))

    def _deriv(self, u):
        return self._dbs(np.clip(u, self._lo, self._hi))

    def _map(self, m):
        return BSpline(apply_m(m, points3(self._p)), self.k, self.closed)

    def _map2(self, f):
        return BSpline(f(self._p), self.k, self.closed)

    def _map2_to3(self, lift):
        return BSpline(lift(self._p), self.k, self.closed)

    def reversed(self):
        return BSpline(self._p[::-1].copy(), self.k, self.closed)


class FnCurve(Curve):
    """Analytic curve from vectorized f(u)->points and df(u)->derivatives over u in [0, nseg]."""

    def __init__(self, f, df, nseg: int, closed: bool = False, dim: int = 3, ctrl_map=None):
        self._f, self._df, self._n, self.closed, self.dim = f, df, int(nseg), closed, dim
        self._tab = None

    @property
    def nseg(self):
        return self._n

    def _eval(self, u):
        return self._f(np.asarray(u, dtype=float))

    def _deriv(self, u):
        return self._df(np.asarray(u, dtype=float))

    def _map(self, m):
        f, df = self._f, self._df
        lift = (lambda p: points3(p)) if self.dim == 2 else (lambda p: p)
        return FnCurve(lambda u: apply_m(m, lift(f(u))), lambda u: apply_m_dir(m, lift(df(u))), self._n,
                       self.closed, 3)

    def _map2(self, g):
        f, df = self._f, self._df
        # derivative of an affine map: g(p+d)-g(p)
        def dg(u):
            p = f(u)
            return g(p + df(u)) - g(p)
        return FnCurve(lambda u: g(f(u)), dg, self._n, self.closed, 2)

    def _map2_to3(self, lift):
        f, df = self._f, self._df
        return FnCurve(lambda u: lift(f(u)), lambda u: lift(df(u)), self._n, self.closed, 3)

    def reversed(self):
        f, df, n = self._f, self._df, self._n
        return FnCurve(lambda u: f(n - u), lambda u: -df(n - u), n, self.closed, self.dim)


class Composite(Curve):
    """Concatenation of curves (end of one should meet start of next). Corners at joints are detected."""

    def __init__(self, parts: Sequence[Curve], closed: bool = False):
        if not parts:
            raise GeomError("Composite needs at least one curve")
        dims = {c.dim for c in parts}
        self.parts = [c.to3d() for c in parts] if len(dims) > 1 else list(parts)
        self.dim = self.parts[0].dim
        self.closed = bool(closed)
        self._off = np.cumsum([0] + [c.nseg for c in self.parts])
        self._tab = None

    @property
    def nseg(self):
        return int(self._off[-1])

    def _split(self, u):
        u = np.asarray(u, dtype=float)
        i = np.clip(np.searchsorted(self._off, u, side="right") - 1, 0, len(self.parts) - 1)
        return i, u - self._off[i]

    def _apply(self, u, fn):
        i, lu = self._split(u)
        out = np.empty((len(u), self.dim))
        for k in np.unique(i):
            sel = i == k
            out[sel] = getattr(self.parts[k], fn)(lu[sel])
        return out

    def _eval(self, u):
        return self._apply(u, "_eval")

    def _deriv(self, u):
        return self._apply(u, "_deriv")

    def _corner_knots(self, angle):
        out = []
        cosmax = math.cos(math.radians(angle))
        for k in range(len(self.parts)):
            for kk in self.parts[k]._corner_knots(angle):
                out.append(float(self._off[k] + kk))
        n = len(self.parts)
        pairs = [(k, k + 1) for k in range(n - 1)] + ([(n - 1, 0)] if self.closed else [])
        for a, b in pairs:
            ta = self.parts[a]._deriv(np.array([float(self.parts[a].nseg)]))[0]
            tb = self.parts[b]._deriv(np.array([0.0]))[0]
            na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
            if na > 0 and nb > 0 and np.dot(ta, tb) / na / nb < cosmax:
                out.append(float(self._off[b]) if b != 0 else 0.0)
        return out

    def _map(self, m):
        return Composite([c.transform(m) for c in self.parts], self.closed)

    def _map2(self, f):
        return Composite([_keep(c, c._map2(f)) for c in self.parts], self.closed)

    def _map2_to3(self, lift):
        return Composite([_keep(c, c._map2_to3(lift)) for c in self.parts], self.closed)

    def reversed(self):
        return Composite([_keep(c, c.reversed()) for c in reversed(self.parts)], self.closed)


# ====================================================================== constructors

def polyline(points, closed: bool = False) -> Polyline:
    """Straight segments through points ((x,y) or (x,y,z))."""
    return Polyline(points, closed)


def spline(points, closed: bool = False, kind: str = "catmull", degree: int = 3) -> Curve:
    """Smooth curve. kind='catmull' interpolates the points (centripetal, no overshoot loops);
    kind='bspline' approximates them (smoother, like NURBS control points)."""
    if kind in ("catmull", "catmullrom", "interp"):
        return CatmullRom(points, closed)
    if kind in ("bspline", "nurbs", "approx"):
        return BSpline(points, degree, closed)
    raise GeomError(f"unknown spline kind {kind!r}", "use 'catmull' (interpolating) or 'bspline' (approximating)")


def bezier(points, closed: bool = False) -> Bezier:
    return Bezier(points, closed)


def line(a, b) -> Polyline:
    return Polyline([a, b])


def arc(*, radius: float, start: float = 0.0, end: float = 90.0, center=(0, 0), plane: str = "xy",
        segments: int | None = None) -> Curve:
    """Circular arc (degrees, CCW from +x of the plane). 2D if center is 2D and plane='xy'.
    segments: points used when this arc is flattened into a profile (default: by radius, like circle())."""
    c = np.asarray(center, dtype=float)
    a0, a1 = math.radians(start), math.radians(end)
    nseg = max(1, int(math.ceil(abs(end - start) / 45.0)))

    def ang(u):
        return a0 + (a1 - a0) * (u / nseg)

    def f(u):
        t = ang(u)
        return np.column_stack([c[0] + radius * np.cos(t), c[1] + radius * np.sin(t)])

    def df(u):
        t = ang(u)
        k = (a1 - a0) / nseg * radius
        return np.column_stack([-np.sin(t) * k, np.cos(t) * k])

    closed = abs(abs(end - start) - 360.0) < 1e-9
    cur = FnCurve(f, df, nseg, closed=closed, dim=2)
    if len(c) == 3 or plane != "xy":
        base = FnCurve(lambda u: f(u) - c[:2], df, nseg, closed=closed, dim=2).to3d(plane)
        off = c if len(c) == 3 else _plane_lift(plane)(c[None, :2])[0]
        cur = base.transform(m_translate(off))
    if segments:
        cur._fixed_count = max(1, int(round(segments * abs(end - start) / 360.0)))
    return cur


def circle_curve(radius: float, center=(0, 0), plane: str = "xy") -> Curve:
    return arc(radius=radius, start=0, end=360, center=center, plane=plane)


def helix(*, radius: float, pitch: float, turns: float, start_angle: float = 0.0, taper: float = 1.0,
          left_handed: bool = False) -> Curve:
    """Helix around +Z starting at angle start_angle (deg). taper = end radius / start radius."""
    nseg = max(1, int(math.ceil(turns * 8)))
    sgn = -1.0 if left_handed else 1.0
    a0 = math.radians(start_angle)
    T = 2 * math.pi * turns

    def f(u):
        s = u / nseg
        r = radius * (1 + (taper - 1) * s)
        t = a0 + sgn * T * s
        return np.column_stack([r * np.cos(t), r * np.sin(t), pitch * turns * s])

    def df(u):
        s = u / nseg
        r = radius * (1 + (taper - 1) * s)
        dr = radius * (taper - 1) / nseg
        t = a0 + sgn * T * s
        dt = sgn * T / nseg
        return np.column_stack([dr * np.cos(t) - r * np.sin(t) * dt, dr * np.sin(t) + r * np.cos(t) * dt,
                                np.full(len(u), pitch * turns / nseg)])

    return FnCurve(f, df, nseg, False, 3)


def join(*curves: Curve, closed: bool = False) -> Composite:
    """Concatenate curves end-to-start into one curve."""
    return Composite(list(curves), closed)


# ====================================================================== path builder (SVG-like)

class Path2D:
    """Turtle/SVG-style 2D path builder. Chain calls, then .curve() or .shape().

    p = Path2D().move_to(0,0).line_to(1,0).arc_to(1.5,0.5, radius=0.5).line_to(0,1).close()
    """

    def __init__(self, start=(0.0, 0.0)):
        self._parts: list[Curve] = []
        self._cur = np.asarray(start, dtype=float)
        self._start = self._cur.copy()
        self._closed = False

    def move_to(self, x, y):
        if self._parts:
            raise GeomError("Path2D supports one contour; move_to must come first",
                            "build several Path2D objects and combine shapes with | or -")
        self._cur = np.array([x, y], dtype=float)
        self._start = self._cur.copy()
        return self

    def line_to(self, x, y):
        p = np.array([x, y], dtype=float)
        if np.linalg.norm(p - self._cur) > 1e-12:
            self._parts.append(Polyline([self._cur, p]))
        self._cur = p
        return self

    def line_by(self, dx, dy):
        return self.line_to(self._cur[0] + dx, self._cur[1] + dy)

    def h(self, dx):
        return self.line_by(dx, 0)

    def v(self, dy):
        return self.line_by(0, dy)

    def cubic_to(self, c1, c2, p):
        self._parts.append(Bezier([self._cur, c1, c2, p]))
        self._cur = np.asarray(p, dtype=float)
        return self

    def quad_to(self, c, p):
        c = np.asarray(c, float)
        p = np.asarray(p, float)
        c1 = self._cur + 2 / 3 * (c - self._cur)
        c2 = p + 2 / 3 * (c - p)
        return self.cubic_to(c1, c2, p)

    def arc_to(self, x, y, *, radius: float, large: bool = False, cw: bool = False, segments: int | None = None):
        """Circular arc to (x,y) with given radius (SVG semantics: large-arc flag, cw = clockwise).
        segments: points per full circle when flattened (default by radius)."""
        p0, p1 = self._cur, np.array([x, y], dtype=float)
        d = np.linalg.norm(p1 - p0)
        if d < 1e-12:
            return self
        r = max(radius, d / 2)
        mid = (p0 + p1) / 2
        h = math.sqrt(max(r * r - (d / 2) ** 2, 0))
        n = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / d
        # choose center: for CCW small arc, center is on the left
        sgn = 1 if (large == cw) else -1
        ctr = mid + sgn * h * n * (1 if not cw else 1)
        a0 = math.degrees(math.atan2(*(p0 - ctr)[::-1]))
        a1 = math.degrees(math.atan2(*(p1 - ctr)[::-1]))
        if cw:
            while a1 > a0:
                a1 -= 360
        else:
            while a1 < a0:
                a1 += 360
        sweep = abs(a1 - a0)
        if (sweep > 180 + 1e-9) != large and abs(sweep - 180) > 1e-9:
            # wrong center choice — use the other one
            ctr = mid - sgn * h * n
            a0 = math.degrees(math.atan2(*(p0 - ctr)[::-1]))
            a1 = math.degrees(math.atan2(*(p1 - ctr)[::-1]))
            if cw:
                while a1 > a0:
                    a1 -= 360
            else:
                while a1 < a0:
                    a1 += 360
        self._parts.append(arc(radius=r, start=a0, end=a1, center=ctr, segments=segments))
        self._cur = p1
        return self

    def close(self):
        if np.linalg.norm(self._cur - self._start) > 1e-12:
            self.line_to(*self._start)
        self._closed = True
        return self

    def curve(self) -> Curve:
        if not self._parts:
            raise GeomError("empty path")
        return Composite(self._parts, closed=self._closed) if len(self._parts) > 1 else (
            _closed_copy(self._parts[0]) if self._closed else self._parts[0])

    def shape(self, spacing: float | None = None, count: int | None = None):
        """Closed region. Straight segments keep their exact vertices; arcs/curves are flattened adaptively
        (or uniformly when spacing/count is given)."""
        from .shape2d import Shape
        if not self._closed:
            self.close()
        return Shape.from_curve(self.curve(), spacing=spacing, count=count)


def _closed_copy(c: Curve) -> Curve:
    c.closed = True
    return c


_SVG_TOK = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def svg_path(d: str, *, scale: float = 1.0, flip_y: bool = True) -> list[Curve]:
    """Parse an SVG path 'd' string into a list of 2D curves (one per subpath).

    flip_y=True converts SVG's y-down to y-up. scale converts SVG units to meters.
    """
    toks = _SVG_TOK.findall(d)
    i = 0
    curves: list[Curve] = []
    parts: list[Curve] = []
    cur = np.zeros(2)
    start = np.zeros(2)
    last_c = None
    cmd = None

    def num():
        nonlocal i
        v = float(toks[i]); i += 1
        return v

    def flush(closed):
        nonlocal parts
        if parts:
            curves.append(Composite(parts, closed=closed) if len(parts) > 1 else _closed_copy(parts[0]) if closed else parts[0])
        parts = []

    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]; i += 1
        rel = cmd.islower()
        C = cmd.upper()
        base = cur if rel else np.zeros(2)
        if C == "M":
            flush(False)
            cur = base + np.array([num(), num()]); start = cur.copy()
            cmd = "l" if rel else "L"
            last_c = None
        elif C == "L":
            p = base + np.array([num(), num()])
            if np.linalg.norm(p - cur) > 0:
                parts.append(Polyline([cur, p]))
            cur = p; last_c = None
        elif C == "H":
            x = num(); p = np.array([x + (cur[0] if rel else 0), cur[1]])
            parts.append(Polyline([cur, p])); cur = p; last_c = None
        elif C == "V":
            y = num(); p = np.array([cur[0], y + (cur[1] if rel else 0)])
            parts.append(Polyline([cur, p])); cur = p; last_c = None
        elif C in "CS":
            if C == "C":
                c1 = base + np.array([num(), num()])
            else:
                c1 = 2 * cur - last_c if last_c is not None else cur.copy()
            c2 = base + np.array([num(), num()])
            p = base + np.array([num(), num()])
            parts.append(Bezier([cur, c1, c2, p])); last_c = c2; cur = p
        elif C in "QT":
            if C == "Q":
                q = base + np.array([num(), num()])
            else:
                q = 2 * cur - last_c if last_c is not None else cur.copy()
            p = base + np.array([num(), num()])
            parts.append(Bezier([cur, cur + 2 / 3 * (q - cur), p + 2 / 3 * (q - p), p])); last_c = q; cur = p
        elif C == "A":
            rx, ry, rot, large, sweep = num(), num(), num(), num(), num()
            p = base + np.array([num(), num()])
            parts.append(_svg_arc(cur, p, rx, ry, rot, bool(large), bool(sweep))); cur = p; last_c = None
        elif C == "Z":
            if np.linalg.norm(cur - start) > 1e-12:
                parts.append(Polyline([cur, start]))
            cur = start.copy()
            flush(True)
            last_c = None
        else:
            raise GeomError(f"unsupported SVG command {cmd!r}")
    flush(False)
    m = np.diag([scale, -scale if flip_y else scale])
    return [c._map2(lambda q, m=m: q @ m.T) for c in curves]


def _svg_arc(p0, p1, rx, ry, phi_deg, large, sweep) -> Curve:
    # SVG spec F.6.5 endpoint -> center parameterization
    phi = math.radians(phi_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (p0 - p1) / 2
    x1 = cp * dx + sp * dy
    y1 = -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-12 or ry < 1e-12:
        return Polyline([p0, p1])
    lam = x1 ** 2 / rx ** 2 + y1 ** 2 / ry ** 2
    if lam > 1:
        rx *= math.sqrt(lam); ry *= math.sqrt(lam)
    num_ = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    co = math.sqrt(max(num_ / den, 0)) * (-1 if large == sweep else 1)
    cxp, cyp = co * rx * y1 / ry, -co * ry * x1 / rx
    cx = cp * cxp - sp * cyp + (p0[0] + p1[0]) / 2
    cy = sp * cxp + cp * cyp + (p0[1] + p1[1]) / 2

    def ang(u, v):
        a = math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
        return a

    v1 = np.array([(x1 - cxp) / rx, (y1 - cyp) / ry])
    v2 = np.array([(-x1 - cxp) / rx, (-y1 - cyp) / ry])
    t1 = ang(np.array([1, 0]), v1)
    dt = ang(v1, v2)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    nseg = max(1, int(math.ceil(abs(dt) / (math.pi / 4))))

    def f(u):
        t = t1 + dt * u / nseg
        x, y = rx * np.cos(t), ry * np.sin(t)
        return np.column_stack([cp * x - sp * y + cx, sp * x + cp * y + cy])

    def df(u):
        t = t1 + dt * u / nseg
        k = dt / nseg
        x, y = -rx * np.sin(t) * k, ry * np.cos(t) * k
        return np.column_stack([cp * x - sp * y, sp * x + cp * y])

    return FnCurve(f, df, nseg, False, 2)


# ====================================================================== frames

@dataclass
class Frames:
    """Sampled oriented frames along a curve.

    pos (N,3), t tangent, up, side (= t x up, i.e. 'right' when looking along the path),
    s arc length (m), u curve parameter, miter (N,) scale factor >= 1 at sharp corners and
    miter_dir (N,3) the in-plane direction that gets stretched at corners.
    Profile point (x, y) maps to pos + x*side + y*up.
    """
    pos: np.ndarray
    t: np.ndarray
    up: np.ndarray
    side: np.ndarray
    s: np.ndarray
    closed: bool = False
    miter: np.ndarray = field(default=None)
    miter_dir: np.ndarray = field(default=None)

    def __len__(self):
        return len(self.pos)

    @property
    def length(self) -> float:
        return float(self.s[-1]) if not self.closed else float(self._total)

    @property
    def tnorm(self) -> np.ndarray:
        """Normalized position along the path in [0,1]."""
        L = self._total if self.closed else max(self.s[-1], 1e-300)
        return self.s / L

    def matrices(self) -> np.ndarray:
        """(N,4,4) matrices mapping local (x=side, y=up, z=tangent) to world."""
        m = np.zeros((len(self.pos), 4, 4))
        m[:, :3, 0], m[:, :3, 1], m[:, :3, 2], m[:, :3, 3] = self.side, self.up, self.t, self.pos
        m[:, 3, 3] = 1
        return m

    def map_profile(self, xy: np.ndarray, scale=None) -> np.ndarray:
        """Map 2D profile points (M,2) through every frame -> (N, M, 3). scale: (N,) or (N,2)."""
        x = xy[None, :, 0]
        y = xy[None, :, 1]
        if scale is not None:
            sc = np.asarray(scale, dtype=float)
            if sc.ndim == 1:
                x = x * sc[:, None]; y = y * sc[:, None]
            else:
                x = x * sc[:, 0:1]; y = y * sc[:, 1:2]
        out = self.pos[:, None, :] + x[..., None] * self.side[:, None, :] + y[..., None] * self.up[:, None, :]
        if self.miter is not None and np.any(self.miter > 1 + 1e-9):
            rel = out - self.pos[:, None, :]
            d = np.einsum("nmk,nk->nm", rel, self.miter_dir)
            out = out + ((self.miter - 1)[:, None] * d)[..., None] * self.miter_dir[:, None, :]
        return out

    @staticmethod
    def from_curve(curve: Curve, u: np.ndarray, *, up=Z, mode="rmf", twist=0.0, corner_angle=20.0) -> "Frames":
        c3 = curve if curve.dim == 3 else curve.to3d()
        pos = c3._eval(u)
        n = len(pos)
        tan = normalize_rows(c3._deriv(u))
        miter = np.ones(n)
        miter_dir = np.zeros((n, 3))
        # sharp corners: use bisector tangent + miter scaling
        corners = np.round(np.asarray(c3._corner_knots(corner_angle), dtype=float), 9)
        if len(corners):
            eps = 1e-7
            for i in np.nonzero(np.isin(np.round(u, 9), corners))[0]:
                ui = u[i]
                if True:
                    ua = (ui - eps) if ui - eps >= 0 else c3.nseg - eps
                    ub = ui + eps if ui + eps <= c3.nseg else eps
                    tin = unit(c3._deriv(np.array([ua]))[0])
                    tout = unit(c3._deriv(np.array([ub]))[0])
                    b = tin + tout
                    if np.linalg.norm(b) < 1e-9:
                        continue  # 180-degree reversal: leave as-is
                    tb = b / np.linalg.norm(b)
                    tan[i] = tb
                    cos_half = float(np.clip(np.dot(tb, tout), 1e-3, 1))
                    axis = np.cross(tin, tout)
                    if np.linalg.norm(axis) > 1e-12:
                        md = np.cross(axis / np.linalg.norm(axis), tb)
                        miter[i] = 1.0 / cos_half
                        miter_dir[i] = md / np.linalg.norm(md)
        upv = unit(up, "up")
        if mode == "up":
            U = upv[None, :] - np.einsum("ij,j->i", tan, upv)[:, None] * tan
            bad = np.linalg.norm(U, axis=1) < 1e-6
            if bad.all():
                U = np.tile(any_perp(tan[0]), (n, 1))
                U -= np.einsum("ij,ij->i", U, tan)[:, None] * tan
            elif bad.any():
                good = np.nonzero(~bad)[0]
                for i in np.nonzero(bad)[0]:
                    U[i] = U[good[np.argmin(np.abs(good - i))]]
            U = normalize_rows(U)
        elif mode == "rmf":
            U = np.zeros((n, 3))
            u0 = upv - np.dot(upv, tan[0]) * tan[0]
            if np.linalg.norm(u0) < 1e-6:
                u0 = any_perp(tan[0])
            U[0] = u0 / np.linalg.norm(u0)
            for i in range(n - 1):
                v1 = pos[i + 1] - pos[i]
                c1 = np.dot(v1, v1)
                if c1 < 1e-30:
                    U[i + 1] = U[i]; continue
                rL = U[i] - (2 / c1) * np.dot(v1, U[i]) * v1
                tL = tan[i] - (2 / c1) * np.dot(v1, tan[i]) * v1
                v2 = tan[i + 1] - tL
                c2 = np.dot(v2, v2)
                U[i + 1] = rL - (2 / c2) * np.dot(v2, rL) * v2 if c2 > 1e-30 else rL
            U = normalize_rows(U - np.einsum("ij,ij->i", U, tan)[:, None] * tan)
        else:
            raise GeomError(f"unknown frame mode {mode!r}", "use 'rmf' or 'up'")
        S = normalize_rows(np.cross(tan, U))
        # arc length per sample
        s = np.asarray(c3._len_at_u(np.asarray(u, dtype=float)), dtype=float)
        total = c3.length
        fr = Frames(pos, tan, U, S, s, closed=curve.closed, miter=miter, miter_dir=miter_dir)
        fr._total = total
        L = total
        roll = np.zeros(n)
        if mode == "rmf" and curve.closed and n > 2:
            # transport last frame to the start and measure mismatch
            v1 = pos[0] - pos[-1]
            c1 = np.dot(v1, v1)
            if c1 > 1e-30:
                rL = U[-1] - (2 / c1) * np.dot(v1, U[-1]) * v1
                tL = tan[-1] - (2 / c1) * np.dot(v1, tan[-1]) * v1
                v2 = tan[0] - tL
                c2 = np.dot(v2, v2)
                uend = rL - (2 / c2) * np.dot(v2, rL) * v2 if c2 > 1e-30 else rL
                ang = math.atan2(np.dot(np.cross(U[0], uend), tan[0]), np.dot(U[0], uend))
                roll -= ang * (s / L)
        if twist is not None and not (np.isscalar(twist) and twist == 0):
            tn = s / L
            tw = ramp(twist, tn) if not np.isscalar(twist) else twist * tn
            roll += np.radians(tw)
        if np.any(roll != 0):
            c, sn = np.cos(roll)[:, None], np.sin(roll)[:, None]
            U2 = c * fr.up + sn * fr.side
            S2 = -sn * fr.up + c * fr.side
            fr.up, fr.side = U2, S2
        return fr

    def subset(self, idx) -> "Frames":
        f = Frames(self.pos[idx], self.t[idx], self.up[idx], self.side[idx], self.s[idx], False,
                   self.miter[idx], self.miter_dir[idx])
        f._total = self._total
        return f


def frames_along(curve: Curve, **kw) -> Frames:
    return curve.frames(**kw)
