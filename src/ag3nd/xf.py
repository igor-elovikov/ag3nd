"""Public 4x4 transform helpers (column vectors, meters, degrees) — for Group.add(at=...), instancing,
scatter results and obj.transform(m). Compose with @ (rightmost applies first):

    m = xf.move(1, 0, 0) @ xf.rotate(z=90)        # rotate, then move
    g.add("post", post, at=[xf.move(x, 0, 0) for x in range(5)])
"""
from __future__ import annotations

import numpy as np

from ._util import (GeomError, m_mirror, m_rot, m_rotate, m_scale, m_translate, rot_align, unit, vec3)


def identity() -> np.ndarray:
    return np.eye(4)


def move(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    """Translation. move(1, 2, 3) or move((1, 2, 3))."""
    if not np.isscalar(x) or isinstance(x, str):
        return m_translate(x)
    return m_translate((x, y, z))


def rotate(x: float = 0.0, y: float = 0.0, z: float = 0.0, *, axis=None, angle=None, about=None) -> np.ndarray:
    """Rotation in degrees: X then Y then Z (world axes), or axis=/angle=; about= pivot point."""
    return m_rotate(x, y, z, axis=axis, angle=angle, about=about)


def scale(s, about=None) -> np.ndarray:
    m = m_scale(s)
    if about is not None:
        p = vec3(about)
        m = m_translate(p) @ m @ m_translate(-p)
    return m


def mirror(normal="x", origin=(0, 0, 0)) -> np.ndarray:
    return m_mirror(normal, origin)


def align(src, dst, about=None) -> np.ndarray:
    """Minimal rotation taking direction src onto dst."""
    return m_rot(rot_align(src, dst), about)


def frame(origin=(0, 0, 0), *, x=None, y=None, z=None, spin: float = 0.0, scale=1.0) -> np.ndarray:
    """Matrix placing local axes at `origin` with local x/y/z along the given directions (give z and
    optionally x; missing axes are completed right-handed). spin rotates about local z (deg).
    e.g. xf.frame(hit.point, z=hit.normal) stands an object on a surface."""
    o = vec3(origin)
    zz = unit(z) if z is not None else None
    xx = unit(x) if x is not None else None
    yy = unit(y) if y is not None else None
    if zz is None:
        if xx is not None and yy is not None:
            zz = np.cross(xx, yy)
        else:
            zz = np.array([0, 0, 1.0])
    if xx is None:
        ref = yy if yy is not None else (np.array([1.0, 0, 0]) if abs(zz[0]) < 0.9 else np.array([0, 1.0, 0]))
        if yy is not None:
            xx = np.cross(yy, zz)
        else:
            xx = ref - np.dot(ref, zz) * zz
    xx = xx - np.dot(xx, zz) * zz
    if np.linalg.norm(xx) < 1e-9:
        raise GeomError("xf.frame: x is parallel to z")
    xx /= np.linalg.norm(xx)
    yy = np.cross(zz, xx)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = xx, yy, zz, o
    if spin:
        m = m @ m_rotate(z=spin)
    if not (np.isscalar(scale) and scale == 1.0):
        m = m @ m_scale(scale)
    return m


def compose(*ms) -> np.ndarray:
    """compose(a, b, c) = a @ b @ c (c applied first)."""
    out = np.eye(4)
    for m in ms:
        out = out @ np.asarray(m, float)
    return out


def apply(m, points) -> np.ndarray:
    """Transform (N,3) points (or one point)."""
    p = np.asarray(points, float)
    one = p.ndim == 1
    p = np.atleast_2d(p)
    out = p @ np.asarray(m)[:3, :3].T + np.asarray(m)[:3, 3]
    return out[0] if one else out


def invert(m) -> np.ndarray:
    return np.linalg.inv(np.asarray(m, float))
