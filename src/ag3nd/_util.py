"""Small shared helpers: vectors, axes, rotations, errors."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

# Conventions (documented on every card): meters, Z-up, front faces -Y, right-handed.
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
ORIGIN = np.zeros(3)

FRAME_DOC = "units=m, up=+Z, front=-Y, right=+X (right-handed)"


class GeomError(ValueError):
    """Geometry error with an actionable hint for the agent."""

    def __init__(self, msg: str, hint: str | None = None):
        self.msg = msg
        self.hint = hint
        super().__init__(msg if not hint else f"{msg}\n  hint: {hint}")


_AXES = {
    "x": X, "+x": X, "-x": -X,
    "y": Y, "+y": Y, "-y": -Y,
    "z": Z, "+z": Z, "-z": -Z,
    "up": Z, "down": -Z, "front": -Y, "back": Y, "right": X, "left": -X,
}


def vec3(v, name: str = "vector") -> np.ndarray:
    """Coerce an axis name ('x', '-z', 'up', 'front'), scalar sequence or array into a float (3,) vector."""
    if isinstance(v, str):
        key = v.strip().lower()
        if key not in _AXES:
            raise GeomError(f"unknown axis name {v!r} for {name}",
                            "use one of x,y,z,-x,-y,-z,up,down,front,back,left,right or a 3-tuple")
        return _AXES[key].copy()
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.shape == (2,):
        a = np.array([a[0], a[1], 0.0])
    if a.shape != (3,):
        raise GeomError(f"{name} must have 3 components, got shape {np.shape(v)}",
                        "pass (x, y, z) or an axis name like 'z'")
    return a


def unit(v, name: str = "vector") -> np.ndarray:
    a = vec3(v, name)
    n = np.linalg.norm(a)
    if n < 1e-15:
        raise GeomError(f"{name} has zero length", "pass a non-zero direction")
    return a / n


def normalize_rows(a: np.ndarray, eps: float = 1e-300) -> np.ndarray:
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, eps)


def points2(p, name: str = "points") -> np.ndarray:
    a = np.asarray(p, dtype=float)
    if a.ndim != 2 or a.shape[1] < 2:
        raise GeomError(f"{name} must be an (N,2) array, got shape {a.shape}")
    return np.ascontiguousarray(a[:, :2])


def points3(p, name: str = "points") -> np.ndarray:
    a = np.asarray(p, dtype=float)
    if a.ndim != 2 or a.shape[1] not in (2, 3):
        raise GeomError(f"{name} must be an (N,3) or (N,2) array, got shape {a.shape}")
    if a.shape[1] == 2:
        a = np.concatenate([a, np.zeros((len(a), 1))], axis=1)
    return np.ascontiguousarray(a)


# ---------------------------------------------------------------- matrices (4x4, column vectors)

def m_identity() -> np.ndarray:
    return np.eye(4)


def m_translate(v) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = vec3(v, "offset")
    return m


def m_scale(s) -> np.ndarray:
    if np.isscalar(s):
        s = (s, s, s)
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = vec3(s, "scale")
    return m


def rot_axis_angle(axis, deg: float) -> np.ndarray:
    """3x3 rotation (right-hand rule, degrees)."""
    a = unit(axis, "axis")
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    x, y, z = a
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def rot_align(a, b) -> np.ndarray:
    """Smallest 3x3 rotation taking direction a onto direction b."""
    a = unit(a, "from")
    b = unit(b, "to")
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        # 180 deg: rotate around any axis perpendicular to a
        p = np.cross(a, X if abs(a[0]) < 0.9 else Y)
        return rot_axis_angle(p, 180.0)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def m_rot(r3: np.ndarray, about=None) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = r3
    if about is not None:
        p = vec3(about, "about")
        m[:3, 3] = p - r3 @ p
    return m


def m_rotate(x: float = 0.0, y: float = 0.0, z: float = 0.0, *, axis=None, angle: float | None = None,
             about=None) -> np.ndarray:
    """Rotation matrix. Either axis+angle, or extrinsic X then Y then Z rotations (degrees)."""
    if axis is not None or angle is not None:
        if axis is None or angle is None:
            raise GeomError("rotate needs both axis= and angle=", "e.g. rotate(axis='z', angle=45)")
        r = rot_axis_angle(axis, angle)
    else:
        r = rot_axis_angle(Z, z) @ rot_axis_angle(Y, y) @ rot_axis_angle(X, x)
    return m_rot(r, about)


def m_mirror(normal, origin=(0, 0, 0)) -> np.ndarray:
    n = unit(normal, "mirror normal")
    r = np.eye(3) - 2 * np.outer(n, n)
    return m_rot(r, origin)


def frame_matrix(origin, x_axis, y_axis, z_axis) -> np.ndarray:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x_axis, y_axis, z_axis, origin
    return m


def apply_m(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:3, :3].T + m[:3, 3]


def apply_m_dir(m: np.ndarray, d: np.ndarray) -> np.ndarray:
    return d @ m[:3, :3].T


def any_perp(v: np.ndarray) -> np.ndarray:
    v = v / np.linalg.norm(v)
    p = np.cross(v, Z if abs(v[2]) < 0.9 else X)
    return p / np.linalg.norm(p)


def look_rotation(forward, up=Z) -> np.ndarray:
    """3x3 rotation whose columns are (right, forward, up) — maps local +Y to `forward`, +Z towards `up`."""
    f = unit(forward, "forward")
    u = vec3(up, "up")
    r = np.cross(f, u)
    if np.linalg.norm(r) < 1e-9:
        r = any_perp(f)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.column_stack([r, f, u])


def nice_step(span: float, target_lines: int = 8) -> float:
    if span <= 0:
        return 1.0
    raw = span / target_lines
    p = 10 ** math.floor(math.log10(raw))
    for k in (1, 2, 2.5, 5, 10):
        if raw <= k * p:
            return k * p
    return 10 * p


def fmt(x: float, digits: int = 4) -> float:
    """Round for human/agent-readable output."""
    if x == 0 or not math.isfinite(x):
        return float(x)
    return float(f"{x:.{digits}g}")


def fmt_vec(v: Iterable[float], digits: int = 4) -> list[float]:
    return [fmt(float(x), digits) for x in v]


def as_list(x) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def ramp(value, t: np.ndarray) -> np.ndarray:
    """Evaluate a parameter ramp over normalized t in [0,1].

    value may be: scalar (constant), (start, end) pair, list of (t, v) keys (piecewise linear),
    or a callable f(t)->v (vectorized).
    """
    t = np.asarray(t, dtype=float)
    if value is None:
        return None
    if callable(value):
        out = np.asarray(value(t), dtype=float)
        return np.broadcast_to(out, t.shape + out.shape[t.ndim:]).copy() if out.ndim >= t.ndim else np.full(t.shape, float(out))
    if np.isscalar(value):
        return np.full(t.shape, float(value))
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 1 and len(arr) == 2:
        return arr[0] + (arr[1] - arr[0]) * t
    if arr.ndim == 2 and arr.shape[1] == 2:
        return np.interp(t, arr[:, 0], arr[:, 1])
    if arr.ndim == 2 and arr.shape[1] == 3:  # (t, sx, sy) keys
        return np.stack([np.interp(t, arr[:, 0], arr[:, 1]), np.interp(t, arr[:, 0], arr[:, 2])], axis=-1)
    raise GeomError(f"cannot interpret ramp {value!r}",
                    "use a number, (start, end), [(t, v), ...] keys, or a function f(t)")


Seq = Sequence[float]


class _Config:
    """Global quality knobs. detail scales default circle segments (1.0 = the default density)."""
    detail: float = 1.0
    sharp_angle: float = 35.0  # default normal split angle at export/render


config = _Config()


def segments_for(r: float, segments: int | None = None, lo: int = 12, hi: int = 128) -> int:
    """Default number of segments for a FULL circle of radius r (meters), game-friendly:
    ~16 for r=2mm, ~20 for 15mm, ~28 for 5cm, ~40 for 25cm, ~56 for 0.5m, ~100 for 2m (x config.detail).
    Explicit `segments=` always wins (and always means the full circle)."""
    if segments:
        return max(3, int(segments))
    r = abs(float(r))
    n = (12 + 20 * math.sqrt(max(r, 1e-6) / 0.1)) * config.detail
    return int(np.clip(round(n / 4) * 4, lo, hi))


def atomic_write(path, data) -> None:
    """Write text or bytes through a per-process, per-thread temp file and an atomic rename, so parallel builds of
    the same piece (subagents, the job server) never read half-written or clobbered files."""
    import os
    import threading
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    if isinstance(data, (bytes, bytearray)):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data)
    tmp.replace(p)
