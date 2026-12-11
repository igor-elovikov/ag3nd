"""Pinhole cameras for photo matching: solve a photo's camera from a few clicked points, render the model
through it pixel-exactly (off-centre principal point, real focal length), rectify planes for tracing.

    cam = solve_camera([(812, 1630), (1190, 1702), ...],            # pixels you read with ref_grid(zoom=)
                       [(-0.2, -0.2, 0), (0.2, -0.2, 0), ...],        # the same points on the model (m)
                       image_size=(1280, 1920))
    print(cam)                                    # position, f, fov, principal point, reprojection rms (px)
    match_view(model, "refs/chair.jpg", camera=cam)            # exact-camera IoU, no fitting
    render_camera(model, cam, "work/cmp.png", photo="refs/chair.jpg")   # photo | render | overlay
    img = rectify_plane("refs/facade.jpg", quad=[(..), (..), (..), (..)], size_m=(8.0, 11.5))  # front-on, metric
    shape = trace_image(img, px_per_m=200)

Pixel convention: (u, v) with u to the right and v DOWN from the top-left corner of the full image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._util import GeomError, unit, vec3


@dataclass
class Camera:
    """Pinhole camera. R rows = camera axes in world coordinates (x right, y DOWN, z forward = viewing
    direction); position = optical centre (m); f = focal length in pixels; (cx, cy) principal point (px);
    width/height = image size (px)."""
    position: np.ndarray
    R: np.ndarray
    f: float
    cx: float
    cy: float
    width: int
    height: int
    rms: float | None = None
    residuals: np.ndarray | None = field(default=None, repr=False)
    info: dict | None = field(default=None, repr=False)      # solve_camera: uncertainty and warnings

    # ---------------------------------------------------------------- construction
    @staticmethod
    def look_at(eye, target, *, size=(1024, 1024), fov: float | None = None, f: float | None = None,
                roll: float = 0.0, up=(0, 0, 1), principal=None) -> "Camera":
        """Camera at `eye` looking at `target`. fov = vertical field of view (deg) or f = focal length (px)."""
        eye, target = vec3(eye), vec3(target)
        z = unit(target - eye)
        upv = np.asarray(up, float)
        if abs(np.dot(unit(upv), z)) > 0.999:
            upv = np.array([0.0, 1.0, 0.0])
        x = unit(np.cross(z, upv))
        y = np.cross(z, x)
        if roll:
            c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
            x, y = c * x + s * y, -s * x + c * y
        W, H = int(size[0]), int(size[1])
        if f is None:
            f = 0.5 * H / math.tan(math.radians(fov or 40.0) / 2)
        cx, cy = principal if principal is not None else (W / 2, H / 2)
        return Camera(eye, np.vstack([x, y, z]), float(f), float(cx), float(cy), W, H)

    @staticmethod
    def from_view(view: dict, target, *, distance: float, size=(1024, 1024)) -> "Camera":
        """Camera for an ag3nd view dict {azimuth, elevation, fov, roll} at `distance` from `target`."""
        from .imageref import view_dir
        d, up = view_dir(view.get("azimuth", 0.0), view.get("elevation", 0.0), view.get("roll", 0.0))
        eye = vec3(target) + d * distance
        return Camera.look_at(eye, target, size=size, fov=view.get("fov") or 30.0, up=up)

    # ---------------------------------------------------------------- queries
    @property
    def fov(self) -> float:
        """Vertical field of view (deg) of the full image."""
        return math.degrees(2 * math.atan(0.5 * self.height / self.f))

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> (pixels (N,2), depth (N,)). Depth <= 0 means behind the camera."""
        P = np.atleast_2d(np.asarray(points, float))
        Xc = (P - self.position) @ self.R.T
        z = Xc[:, 2]
        zs = np.where(np.abs(z) < 1e-12, 1e-12, z)
        uv = np.column_stack([self.f * Xc[:, 0] / zs + self.cx, self.f * Xc[:, 1] / zs + self.cy])
        return uv, z

    def ray(self, pixels) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (N,2) -> (origins, unit directions) in world space."""
        px = np.atleast_2d(np.asarray(pixels, float))
        d = np.column_stack([(px[:, 0] - self.cx) / self.f, (px[:, 1] - self.cy) / self.f, np.ones(len(px))])
        d = d @ self.R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.repeat(self.position[None], len(px), 0), d

    def scaled(self, k: float) -> "Camera":
        """Same camera for an image resized by k."""
        return Camera(self.position, self.R, self.f * k, self.cx * k, self.cy * k, int(round(self.width * k)),
                      int(round(self.height * k)), self.rms)

    def cropped(self, crop) -> "Camera":
        """Same camera for a crop (x0, y0, x1, y1) of the image."""
        x0, y0, x1, y1 = crop
        return Camera(self.position, self.R, self.f, self.cx - x0, self.cy - y0, int(x1 - x0), int(y1 - y0), self.rms)

    def gl_matrices(self, near: float, far: float):
        """(projection, modelview) 4x4 for OpenGL rendering of exactly this image (off-axis frustum)."""
        mv = np.eye(4)
        mv[0, :3], mv[1, :3], mv[2, :3] = self.R[0], -self.R[1], -self.R[2]
        mv[:3, 3] = -mv[:3, :3] @ self.position
        n, fa = near, far
        l = -self.cx * n / self.f
        r = (self.width - self.cx) * n / self.f
        t = self.cy * n / self.f
        b = -(self.height - self.cy) * n / self.f
        P = np.zeros((4, 4))
        P[0, 0] = 2 * n / (r - l)
        P[0, 2] = (r + l) / (r - l)
        P[1, 1] = 2 * n / (t - b)
        P[1, 2] = (t + b) / (t - b)
        P[2, 2] = -(fa + n) / (fa - n)
        P[2, 3] = -2 * fa * n / (fa - n)
        P[3, 2] = -1
        return P, mv

    def to_dict(self) -> dict:
        return {"position": self.position.tolist(), "R": self.R.tolist(), "f": self.f, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height, "rms": self.rms}

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        return Camera(np.asarray(d["position"], float), np.asarray(d["R"], float), float(d["f"]), float(d["cx"]),
                      float(d["cy"]), int(d["width"]), int(d["height"]), d.get("rms"))

    def __str__(self):
        az = math.degrees(math.atan2(-self.R[2][0], self.R[2][1])) if True else 0
        fwd = self.R[2]
        el = -math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
        az = math.degrees(math.atan2(-fwd[0], fwd[1]))
        s = (f"Camera at ({self.position[0]:.3f}, {self.position[1]:.3f}, {self.position[2]:.3f}) m, looking "
             f"az {az:.1f} el {el:.1f} deg, f {self.f:.0f} px (vertical fov {self.fov:.1f} deg), principal point "
             f"({self.cx:.0f}, {self.cy:.0f}) of {self.width}x{self.height}")
        if self.rms is not None:
            s += f", reprojection rms {self.rms:.2f} px"
        return s


# ---------------------------------------------------------------- solving

def _rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _log_rot(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def _dlt(x2, X3):
    A = []
    for (u, v), (X, Y, Z) in zip(x2, X3):
        A.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
        A.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    P = Vt[-1].reshape(3, 4)
    M = P[:, :3]
    # RQ decomposition of M = K R
    from scipy.linalg import rq
    K, R = rq(M)
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        R, P = -R, -P
    C = -np.linalg.solve(P[:, :3], P[:, 3])
    K = K / K[2, 2]
    return K, R, C


def solve_camera(points_2d, points_3d, image_size, *, f: float | None = None, principal=None,
                 fit_principal: bool = False, init=None, params0=None, curves=None, level=None,
                 fov_range=(2.0, 120.0), loss: str = "linear"):
    """Solve a photo's pinhole camera from point correspondences (pixels <-> model metres).

    points_2d: (N,2) pixels (u right, v down, full-image coordinates). points_3d: (N,3) metres — or a function
    params -> (N,3) to ALSO solve unknown dimensions (give params0); then returns (camera, params).
    6+ points: no initial guess needed (several starts are tried: DLT + view grids). Fewer (4-5): give f= (focal px)
    or init= (Camera or view dict with azimuth/elevation/distance/fov). principal: fixed principal point (default
    image centre); fit_principal=True solves it too (needs 8+ well-spread points; cropped photos have off-centre
    principal points).
    curves: [(pixels (M,2), model polyline (K,3) or params -> (K,3)), ...] — edge pixels of round parts (rims,
    wheels, labels, arches) matched by distance to the projected curve; pins cameras that points alone leave loose.
    level: "roll" keeps the horizon level (no roll), True also keeps the optical axis horizontal (perspective-
    corrected / shift-lens photos: verticals stay vertical; combine with fit_principal=True).
    fov_range: plausible vertical field of view (deg) — the focal length cannot run away to a telescope.
    loss: "linear" | "soft_l1" | "huber" (robust to a few bad clicks).
    Returns a Camera with .rms, .residuals (px) and .info (uncertainty, warnings); check rms < ~3 px, the warnings,
    and render_camera overlays. Several photos sharing unknown dimensions: solve_cameras()."""
    view = dict(points_2d=points_2d, points_3d=points_3d, image_size=image_size, f=f, principal=principal,
                fit_principal=fit_principal, init=init, curves=curves, level=level)
    cams, pr = solve_cameras([view], params0=params0, fov_range=fov_range, loss=loss)
    return (cams[0], pr) if callable(points_3d) else cams[0]


def solve_cameras(views, *, params0=None, fov_range=(2.0, 120.0), loss: str = "linear"):
    """Solve several photos' cameras jointly with SHARED unknown dimensions (the same object in every photo):
    views = [dict(points_2d=, points_3d=array | params -> array, image_size=, f=, principal=, fit_principal=, init=,
    curves=, level=), ...] (keys as in solve_camera). Returns (cameras, params)."""
    from scipy.optimize import least_squares
    p0 = np.asarray(params0 if params0 is not None else [], float)
    vs = [_View(v, p0) for v in views]
    # ---- starting cameras: refine every candidate per view (shared params held at params0), keep the best
    for v in vs:
        best = None
        for cam0 in v.starts():
            v.cam0 = cam0
            z0 = v.z0()
            fun = lambda z, v=v: v.resid(z, p0, fov_range)
            try:
                sol = least_squares(fun, z0, method=_method(len(fun(z0)), len(z0), loss), loss=loss, max_nfev=2000)
            except Exception:
                continue
            if best is None or sol.cost < best[0]:
                best = (sol.cost, cam0, sol.x)
        if best is None:
            raise GeomError("solve_camera: no starting camera converged", "give init= or f=, or more points")
        _, v.cam0, v.zbest = best
    # ---- joint refinement (views + shared params)
    sizes = [len(v.zbest) for v in vs]
    zj0 = np.concatenate([v.zbest for v in vs] + [p0])

    def split(z):
        out, k = [], 0
        for n in sizes:
            out.append(z[k:k + n]); k += n
        return out, z[k:]

    def resid(z):
        zs, pr = split(z)
        return np.concatenate([v.resid(zi, pr, fov_range) for v, zi in zip(vs, zs)])

    if len(p0) or len(vs) > 1:
        sol = least_squares(resid, zj0, method=_method(len(resid(zj0)), len(zj0), loss), loss=loss, max_nfev=4000)
        zj, jac, fval = sol.x, sol.jac, sol.fun
    else:
        zj = zj0
        sol = least_squares(resid, zj0, method=_method(len(resid(zj0)), len(zj0), loss), loss=loss, max_nfev=50)
        zj, jac, fval = sol.x, sol.jac, sol.fun
    zs, pr = split(zj)
    # parameter uncertainty (Gauss-Newton covariance, scaled by the residual variance)
    cov = None
    try:
        dof = max(len(fval) - len(zj), 1)
        cov = np.linalg.pinv(jac.T @ jac) * float(fval @ fval) / dof
    except Exception:
        pass
    cams, k = [], 0
    for v, zi in zip(vs, zs):
        sub = None if cov is None else cov[k:k + len(zi), k:k + len(zi)]
        cams.append(v.camera(zi, pr, sub, fov_range))
        k += len(zi)
    return cams, np.asarray(pr)


def _method(m, n, loss):
    return "lm" if loss == "linear" and m >= n + 2 else "trf"


class _View:
    """One photo in a camera solve: data, unknowns layout, residuals."""

    def __init__(self, d, p0):
        self.x2 = np.asarray(d.get("points_2d") if d.get("points_2d") is not None else np.zeros((0, 2)), float).reshape(-1, 2)
        self.W, self.H = int(d["image_size"][0]), int(d["image_size"][1])
        p3 = d.get("points_3d")
        self.p3 = p3 if p3 is not None else np.zeros((0, 3))
        self.param_mode = callable(self.p3)
        self.X3_0 = np.asarray(self.p3(p0) if self.param_mode else self.p3, float).reshape(-1, 3)
        if len(self.x2) != len(self.X3_0):
            raise GeomError(f"solve_camera: {len(self.x2)} pixel points but {len(self.X3_0)} model points")
        self.curves = []
        for c in d.get("curves") or []:
            px, cv = c[0], c[1]
            w = float(c[2]) if len(c) > 2 else 1.0
            self.curves.append((np.asarray(px, float).reshape(-1, 2), cv, w))
        if len(self.x2) < 4 and not (self.curves and d.get("init") is not None):
            raise GeomError("solve_camera needs at least 4 point pairs (6+ without an initial guess), "
                            "or curves= with init=")
        self.f = d.get("f")
        pp = d.get("principal")
        self.pp = np.asarray(pp if pp is not None else (self.W / 2, self.H / 2), float)
        self.fit_pp = bool(d.get("fit_principal"))
        self.level = d.get("level")
        self.init = d.get("init")
        self.p0 = p0

    def _pts_all(self, pr):
        """Model points and curve samples for the start search."""
        P = [self.X3_0] if len(self.X3_0) else []
        for _, cv, _ in self.curves:
            P.append(np.asarray(cv(pr) if callable(cv) else cv, float).reshape(-1, 3))
        return np.vstack(P) if P else np.zeros((0, 3))

    def starts(self):
        W, H = self.W, self.H
        if isinstance(self.init, Camera):
            return [self.init]
        if isinstance(self.init, dict):
            X = self._pts_all(self.p0)
            c = X.mean(0)
            dist = self.init.get("distance", 3 * np.ptp(X, 0).max() + 1e-3)
            cam = Camera.from_view(self.init, self.init.get("target", c), distance=dist, size=(W, H))
            if self.f:
                cam = Camera(cam.position, cam.R, float(self.f), cam.cx, cam.cy, W, H)
            return [Camera(cam.position, cam.R, cam.f, self.pp[0], self.pp[1], W, H)]
        out = []
        x2, X3 = self.x2, self.X3_0
        if len(x2) >= 6 and np.linalg.matrix_rank(X3 - X3.mean(0)) == 3:
            try:
                K, R, C = _dlt(x2, X3)
                ff = self.f or float(np.sqrt(abs(K[0, 0] * K[1, 1])))
                if np.isfinite(ff) and ff > 0 and np.all(np.isfinite(C)):
                    out.append(Camera(C, R, ff, self.pp[0], self.pp[1], W, H))
            except Exception:
                pass
        for fov in ((None,) if self.f else (50.0, 20.0)):
            try:
                out.append(_grid_init(x2, X3, (W, H), self.f or 0.5 * H / math.tan(math.radians(fov) / 2), self.pp))
            except GeomError:
                pass
        if not out:
            raise GeomError("solve_camera: could not find a starting camera", "give init= or f=, or more points")
        return out

    def z0(self):
        z = list(np.zeros(3)) + list(self.cam0.position)
        if not self.f:
            z.append(math.log(self.cam0.f))
        if self.fit_pp:
            z += list(self.pp)
        return np.asarray(z, float)

    def unpack(self, z):
        R = _rodrigues(z[0:3]) @ self.cam0.R
        C = z[3:6]
        k = 6
        if self.f:
            ff = float(self.f)
        else:
            ff = math.exp(z[k]); k += 1
        cx, cy = (z[k], z[k + 1]) if self.fit_pp else self.pp
        return R, C, ff, cx, cy

    def _project(self, X, R, C, ff, cx, cy):
        Xc = (X - C) @ R.T
        zc = np.where(Xc[:, 2] < 1e-6, 1e-6, Xc[:, 2])
        return np.column_stack([ff * Xc[:, 0] / zc + cx, ff * Xc[:, 1] / zc + cy]), Xc[:, 2]

    def point_resid(self, z, pr):
        R, C, ff, cx, cy = self.unpack(z)
        X3 = np.asarray(self.p3(pr), float).reshape(-1, 3) if self.param_mode else self.X3_0
        if not len(X3):
            return np.zeros((0, 2)), np.zeros(0)
        uv, depth = self._project(X3, R, C, ff, cx, cy)
        return uv - self.x2, depth

    def curve_resid(self, z, pr):
        R, C, ff, cx, cy = self.unpack(z)
        out = []
        for px, cv, w in self.curves:
            P = np.asarray(cv(pr) if callable(cv) else cv, float).reshape(-1, 3)
            uv, depth = self._project(P, R, C, ff, cx, cy)
            out.append(w * _dist_to_polyline(px, uv))
            out.append(50.0 * np.minimum(depth, 0))
        return np.concatenate(out) if out else np.zeros(0)

    def resid(self, z, pr, fov_range):
        R, C, ff, cx, cy = self.unpack(z)
        r, depth = self.point_resid(z, pr)
        parts = [r.T.reshape(-1), 50.0 * np.minimum(depth, 0), self.curve_resid(z, pr)]
        if self.level:
            parts.append([10.0 * ff * R[0, 2]])                     # camera x axis horizontal: no roll
            if self.level is True:
                parts.append([10.0 * ff * R[2, 2]])                 # optical axis horizontal
        if fov_range and not self.f:
            fmin = 0.5 * self.H / math.tan(math.radians(fov_range[1]) / 2)
            fmax = 0.5 * self.H / math.tan(math.radians(fov_range[0]) / 2)
            parts.append([1e3 * max(0.0, math.log(ff / fmax)), 1e3 * max(0.0, math.log(fmin / ff))])
        return np.concatenate([np.asarray(p, float).reshape(-1) for p in parts])

    def camera(self, z, pr, cov, fov_range):
        R, C, ff, cx, cy = self.unpack(z)
        r, depth = self.point_resid(z, pr)
        if len(r):
            per = np.linalg.norm(r, axis=1)
        else:
            per = np.abs(self.curve_resid(z, pr))
        rms = float(np.sqrt((per ** 2).mean())) if len(per) else 0.0
        cam = Camera(np.asarray(C, float), R, float(ff), float(cx), float(cy), self.W, self.H, rms, per)
        X = self._pts_all(pr) if not self.param_mode else np.vstack(
            [np.asarray(self.p3(pr), float).reshape(-1, 3), self._pts_all(pr)[len(self.X3_0):]])
        cen = X.mean(0) if len(X) else C
        dist = float(np.linalg.norm(C - cen))
        info = {"distance": dist, "warnings": []}
        if cov is not None and np.all(np.isfinite(cov)):
            d = (cen - C) / max(dist, 1e-12)
            info["distance_sigma"] = float(math.sqrt(max(d @ cov[3:6, 3:6] @ d, 0.0)))
            if not self.f:
                info["f_rel_sigma"] = float(math.sqrt(max(cov[6, 6], 0.0)))
        warn = info["warnings"]
        if self.curves and not len(r):
            warn.append("rms is over curve pixels only")
        if info.get("f_rel_sigma", 0) > 0.15:
            warn.append(f"focal length / distance poorly determined (f +-{100 * info['f_rel_sigma']:.0f}%, distance "
                        f"+-{info.get('distance_sigma', 0):.2g} m): points nearly coplanar or far away -> fix f= "
                        "(EXIF or a typical lens), add points at other depths (the same feature near and far), or "
                        "curves=")
        elif info.get("distance_sigma", 0) > 0.1 * dist:
            warn.append(f"camera distance poorly determined (+-{info['distance_sigma']:.2g} m of {dist:.2g} m)")
        if fov_range and not self.f:
            fmin = 0.5 * self.H / math.tan(math.radians(fov_range[1]) / 2)
            fmax = 0.5 * self.H / math.tan(math.radians(fov_range[0]) / 2)
            if ff > 0.97 * fmax or ff < 1.03 * fmin:
                warn.append(f"focal length hit the fov_range limit ({cam.fov:.1f} deg): the solve is degenerate -> "
                            "fix f= or add points at other depths")
        if len(depth) and (depth <= 0).any():
            warn.append(f"{int((depth <= 0).sum())} points are behind the camera")
        if len(X) and C[2] < X[:, 2].min() - 0.25 * float(np.ptp(X, 0).max()):
            warn.append(f"camera is {X[:, 2].min() - C[2]:.2g} m below the model's lowest point — fine for a photo "
                        "looking up, otherwise the solve is wrong (stitched panorama? wrong clicks?)")
        if rms > 5:
            warn.append(f"reprojection rms {rms:.1f} px is high: check point order/clicks (cam.residuals per point), "
                        "add points, or give f=/init=")
        cam.info = info
        if warn:
            from . import diag
            for w in warn:
                if w != "rms is over curve pixels only":
                    diag.warn("solve_camera: " + w)
        return cam


def _dist_to_polyline(px, uv):
    """Distance of each pixel (M,2) to the polyline uv (K,2)."""
    a, b = uv[:-1], uv[1:]
    ab = b - a
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    ap = px[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(2) / L2[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.sqrt(((px[:, None, :] - q) ** 2).sum(2)).min(1)


def _grid_init(x2, X3, size, f, pp):
    """Coarse search over viewing directions for a starting camera (few points, no DLT)."""
    W, H = size
    c = X3.mean(0)
    ext = float(np.ptp(X3, 0).max()) or 1.0
    ff = f or 0.5 * H / math.tan(math.radians(25))
    best = None
    for az in range(-180, 180, 20):
        for el in (-20, 0, 15, 30, 50, 70):
            for dist in (1.5, 3, 6, 12):
                cam = Camera.from_view({"azimuth": az, "elevation": el}, c, distance=dist * ext, size=size)
                cam = Camera(cam.position, cam.R, ff, pp[0], pp[1], W, H)
                uv, z = cam.project(X3)
                if (z <= 0).any():
                    continue
                # best similarity alignment in 2D (scale + translation) as a cheap score
                a = uv - uv.mean(0)
                b = x2 - x2.mean(0)
                s = (a * b).sum() / max((a * a).sum(), 1e-12)
                e = np.linalg.norm(s * a - b, axis=1).mean()
                if s > 0 and (best is None or e < best[0]):
                    best = (e, cam, s)
    if best is None:
        raise GeomError("solve_camera: could not find a starting camera", "give init= or f=, or more points")
    e, cam, s = best
    # move along the viewing axis to match the apparent scale
    c_dist = np.linalg.norm(cam.position - c)
    pos = c - cam.forward * c_dist / s
    return Camera(pos, cam.R, cam.f, cam.cx, cam.cy, cam.width, cam.height)


# ---------------------------------------------------------------- rendering through a camera

def render_camera(obj, camera: Camera, path=None, *, photo=None, scale: float = 1.0, alpha: float = 0.55,
                  edges: bool = True, bg=(0.96, 0.96, 0.97), clip: str | None = None, t: float = 0.0):
    """Render the model exactly as `camera` sees it (same pixels as the photo). With photo=: returns/saves a
    sheet [photo | render | overlay] — the honest likeness check for image tasks. Returns a PIL image.
    clip=, t=: pose a Group at time t of an animation clip first (feedback screenshots carry both)."""
    from .anim import rest_visible
    obj = obj.pose(clip, t) if clip is not None else rest_visible(obj)
    from PIL import Image, ImageDraw
    from .render import _Scene, _collect, _edges, _font
    cam = camera.scaled(scale) if scale != 1.0 else camera
    W, H = cam.width, cam.height
    parts = _collect(obj, None)
    scene = _Scene(parts, "material")
    try:
        span = float(np.linalg.norm(scene.hi - scene.lo)) + 1e-9
        corners = np.array([[x, y, z] for x in (scene.lo[0], scene.hi[0]) for y in (scene.lo[1], scene.hi[1])
                            for z in (scene.lo[2], scene.hi[2])])
        depth = (corners - cam.position) @ cam.forward
        near = max(float(depth.min()) * 0.5, span * 1e-4, 1e-4)
        far = float(depth.max()) + span
        P, mv = cam.gl_matrices(near, far)
        rgba, nd, ids = scene.draw(P @ mv, mv, (W, H), wire=False, flat=False, color_mode=0, ortho=False, ss=1)
    finally:
        scene.release()
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    img = np.ones((H, W, 3), np.float32) * np.asarray(bg, np.float32)
    img = img * (1 - a) + rgba[..., :3].astype(np.float32) / 255.0 * a
    if edges:
        e = _edges(nd, ids >= 0, span * 0.01)
        img[e] *= 0.3
    rimg = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    mask = rgba[..., 3] > 0
    if photo is None:
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            rimg.save(path)
        return rimg
    ph = Image.open(photo).convert("RGB")
    if ph.size != (camera.width, camera.height):
        raise GeomError(f"photo is {ph.size[0]}x{ph.size[1]} but the camera is for {camera.width}x{camera.height}",
                        "solve the camera on the full image (or use camera.cropped()/scaled())")
    if scale != 1.0:
        ph = ph.resize((W, H), Image.LANCZOS)
    pa = np.asarray(ph).astype(np.float32) / 255.0
    ov = pa * (1 - alpha * a) + np.asarray(rimg).astype(np.float32) / 255.0 * (alpha * a)
    from scipy import ndimage
    edge = mask & ~ndimage.binary_erosion(mask, iterations=max(1, W // 600))
    ov[edge] = (0.9, 0.08, 0.25)
    sheet = Image.new("RGB", (W * 3 + 20, H + 28), (255, 255, 255))
    sheet.paste(ph, (0, 28))
    sheet.paste(rimg, (W + 10, 28))
    sheet.paste(Image.fromarray((np.clip(ov, 0, 1) * 255).astype(np.uint8)), (2 * W + 20, 28))
    ImageDraw.Draw(sheet).text((4, 5), f"photo | model through the solved camera | overlay (model outline red)   {cam}",
                               fill=(0, 0, 0), font=_font(13))
    if sheet.width > 2400:
        k = 2400 / sheet.width
        sheet = sheet.resize((2400, int(sheet.height * k)), Image.LANCZOS)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
    return sheet


# ---------------------------------------------------------------- plane rectification

def _homography(src, dst):
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, Vt = np.linalg.svd(np.asarray(A, float))
    Hm = Vt[-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def rectify_plane(image, *, quad=None, size_m=None, camera: Camera | None = None, origin=None, u_axis=None,
                  v_axis=None, px_per_m: float = 400.0, out=None):
    """Front-on, metric view of a planar part of a photo (a façade, a chair back, a panel, a drawing shot at an
    angle), ready for ref_grid / trace_image(px_per_m=...).

    Either quad= 4 pixels of a rectangle on the plane in order bottom-left, bottom-right, top-right, top-left,
    with size_m=(width, height) of that rectangle; or camera= (a solved Camera) with origin= (3D bottom-left
    corner), u_axis= / v_axis= (3D vectors spanning width and height, their lengths = the extent in m).
    Output: image where 1 px = 1/px_per_m m, x right along u, y up along v (row 0 = top). Returns a PIL image."""
    from PIL import Image
    im = image if hasattr(image, "size") else Image.open(image)
    im = im.convert("RGB")
    if camera is not None:
        o, uu, vv = vec3(origin), vec3(u_axis), vec3(v_axis)
        corners = np.array([o, o + uu, o + uu + vv, o + vv])
        q, z = camera.project(corners)
        if (z <= 0).any():
            raise GeomError("rectify_plane: the plane is behind the camera")
        w, h = float(np.linalg.norm(uu)), float(np.linalg.norm(vv))
    else:
        if quad is None or size_m is None:
            raise GeomError("rectify_plane needs quad= + size_m= or camera= + origin/u_axis/v_axis")
        q = np.asarray(quad, float).reshape(4, 2)
        w, h = float(size_m[0]), float(size_m[1])
    Wo, Ho = max(2, int(round(w * px_per_m))), max(2, int(round(h * px_per_m)))
    dst = np.array([[0, Ho], [Wo, Ho], [Wo, 0], [0, 0]], float)   # output pixels of BL, BR, TR, TL
    Hm = _homography(dst, q)    # output -> input
    coeffs = (Hm / Hm[2, 2]).ravel()[:8]
    outimg = im.transform((Wo, Ho), Image.PERSPECTIVE, tuple(coeffs), Image.BICUBIC)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        outimg.save(out)
    return outimg
