"""Working from reference images: read coordinates, trace silhouettes into Shapes, compare renders to photos.

Typical loop for a photo or drawing:
    ref_grid("refs/chair.jpg", "work/grid.png", crop=(700, 900, 1100, 1300), zoom=3)  # read pixels as numbers
    cam = solve_camera(pixels, model_points, image_size=(W, H))     # camera.py: exact photo camera from clicks
    r = match_view(model, "refs/chair.jpg", camera=cam)               # pixel-exact silhouette IoU (outline + holes)
    view, r = fit_view(model, "refs/chair.jpg")                        # or: search az/el/fov when no clicks
    flat = rectify_plane("refs/house.jpg", quad=[...], size_m=(8, 11))  # metric front-on view of a plane
    side = trace_image("refs/bottle.png", height=0.195, crop=(80, 40, 400, 900))   # silhouette -> Shape (m)
    prof = image_profile("refs/vase.jpg", height=0.3, smooth=2)       # (radius, z) for revolve
    scan_line("refs/drawing.png", row=412)                            # stroke centres / edges along a row (subpixel)
Masks: silhouette_mask(..., exclude=[(x0, y0, x1, y1), polygon...], include=..., close_gaps=px, key=rgb) or any
(H, W) bool array (ref_mask=) — rulers, stands, hands and labels must not be part of the subject.

Camera convention for `view` dicts: azimuth 0 = front (camera on -Y looking +Y), 90 = right side (+X),
180 = back, -90 = left; elevation = degrees above the horizon; fov = vertical field of view in degrees
(None = orthographic); roll in degrees.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ._util import GeomError, fmt


# ---------------------------------------------------------------- image helpers

def _load(path, crop=None) -> Image.Image:
    if isinstance(path, Image.Image):
        im = path
    elif isinstance(path, np.ndarray):
        a = path
        if a.dtype == bool:
            a = (~a * 255).astype(np.uint8)        # mask -> dark subject on white
        im = Image.fromarray(a)
    else:
        p = Path(path)
        if not p.exists():
            raise GeomError(f"image not found: {p}")
        im = Image.open(p)
        im.load()
    if crop is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in crop)
        im = im.crop((x0, y0, x1, y1))
    return im


def ref_grid(path, out=None, *, step: int | None = None, crop=None, zoom: float = 1.0, color=(255, 0, 140)) -> Path:
    """Copy of the image with a labelled pixel grid so you can READ positions and proportions as numbers
    instead of guessing. crop=(x0, y0, x1, y1) + zoom=3 magnifies a detail; labels stay in ORIGINAL full-image
    pixel coordinates (what solve_camera / scan_line / crop= expect). Returns the output path."""
    im = _load(path, crop).convert("RGB")
    ox, oy = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
    if zoom != 1.0:
        im = im.resize((max(1, int(im.width * zoom)), max(1, int(im.height * zoom))), Image.LANCZOS)
    W, H = im.size
    if step is None:
        raw = max(W, H) / zoom / 25
        step = max(1, int(nice := (round(raw / 10) * 10 if raw >= 10 else (5 if raw >= 4 else (2 if raw >= 1.5 else 1)))))
    dr = ImageDraw.Draw(im, "RGBA")
    from .render import _font
    f = _font(max(10, min(W, H) // 70))
    fs = _font(max(9, min(W, H) // 95))
    x_first = int(np.ceil(ox / step) * step)
    for xo in range(x_first, ox + int(W / zoom) + 1, step):
        x = (xo - ox) * zoom
        major = (xo // step) % 5 == 0
        dr.line([(x, 0), (x, H)], fill=color + ((170,) if major else (70,)), width=2 if major else 1)
        lab = f if major else fs
        dr.text((x + 2, 2), str(xo), fill=color + (255,), font=lab)
        dr.text((x + 2, H - lab.size - 4), str(xo), fill=color + (255,), font=lab)
    y_first = int(np.ceil(oy / step) * step)
    for yo in range(y_first, oy + int(H / zoom) + 1, step):
        y = (yo - oy) * zoom
        major = (yo // step) % 5 == 0
        dr.line([(0, y), (W, y)], fill=color + ((170,) if major else (70,)), width=2 if major else 1)
        lab = f if major else fs
        dr.text((2, y + 2), str(yo), fill=color + (255,), font=lab)
        dr.text((W - 4 * lab.size - 4, y + 2), str(yo), fill=color + (255,), font=lab)
    info = f"grid {step}px (bold every {5 * step}), labels = full-image px" + (f", zoom x{zoom:g}" if zoom != 1 else "")
    dr.text((6, H // 2), info, fill=(0, 0, 0, 255), font=f)
    if out:
        pth = Path(out)
    elif isinstance(path, (str, Path)):
        pth = Path(path).with_name(Path(path).stem + "_grid.png")
    else:
        raise GeomError("ref_grid on an array needs out=")
    pth.parent.mkdir(parents=True, exist_ok=True)
    im.save(pth)
    return pth


def _otsu(v: np.ndarray) -> float:
    """Otsu threshold; robust for (near-)binary images."""
    v = np.asarray(v, float).ravel()
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return hi + 1e-6
    hist, edges = np.histogram(v, bins=256, range=(lo, hi))
    p = hist / max(hist.sum(), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w - mu) ** 2 / (w * (1 - w))
    sb = np.nan_to_num(sb)
    i = int(np.argmax(sb))
    return float(edges[i + 1])


def _region_mask(shape_hw, regions, offset):
    """Rects (x0, y0, x1, y1) or polygons [(x, y), ...] in full-image pixels -> bool mask of the crop."""
    H, W = shape_hw
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    ox, oy = offset
    for r in regions:
        r = np.asarray(r, float)
        if r.ndim == 1 and len(r) == 4:
            dr.rectangle([r[0] - ox, r[1] - oy, r[2] - ox, r[3] - oy], fill=255)
        else:
            dr.polygon([(float(x) - ox, float(y) - oy) for x, y in r.reshape(-1, 2)], fill=255)
    return np.asarray(img) > 0


def silhouette_mask(path, *, crop=None, threshold: float | None = None, invert: bool | None = None,
                    mode: str = "auto", fill_holes: bool = True, largest: bool = True, exclude=None, include=None,
                    close_gaps: int | None = None, key=None, warn: bool = True, preview=None) -> np.ndarray:
    """Boolean (H, W) mask of the subject (of the crop, if given).

    mode='auto': alpha channel if present, else colour distance from the background (the crop border colour, or
    key=(r, g, b) 0..255), threshold = normalised RGB distance 0..1.73 (default: Otsu, at least 0.08).
    mode='dark': dark strokes/shapes on light paper (drawings); 'light': the opposite (threshold = brightness 0..1).
    exclude= rects (x0, y0, x1, y1) / polygons in FULL-IMAGE pixels to remove (rulers, stands, hands, labels);
    include= keep only inside these. fill_holes=True closes enclosed regions (outline silhouette); False keeps
    see-through gaps (chair backs, frames). close_gaps= px bridge for open sketch strokes (default auto).
    path may also be an image array / PIL image. Warns when the result looks like strokes, not a silhouette.
    preview="work/mask.png": the photo with the mask edge drawn on it — LOOK at it zoomed before trusting an IoU
    (backdrop shadows, reflections and clutter enter masks silently)."""
    im = _load(path, crop)
    off = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
    if mode == "auto" and key is None and im.mode in ("RGBA", "LA") and np.asarray(im)[..., -1].min() < 250:
        mask = np.asarray(im)[..., -1] > 127
    else:
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
        if mode in ("dark", "light"):
            v = a.mean(-1)
            t = threshold if threshold is not None else _otsu(v)
            mask = v < t if mode == "dark" else v > t
        else:
            if key is not None:
                bg = np.asarray(key, np.float32)[:3] / (255.0 if max(key[:3]) > 1 else 1.0)
            else:
                border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
                bg = np.median(border, axis=0)
            dist = np.linalg.norm(a - bg, axis=-1)
            t = threshold if threshold is not None else max(_otsu(dist), 0.08)
            mask = dist > t
        if invert:
            mask = ~mask
    if exclude:
        mask &= ~_region_mask(mask.shape, exclude, off)
    if include:
        mask &= _region_mask(mask.shape, include, off)
    from scipy import ndimage
    H, W = mask.shape
    if fill_holes:
        # bridge gaps in (scanned / sketched) outlines, fill enclosed areas, then undo the dilation
        k = close_gaps if close_gaps is not None else max(2, int(min(H, W) / 120))
        grown = ndimage.binary_dilation(mask, iterations=max(1, k))
        filled = ndimage.binary_fill_holes(grown)
        mask = ndimage.binary_erosion(filled, iterations=max(1, k)) | (mask & filled)
    elif close_gaps:
        mask = ndimage.binary_closing(mask, iterations=close_gaps)
    mask = ndimage.binary_opening(mask, iterations=1)
    if largest:
        lab, n = ndimage.label(mask)
        if n > 1:
            sizes = ndimage.sum(mask, lab, range(1, n + 1))
            mask = lab == (1 + int(np.argmax(sizes)))
    if warn and mask.any():
        ys, xs = np.nonzero(mask)
        fill = mask.sum() / max((np.ptp(xs) + 1) * (np.ptp(ys) + 1), 1)
        from . import diag
        if fill < 0.12:
            diag.warn(f"silhouette_mask: the subject covers only {fill * 100:.0f}% of its bounding box — looks like "
                      "strokes or a thin frame, not a filled silhouette",
                      "for sketches: mode='dark', close_gaps=6..20; for frames: fill_holes=False; or pass ref_mask=")
        touch = [n for n, hit in (("left", xs.min() == 0), ("top", ys.min() == 0), ("right", xs.max() == W - 1),
                                  ("bottom", ys.max() == H - 1)) if hit]
        if touch:
            diag.warn(f"silhouette_mask: the subject touches the {'/'.join(touch)} edge of the image/crop (cut off "
                      "or merged with the background)", "widen crop=, exclude= what touches it, or use a camera match")
    if preview is not None:
        mask_preview(path, mask, preview, crop=crop)
    return mask


def polygon_mask(image_or_size, regions, *, exclude=None, crop=None) -> np.ndarray:
    """Hand-traced reference mask: union of polygons [(x, y), ...] / rects (x0, y0, x1, y1) in FULL-image px, minus
    exclude= regions -> bool (H, W) of the image (or crop). image_or_size: the photo path/array or (W, H).
    For cluttered photos where silhouette_mask fails; pass the result as ref_mask= (match_view also accepts the
    polygon list itself, or dict(include=[...], exclude=[...]))."""
    if isinstance(image_or_size, (tuple, list)) and len(image_or_size) == 2 and np.isscalar(image_or_size[0]):
        W, H = int(image_or_size[0]), int(image_or_size[1])
        if crop is not None:
            W, H = int(crop[2] - crop[0]), int(crop[3] - crop[1])
    else:
        W, H = _load(image_or_size, crop).size
    off = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
    m = _region_mask((H, W), regions, off)
    if exclude:
        m &= ~_region_mask((H, W), exclude, off)
    return m


def mask_preview(image, mask, out, *, crop=None, color=(255, 0, 255), dim: float = 0.45):
    """Write the photo (or crop) with the mask's edge drawn on it and the outside dimmed: the check that a reference
    mask follows the subject (and not its shadow). Zoom into it with ref_grid(out, ..., zoom=3)."""
    from scipy import ndimage
    im = _load(image, crop).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    m = np.asarray(mask, bool)
    if m.shape != a.shape[:2]:
        raise GeomError(f"mask_preview: mask {m.shape[::-1]} does not match the image {im.size}", "same crop=")
    a[~m] *= dim
    edge = m ^ ndimage.binary_erosion(m, iterations=1)
    edge = ndimage.binary_dilation(edge, iterations=max(1, int(max(a.shape[:2]) / 900)))
    a[edge] = color
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(out)
    return out


def trace_image(path, *, size=None, width: float | None = None, height: float | None = None,
                px_per_m: float | None = None, crop=None, mode: str = "auto", threshold: float | None = None,
                invert: bool | None = None, fill_holes: bool = True, simplify: float = 1.0, largest: bool = True,
                min_area: float = 0.002, origin: str = "bottom_center"):
    """Trace the subject silhouette of an image into a 2D Shape in meters (image up = +y).

    Scale: give one of width= / height= (of the traced subject, m), size=(w, h), or px_per_m=.
    crop=(x0, y0, x1, y1) in pixels restricts tracing to one view of a drawing (read pixels with ref_grid).
    largest=True keeps only the biggest region. simplify: tolerance in pixels.
    origin: 'bottom_center' (default, good for revolve/extrude), 'center', 'bottom_left', 'image' (pixel origin
    at the BOTTOM-left of the crop, x right, y up — i.e. image row H-1 is y=0).
    path may be a file, an image array, a PIL image (e.g. from rectify_plane) or a bool mask.
    For revolve profiles: trace the full silhouette, then `& rect(...)` the right half (x >= 0).
    """
    from skimage import measure
    from .shape2d import Shape
    mask = silhouette_mask(path, crop=crop, threshold=threshold, invert=invert, mode=mode, fill_holes=fill_holes,
                           largest=largest)
    if not mask.any():
        raise GeomError("trace_image: no subject found", "pass mode='dark' for line drawings, or threshold=/invert=")
    if largest:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        if n > 1:
            sizes = ndimage.sum(mask, lab, range(1, n + 1))
            mask = lab == (1 + int(np.argmax(sizes)))
    H, W = mask.shape
    contours = measure.find_contours(np.pad(mask.astype(float), 1), 0.5)
    polys = []
    for c in contours:
        pts = np.column_stack([c[:, 1] - 1, (H - 1) - (c[:, 0] - 1)])  # x right, y up (pixels)
        if len(pts) < 4:
            continue
        polys.append(pts)
    if not polys:
        raise GeomError("trace_image: no contour found")
    shp = Shape.from_polygons(polys, fill="evenodd")
    if simplify:
        shp = shp.simplify(simplify)
    # drop specks
    total = shp.area
    parts = [p for p in shp.parts() if p.area >= min_area * total]
    if parts:
        out = parts[0]
        for p in parts[1:]:
            out = out | p
        shp = out
    lo, hi = shp.bounds
    wpx, hpx = hi - lo
    if px_per_m:
        s = 1.0 / px_per_m
    elif width:
        s = width / wpx
    elif height:
        s = height / hpx
    elif size:
        s = None
    else:
        raise GeomError("trace_image needs a scale", "pass height= or width= (meters) or px_per_m=")
    if s is None:
        sx, sy = size[0] / wpx, size[1] / hpx
    else:
        sx = sy = s
    if origin == "bottom_center":
        shp = shp.move(-(lo[0] + hi[0]) / 2, -lo[1])
    elif origin == "center":
        shp = shp.move(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2)
    elif origin == "bottom_left":
        shp = shp.move(-lo[0], -lo[1])
    return shp.scale(sx, sy)


def image_profile(path, *, axis: str = "vertical", height: float | None = None, width: float | None = None,
                  crop=None, mode: str = "auto", threshold: float | None = None, samples: int = 64,
                  smooth: float = 0.0, trim_ends: bool = True, exclude=None, ref_mask=None):
    """Half-width profile of a (roughly symmetric) silhouette, for revolve(): (N, 2) array of (radius, height)
    in metres from bottom to top, around the silhouette's centre line. Edges are measured with subpixel accuracy;
    trim_ends drops the partial rows at the very top/bottom (stroke ends); smooth = Gaussian sigma in samples
    (1-3 removes pixel stair-steps). Use: revolve(polygon([(0, z0), *pts, (0, z1)]))."""
    mask = np.asarray(ref_mask, bool) if ref_mask is not None else \
        silhouette_mask(path, crop=crop, threshold=threshold, mode=mode, exclude=exclude, warn=False)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise GeomError("image_profile: no subject found")
    y0, y1 = ys.min(), ys.max()
    if trim_ends and y1 - y0 > 20:
        k = max(1, int((y1 - y0) * 0.004))
        y0, y1 = y0 + k, y1 - k
    rows = np.linspace(y1, y0, samples)
    soft = _soft_mask(mask)
    widths, centers = [], []
    for r in rows:
        ri = int(round(r))
        lr = _row_edges(soft[ri])
        if lr is None:
            widths.append(0.0)
            centers.append(np.nan)
        else:
            widths.append(0.5 * (lr[1] - lr[0]))
            centers.append(0.5 * (lr[0] + lr[1]))
    widths = np.asarray(widths)
    if smooth:
        from scipy.ndimage import gaussian_filter1d
        widths = gaussian_filter1d(widths, smooth, mode="nearest")
    hpx = ys.max() - ys.min()
    wpx = xs.max() - xs.min()
    if height:
        s_ = height / max(hpx, 1)
    elif width:
        s_ = width / max(wpx, 1)
    else:
        raise GeomError("image_profile needs height= or width=")
    zs = (ys.max() - rows) * s_
    return np.column_stack([widths * s_, zs])


def _soft_mask(mask):
    """Mask -> float image with anti-aliased edges (for subpixel crossings)."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(mask.astype(np.float32), 0.7)


def _row_edges(v, t: float = 0.5):
    """First rising and last falling subpixel crossing of t in a 1D profile, or None."""
    above = v > t
    if not above.any():
        return None
    i0 = int(np.argmax(above))
    i1 = len(v) - 1 - int(np.argmax(above[::-1]))
    left = i0 - 0.5 if i0 == 0 else (i0 - 1) + (t - v[i0 - 1]) / max(v[i0] - v[i0 - 1], 1e-9)
    right = i1 + 0.5 if i1 == len(v) - 1 else i1 + (v[i1] - t) / max(v[i1] - v[i1 + 1], 1e-9)
    return float(left), float(right)


def scan_line(path, *, row: float | None = None, col: float | None = None, crop=None, mode: str = "dark",
              threshold: float | None = None, ref_mask=None) -> dict:
    """Read a drawing/photo numerically along one row or column (FULL-image pixels): every run of 'subject'
    pixels with subpixel start/end and centre. mode='dark' (strokes on paper — centres = line positions, the
    accurate way to read a dimensioned drawing), 'light', 'auto' (subject vs background), or ref_mask= a bool mask.
    Returns {'runs': [(start, end, centre, width), ...], 'edges': (first, last) or None} in full-image px."""
    if (row is None) == (col is None):
        raise GeomError("scan_line needs exactly one of row= or col=")
    ox, oy = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
    if ref_mask is not None:
        m = np.asarray(ref_mask, bool)
        soft = _soft_mask(m)
    else:
        im = _load(path, crop)
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
        if mode in ("dark", "light"):
            v = a.mean(-1)
            t = threshold if threshold is not None else _otsu(v)
            soft = np.clip(0.5 + (t - v) / 0.1, 0, 1) if mode == "dark" else np.clip(0.5 + (v - t) / 0.1, 0, 1)
        else:
            soft = _soft_mask(silhouette_mask(path, crop=crop, threshold=threshold, mode=mode, warn=False))
    if row is not None:
        line = soft[int(round(row - oy))]
        base = ox
    else:
        line = soft[:, int(round(col - ox))]
        base = oy
    above = line > 0.5
    runs = []
    i = 0
    n = len(line)
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            s0 = i - 0.5 if i == 0 else (i - 1) + (0.5 - line[i - 1]) / max(line[i] - line[i - 1], 1e-9)
            s1 = j + 0.5 if j == n - 1 else j + (line[j] - 0.5) / max(line[j] - line[j + 1], 1e-9)
            runs.append((base + s0, base + s1, base + 0.5 * (s0 + s1), s1 - s0))
            i = j + 1
        else:
            i += 1
    edges = (runs[0][0], runs[-1][1]) if runs else None
    return {"runs": [tuple(round(float(x), 2) for x in r) for r in runs],
            "edges": None if edges is None else (round(edges[0], 2), round(edges[1], 2))}


def edge_profile(path, *, rows=None, cols=None, crop=None, mode: str = "auto", threshold: float | None = None,
                 ref_mask=None, exclude=None) -> np.ndarray:
    """Subpixel silhouette edges over many rows (or cols): array of (row, left, right, width, centre) in full-image
    px (rows=N samples evenly, or a list of rows). For proportions, tapers, symmetry checks, revolve profiles."""
    m = np.asarray(ref_mask, bool) if ref_mask is not None else \
        silhouette_mask(path, crop=crop, threshold=threshold, mode=mode, exclude=exclude, warn=False)
    ox, oy = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
    soft = _soft_mask(m)
    if cols is not None:
        soft = soft.T
        ox, oy = oy, ox
        rows = cols
    ys = np.nonzero(m.any(axis=1) if cols is None else m.any(axis=0))[0]
    if not len(ys):
        raise GeomError("edge_profile: no subject found")
    if rows is None or isinstance(rows, int):
        rows = np.linspace(ys.min(), ys.max(), rows or 32) + oy
    out = []
    for r in rows:
        lr = _row_edges(soft[int(round(r - oy))])
        if lr is not None:
            out.append((float(r), lr[0] + ox, lr[1] + ox, lr[1] - lr[0], 0.5 * (lr[0] + lr[1]) + ox))
    return np.asarray(out)


# ---------------------------------------------------------------- camera-matched comparison

def view_dir(azimuth: float = 0.0, elevation: float = 0.0, roll: float = 0.0):
    """(direction from target to camera, up) for a camera at azimuth/elevation (degrees; see module doc)."""
    az, el = math.radians(azimuth), math.radians(elevation)
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    up = np.array([0.0, 0.0, 1.0])
    if abs(d[2]) > 0.999:
        up = np.array([-math.sin(az), math.cos(az), 0.0])
    if roll:
        from ._util import rot_axis_angle
        up = rot_axis_angle(d, roll) @ up
    return d, up


@dataclass
class MatchResult:
    """iou = OUTLINE IoU (both silhouettes hole-filled: proportions/outline); iou_holes = with see-through gaps
    kept on both sides (frames, chair backs, railings, lattices) — report both for open structures."""
    iou: float
    aspect_ref: float
    aspect_model: float
    image: Path | None
    notes: str = ""
    iou_holes: float | None = None
    view: dict | None = None
    camera: object | None = None

    def __str__(self):
        err = (self.aspect_model / self.aspect_ref - 1) * 100 if self.aspect_ref else 0
        h = f" | holes IoU {self.iou_holes:.3f}" if self.iou_holes is not None else ""
        v = f" | view {self.view}" if self.view else ""
        return (f"outline IoU {self.iou:.3f}{h} | width/height: reference {self.aspect_ref:.3f}, model "
                f"{self.aspect_model:.3f} ({err:+.1f}%){v} | {self.notes}" + (f" | image: {self.image}" if self.image else ""))


class _MaskRenderer:
    """Reusable scene for many silhouette renders (fit_view)."""

    def __init__(self, obj):
        from .render import _Scene, _collect
        self.scene = _Scene(_collect(obj, None), "material")

    def release(self):
        self.scene.release()

    def view(self, view: dict, size: tuple[int, int]):
        from .render import _look, _ortho, _persp
        scene = self.scene
        d, up = view_dir(view.get("azimuth", 0.0), view.get("elevation", 0.0), view.get("roll", 0.0))
        r = np.cross(up, d)
        r /= np.linalg.norm(r)
        u = np.cross(d, r)
        lo, hi = scene.lo, scene.hi
        target = np.asarray(view.get("target", (lo + hi) / 2), float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - target
        he = max(np.abs(corners @ r).max(), np.abs(corners @ u).max()) * 1.05
        span = float(np.linalg.norm(hi - lo)) + 1e-9
        W, H = size
        aspect = W / H
        fov = view.get("fov")
        if fov:
            dist = view.get("distance") or (he / math.tan(math.radians(fov) / 2) * 1.05 + span / 2)
            mv = _look(d, u, r, target, dist)
            proj = _persp(fov, aspect, max(dist - span * 2, dist * 0.02), dist + span * 2)
            ortho = False
        else:
            dist = span * 3
            mv = _look(d, u, r, target, dist)
            proj = _ortho(he * aspect, he, 0.01 * span, dist + span * 3)
            ortho = True
        rgba, nd, ids = scene.draw(proj @ mv, mv, (W, H), wire=False, flat=False, color_mode=0, ortho=ortho, ss=1)
        return rgba[..., 3] > 0, Image.fromarray(rgba[..., :3])

    def camera(self, cam):
        scene = self.scene
        span = float(np.linalg.norm(scene.hi - scene.lo)) + 1e-9
        corners = np.array([[x, y, z] for x in (scene.lo[0], scene.hi[0]) for y in (scene.lo[1], scene.hi[1])
                            for z in (scene.lo[2], scene.hi[2])])
        depth = (corners - cam.position) @ cam.forward
        near = max(float(depth.min()) * 0.5, span * 1e-4, 1e-4)
        P, mv = cam.gl_matrices(near, float(depth.max()) + span)
        rgba, nd, ids = scene.draw(P @ mv, mv, (cam.width, cam.height), wire=False, flat=False, color_mode=0,
                                   ortho=False, ss=1)
        return rgba[..., 3] > 0, Image.fromarray(rgba[..., :3])


def _render_mask(obj, view: dict, size: tuple[int, int]):
    R = _MaskRenderer(obj)
    try:
        return R.view(view, size)
    finally:
        R.release()


def _fill(m):
    from scipy import ndimage
    return ndimage.binary_fill_holes(m)


def _iou(a, b) -> float:
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def _ref_masks(ref, crop, mode, threshold, ref_mask, exclude, include, close_gaps):
    if isinstance(ref_mask, dict) or (isinstance(ref_mask, (list, tuple)) and len(ref_mask)
                                      and not isinstance(ref_mask, np.ndarray)):
        inc = ref_mask.get("include") if isinstance(ref_mask, dict) else ref_mask
        exc = list(ref_mask.get("exclude") or []) if isinstance(ref_mask, dict) else []
        m = polygon_mask(ref, inc, exclude=exc + list(exclude or []) or None, crop=crop)
        return _fill(m), m
    if ref_mask is not None:
        m = ref_mask if isinstance(ref_mask, np.ndarray) else silhouette_mask(ref_mask, crop=crop, warn=False)
        m = np.asarray(m, bool).copy()
        off = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
        if exclude:                                   # exclude=/include= apply to your own mask too
            m &= ~_region_mask(m.shape, exclude, off)
        if include:
            m &= _region_mask(m.shape, include, off)
        return _fill(m), m
    filled = silhouette_mask(ref, crop=crop, threshold=threshold, mode=mode, exclude=exclude, include=include,
                             close_gaps=close_gaps, fill_holes=True)
    open_ = silhouette_mask(ref, crop=crop, threshold=threshold, mode=mode, exclude=exclude, include=include,
                            close_gaps=close_gaps, fill_holes=False, largest=False, warn=False) & filled
    return filled, open_


def _place(m_mask, ref_shape, rb, align):
    """Scale the model mask's bbox onto the reference bbox -> (canvas mask, (x0, y0, w, h), scale)."""
    my, mx = np.nonzero(m_mask)
    mb = (mx.min(), my.min(), mx.max() + 1, my.max() + 1)
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    rw, rh = rb[2] - rb[0], rb[3] - rb[1]
    if align == "width":
        sx = sy = rw / mw
    elif align == "bbox":
        sx, sy = rw / mw, rh / mh
    else:
        sx = sy = rh / mh
    nw, nh = max(1, int(round(mw * sx))), max(1, int(round(mh * sy)))
    crop_m = Image.fromarray((m_mask[mb[1]:mb[3], mb[0]:mb[2]] * 255).astype(np.uint8)).resize((nw, nh), Image.NEAREST)
    cx, cy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
    x0 = int(round(cx - nw / 2))
    y0 = rb[1] if align in ("height", "bbox") else int(round(cy - nh / 2))
    canvas = np.zeros(ref_shape, bool)
    mm = np.asarray(crop_m) > 127
    xa, xb = max(0, x0), min(ref_shape[1], x0 + nw)
    ya, yb = max(0, y0), min(ref_shape[0], y0 + nh)
    if xb > xa and yb > ya:
        canvas[ya:yb, xa:xb] = mm[ya - y0:yb - y0, xa - x0:xb - x0]
    return canvas, (x0, y0, nw, nh), mb


def match_view(obj, ref, *, view: dict | None = None, camera=None, crop=None, mode: str = "auto",
               threshold: float | None = None, ref_mask=None, exclude=None, include=None, close_gaps=None,
               align: str = "height", out=None, size: int = 512, ignore=None) -> MatchResult:
    """Compare a model with a reference image.

    camera= (a Camera from solve_camera): pixel-exact — the model is rendered through the photo's own camera, no
    fitting; the honest number for photos. view= {azimuth, elevation, fov, roll, distance}: the model silhouette
    is scaled onto the reference bbox (align='height' default, 'width' when the top/bottom is cut off by the
    frame, 'bbox' to also fit the aspect). Reports outline IoU (holes filled on BOTH sides) and holes IoU (gaps
    kept on both sides), aspect error, width error by height (in %, middle 80% of the height), and writes
    [reference | model | overlay | reference mask] to `out`. Clean the reference: crop=, exclude= rulers/stands/
    labels (full-image px), mode='dark' for drawings, close_gaps= for sketches, or ref_mask= your own mask.
    ignore= rects/polygons (full-image px) or a bool mask: OCCLUDERS in front of the subject (trees, people, a gate,
    a railing) — those pixels are left out of BOTH masks, so the model is not penalised where the photo cannot show
    it (exclude= only removes things from the reference)."""
    ref_f, ref_o = _ref_masks(ref, crop, mode, threshold, ref_mask, exclude, include, close_gaps)
    ref_img = _load(ref, crop).convert("RGB") if not isinstance(ref, np.ndarray) or ref.dtype != bool else \
        Image.fromarray(np.where(ref_f[..., None], 60, 245).astype(np.uint8).repeat(3, -1))
    if ref_img.size != (ref_f.shape[1], ref_f.shape[0]):
        ref_img = ref_img.resize((ref_f.shape[1], ref_f.shape[0]))
    ys, xs = np.nonzero(ref_f)
    if not len(xs):
        raise GeomError("match_view: no subject found in the reference", "pass crop=, exclude=, mode='dark' or ref_mask=")
    rb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    rw, rh = rb[2] - rb[0], rb[3] - rb[1]
    R = _MaskRenderer(obj)
    try:
        if camera is not None:
            cam = camera.cropped(crop) if crop is not None else camera
            if (cam.width, cam.height) != (ref_f.shape[1], ref_f.shape[0]):
                raise GeomError(f"camera image size {cam.width}x{cam.height} != reference {ref_f.shape[1]}x{ref_f.shape[0]}",
                                "solve the camera on the same (full) image; pass the same crop= here")
            m_open, m_img = R.camera(cam)
            canvas_o, canvas_f = m_open, _fill(m_open)
            placed_rgb = np.asarray(m_img).copy()
            placed_rgb[~m_open] = (245, 245, 247)
            panel_model = Image.fromarray(placed_rgb)
            my, mx = np.nonzero(canvas_f)
            mw, mh = (np.ptp(mx) + 1, np.ptp(my) + 1) if len(mx) else (1, 1)
        else:
            view = dict(view or {})
            m_open, m_img = R.view(view, (size * 2, size * 2))
            if not m_open.any():
                raise GeomError("match_view: model rendered empty")
            canvas_f, (x0, y0, nw, nh), mb = _place(_fill(m_open), ref_f.shape, rb, align)
            # open mask with the same transform as the filled one
            crop_o = Image.fromarray((m_open[mb[1]:mb[3], mb[0]:mb[2]] * 255).astype(np.uint8)).resize((nw, nh), Image.NEAREST)
            canvas_o = np.zeros(ref_f.shape, bool)
            xa, xb = max(0, x0), min(ref_f.shape[1], x0 + nw)
            ya, yb = max(0, y0), min(ref_f.shape[0], y0 + nh)
            if xb > xa and yb > ya:
                canvas_o[ya:yb, xa:xb] = (np.asarray(crop_o) > 127)[ya - y0:yb - y0, xa - x0:xb - x0]
            m_rgb = np.asarray(m_img).copy()
            m_rgb[~m_open] = (245, 245, 247)
            model_rgb = Image.fromarray(m_rgb).crop(mb).resize((nw, nh), Image.LANCZOS)
            panel_model = Image.new("RGB", ref_img.size, (245, 245, 247))
            panel_model.paste(model_rgb, (x0, y0))
            mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    finally:
        R.release()
    ig = None
    if ignore is not None:
        off = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
        ig = np.asarray(ignore, bool) if isinstance(ignore, np.ndarray) else _region_mask(ref_f.shape, ignore, off)
        if ig.shape != ref_f.shape:
            raise GeomError(f"match_view: ignore mask {ig.shape[::-1]} != reference {ref_f.shape[::-1]}", "same crop=")
        iou = _iou(canvas_f & ~ig, ref_f & ~ig)
        iou_h = _iou(canvas_o & ~ig, ref_o & ~ig)
    else:
        iou = _iou(canvas_f, ref_f)
        iou_h = _iou(canvas_o, ref_o)
    # ---- sheet
    from scipy import ndimage
    W, H = ref_img.size
    edge_m = canvas_f & ~ndimage.binary_erosion(canvas_f, iterations=2)
    edge_r = ref_f & ~ndimage.binary_erosion(ref_f, iterations=2)
    ov = (np.asarray(ref_img) * 0.6 + 255 * 0.4).astype(np.uint8)
    if ig is not None:
        ov[ig] = (ov[ig] * 0.45 + np.array([255, 200, 0]) * 0.25).astype(np.uint8)     # ignored occluders: dim amber
    ov[edge_m] = (230, 20, 60)
    ov[edge_r] = (0, 170, 220)
    pm = np.asarray(panel_model).copy()
    pm[edge_r] = (0, 170, 220)
    rm = np.full((H, W, 3), 250, np.uint8)
    rm[ref_f] = (190, 190, 200)
    rm[ref_o] = (110, 110, 125)
    rm[edge_m] = (230, 20, 60)
    sheet = Image.new("RGB", (W * 4 + 30, H + 30), (255, 255, 255))
    for i, panel in enumerate((ref_img, Image.fromarray(pm), Image.fromarray(ov), Image.fromarray(rm))):
        sheet.paste(panel, (i * (W + 10), 30))
    from .render import _font
    what = "camera" if camera is not None else f"view {view}"
    ImageDraw.Draw(sheet).text((4, 6), f"reference | model ({what}) | overlay: model red, reference cyan | reference "
                               f"mask (dark = holes kept) — outline IoU {iou:.3f}, holes IoU {iou_h:.3f}",
                               fill=(0, 0, 0), font=_font(14))
    if sheet.width > 2400:
        k = 2400 / sheet.width
        sheet = sheet.resize((2400, int(sheet.height * k)), Image.LANCZOS)
    pth = None
    if out is not None:
        pth = Path(out)
        pth.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(pth)
    # ---- width error by height (middle 80%, skip slivers)
    notes = []
    rows = np.linspace(rb[1] + 0.1 * rh, rb[3] - 0.1 * rh, 8).astype(int)
    maxw = max(rw, 1)
    diffs = []
    for r in rows:
        a = np.nonzero(ref_f[r])[0]
        b = np.nonzero(canvas_f[r])[0]
        if len(a) and len(b) and (a.max() - a.min()) > 0.03 * maxw:
            diffs.append(((b.max() - b.min()) / max(a.max() - a.min(), 1) - 1) * 100)
        else:
            diffs.append(float("nan"))
    notes.append("width error by height (bottom->top %): " + " ".join(
        "--" if not np.isfinite(d) else f"{d:+.0f}" for d in diffs[::-1]))
    fr = ref_f.sum() / max(rw * rh, 1)
    if ref_o.sum() < 0.85 * ref_f.sum():
        notes.append(f"reference has see-through gaps ({(1 - ref_o.sum() / ref_f.sum()) * 100:.0f}% of the outline) "
                     "-> compare holes IoU too")
    if fr < 0.12:
        notes.append("reference mask is mostly strokes — clean it (mode='dark', close_gaps=, exclude=) or pass ref_mask=")
    return MatchResult(iou, rw / rh, mw / mh, pth, "; ".join(notes), iou_h, None if camera is not None else view,
                       camera)


def fit_view(obj, ref, *, crop=None, mode: str = "auto", threshold: float | None = None, ref_mask=None,
             exclude=None, include=None, close_gaps=None, azimuth=(-180, 180), elevation=(-15, 60),
             fov=(None, 25, 45, 70), roll: float = 0.0, align: str = "height", holes: bool = False, out=None):
    """Search azimuth/elevation/fov (and fine roll) for the view whose silhouette best matches the reference.
    Returns (view dict, MatchResult). holes=True optimises the holes IoU (open frames). The look-at camera
    cannot express off-centre crops; for exact matches solve_camera() from clicked points instead."""
    ref_f, ref_o = _ref_masks(ref, crop, mode, threshold, ref_mask, exclude, include, close_gaps)
    target = ref_o if holes else ref_f
    ys, xs = np.nonzero(target)
    rb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    # work at reduced resolution
    k = min(1.0, 260 / max(ref_f.shape))
    small = np.asarray(Image.fromarray((target * 255).astype(np.uint8)).resize(
        (max(1, int(ref_f.shape[1] * k)), max(1, int(ref_f.shape[0] * k))), Image.NEAREST)) > 127
    ys2, xs2 = np.nonzero(small)
    rb2 = (xs2.min(), ys2.min(), xs2.max() + 1, ys2.max() + 1)
    R = _MaskRenderer(obj)
    cache = {}

    def score(az, el, fv, rl):
        key = (round(az, 2), round(el, 2), fv, round(rl, 2))
        if key not in cache:
            m, _ = R.view({"azimuth": az, "elevation": el, "fov": fv, "roll": rl}, (192, 192))
            if not m.any():
                cache[key] = 0.0
            else:
                mm = m if holes else _fill(m)
                canvas, _, _ = _place(mm, small.shape, rb2, align)
                cache[key] = _iou(canvas, small)
        return cache[key]
    try:
        cands = []
        for fv in fov:
            for az in np.arange(azimuth[0], azimuth[1], 15.0):
                for el in np.arange(elevation[0], elevation[1] + 1e-9, 10.0):
                    cands.append((score(az, el, fv, roll), az, el, fv, roll))
        cands.sort(key=lambda c: -c[0])
        best = None
        for c in cands[:4]:
            sc, az, el, fv, rl = c
            step = 7.5
            while step >= 0.5:
                improved = True
                while improved:
                    improved = False
                    for daz, delv, drl in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, step / 2),
                                          (0, 0, -step / 2)):
                        s2 = score(az + daz, el + delv, fv, rl + drl)
                        if s2 > sc + 1e-4:
                            sc, az, el, rl = s2, az + daz, el + delv, rl + drl
                            improved = True
                step /= 2
            if fv is not None:
                for dfv in (-10, -5, 5, 10):
                    f2 = max(5.0, fv + dfv)
                    s2 = score(az, el, f2, rl)
                    if s2 > sc + 1e-4:
                        sc, fv = s2, f2
            if best is None or sc > best[0]:
                best = (sc, az, el, fv, rl)
    finally:
        R.release()
    _, az, el, fv, rl = best
    view = {"azimuth": round(float(az), 2), "elevation": round(float(el), 2), "fov": fv, "roll": round(float(rl), 2)}
    res = match_view(obj, ref, view=view, crop=crop, mode=mode, threshold=threshold, ref_mask=ref_mask, exclude=exclude,
                     include=include, close_gaps=close_gaps, align=align, out=out)
    return view, res
