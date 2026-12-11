"""Critique support: a review sheet (images a critic can judge) + 'naivety' metrics that flag schematic,
too-perfect, copy-pasted results. The loop protocol is in `ag3nd guide critique`.

    sheet = critique_sheet(model, "build/tree/critique.png")
    print(naturalness(model))             # flags: perfect symmetry, boxy/axis-aligned, copy-paste instances, ...
    ag3nd critique tree --brief "stylized oak, game asset, 5 m"   (writes critique.png + critique.md)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ._util import GeomError, fmt
from .group import Group
from .mesh import Mesh
from .solid import Solid


def _area_stats(obj):
    from .surfq import soup
    S = soup(obj)
    n = S.fn
    a = S.area
    tot = float(a.sum()) or 1.0
    axis = np.max(np.abs(n), axis=1) > math.cos(math.radians(2))
    up = n[:, 2] > 0.7
    return {"axis_aligned_area": float(a[axis].sum() / tot), "upward_area": float(a[up].sum() / tot),
            "tris": int(len(S.t))}


def _symmetry(s: Solid, axis: int) -> float:
    c = s.bbox.center
    nrm = np.zeros(3)
    nrm[axis] = 1
    m = s.mirror(nrm, c)
    inter = (s.m ^ m.m).volume()
    uni = (s.m + m.m).volume()
    return float(inter / uni) if uni > 0 else 1.0


def _families(g: Group):
    """Group leaves that are the same geometry (shared mesh, or same tri count + base size) — copy-paste detection."""
    fams = {}
    for path, o, M in g.flatten():
        base = o._inst[0] if getattr(o, "_inst", None) else o
        T = M @ (o._inst[1] if getattr(o, "_inst", None) else np.eye(4))
        key = (base.num_tris, tuple(np.round(base.bbox.size, 5)))
        fams.setdefault(key, {"name": path.split("/")[-1], "mats": []})["mats"].append(T)
    return fams


def naturalness(obj, *, organic: bool | None = None, clean: bool = False) -> dict:
    """Metrics + human-readable flags for 'too perfect / too schematic / too regular' results.
    organic=True tightens symmetry and axis-alignment expectations (creatures, plants, rocks, terrain).
    clean=True (CAD, products, machines): identical fasteners/needles/bearings and grid layouts are correct —
    only the metrics are reported, no imperfection flags."""
    from . import rand
    rep: dict = {"flags": []}
    flags = rep["flags"]
    st = _area_stats(obj)
    rep.update(st)
    from ._modules import is_enabled
    if not clean and st["axis_aligned_area"] > (0.35 if organic else 0.85):
        tools = "irregular(), lattice, scale ramps" if (is_enabled("damage") or is_enabled("stylized")) else \
            "lattice, taper, scale ramps"
        flags.append(f"{st['axis_aligned_area'] * 100:.0f}% of the surface faces exactly ±X/±Y/±Z — reads boxy/"
                     f"schematic; tilt, taper, bevel or warp the big planes ({tools})")
    solids = []
    if isinstance(obj, Solid):
        solids = [("model", obj)]
    elif isinstance(obj, Group):
        solids = [(p, o) for p, o in obj.leaves() if isinstance(o, Solid)]
    big = sorted(solids, key=lambda x: -x[1].volume)[:3]
    syms = {}
    for nm, s in big:
        if s.num_tris > 150_000:
            continue
        sx = _symmetry(s, 0)
        sy = _symmetry(s, 1)
        syms[nm] = (round(sx, 4), round(sy, 4))
        if organic and max(sx, sy) > 0.995:
            flags.append(f"{nm}: mirror-perfect (IoU {max(sx, sy):.4f}) — natural/organic forms are slightly "
                         "asymmetric (0.93-0.99): offset, tilt or noise one side")
    rep["symmetry_xy"] = syms
    if isinstance(obj, Group):
        fams = _families(obj)
        rows = []
        for fid, f in fams.items():
            ms = [m for m in f["mats"] if np.all(np.isfinite(m))]
            if len(ms) < 4:
                continue
            P = np.array([m[:3, 3] for m in ms])
            sc = np.array([abs(np.linalg.det(m[:3, :3])) ** (1 / 3) for m in ms])
            yaw = np.degrees(np.arctan2([m[1, 0] for m in ms], [m[0, 0] for m in ms]))
            reg = rand.regularity(P)
            cv = float(sc.std() / max(sc.mean(), 1e-12))
            row = {"family": f["name"], "count": len(ms), "scale_cv": round(cv, 3),
                   "yaw_spread_deg": round(float(np.std(yaw)), 1), "R": reg.get("R"), "layout": reg.get("verdict")}
            rows.append(row)
            if clean:
                continue
            if cv < 0.03:
                flags.append(f"{f['name']} x{len(ms)}: identical scale (cv {cv:.3f}) — vary size (lognormal ~0.1-0.25) "
                             "or use several variants")
            if np.std(yaw) < 2 and len(ms) >= 6:
                flags.append(f"{f['name']} x{len(ms)}: all instances face the same way — add yaw/tilt variation")
            if reg.get("R") and reg["R"] > 0.92 and reg["R"] < 1.2 and organic and len(ms) >= 15:
                flags.append(f"{f['name']} x{len(ms)}: spread like uniform random (Clark-Evans R={reg['R']}) — natural "
                             "things clump: scatter(process='cluster') or a density field")
            if reg.get("R") and reg["R"] > 1.6 and len(ms) >= 15:
                flags.append(f"{f['name']} x{len(ms)}: grid-like layout (R={reg['R']}) — fine for built patterns, "
                             "otherwise jitter it" + (" (jitter_transforms)" if is_enabled("damage") else "")
                             + " or use a natural process")
        rep["instance_families"] = rows
        n_unique = len(fams)
        mats = obj.materials
        rep["materials"] = len(mats)
    else:
        rep["materials"] = len(obj.materials)
    if rep["materials"] <= 1 and organic and is_enabled("paint"):
        flags.append("a single flat material — natural surfaces need colour breakup (paint() regions, tinted variants "
                     "via rand.vary_material, darker crevices / lighter exposed tops)")
    return rep


def _silhouette(obj, view, size):
    from .imageref import _render_mask
    mask, _ = _render_mask(obj, view, (size, size))
    img = np.full(mask.shape + (3,), 255, np.uint8)
    img[mask] = (25, 25, 30)
    return Image.fromarray(img)


def detail_spots(obj, n: int = 3) -> list[tuple[np.ndarray, float]]:
    """Up to n (centre, radius) spots where small detail concentrates (dense small triangles), well separated —
    the places a critic zooms into."""
    from .surfq import soup
    S = soup(obj)
    size = float(np.linalg.norm(S.v.max(0) - S.v.min(0))) or 1.0
    cell = size / 10
    multi = len(np.unique(S.part)) > 1
    small = np.ones(len(S.area), bool) if multi else S.area < np.percentile(S.area, 60)
    if small.sum() < 10:
        return []
    keys = np.floor(S.cent[small] / cell).astype(np.int64)
    uk, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    parts = S.part[small]
    nparts = np.array([len(np.unique(parts[inv == k])) for k in range(len(uk))])
    score = nparts * np.log1p(cnt)          # many small parts together beat one dense fillet
    order = np.argsort(-score)
    spots = []
    for k in order:
        c = S.cent[small][inv == k].mean(0)
        if all(np.linalg.norm(c - q) > size * 0.22 for q, _ in spots):
            spots.append((c, size * 0.09))
        if len(spots) >= n:
            break
    return spots


def _part_shade(o):
    """The normal split angle a part renders with (0 = flat shaded on purpose)."""
    from ._util import config
    sh = getattr(o, "shade", None)
    if sh is None and getattr(o, "_inst", None) is not None:
        sh = getattr(o._inst[0], "shade", None)
    return config.sharp_angle if sh is None else float(sh)


def _world_meshes(obj, top: int | None = None, shades: bool = False):
    """[(name, welded world-space Mesh)] of the parts, largest surface first (shades=True: + the part's angle)."""
    from .group import Group
    from .mesh import Mesh
    items = obj.leaves() if isinstance(obj, Group) else [(getattr(obj, "name", None) or "model", obj)]
    out = []
    for nm, o in items:
        try:
            m = o if isinstance(o, Mesh) else o.to_mesh(180.0)
            m = m.weld(1e-9)
        except Exception:
            continue
        if len(m.tris) == 0 or len(m.tris) > 400_000:
            continue
        P = m.verts[m.tris]
        out.append((nm, m, float(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2),
                    _part_shade(o)))
    out.sort(key=lambda x: -x[2])
    out = out[:top] if top else out
    return [(nm, m, sh) for nm, m, _, sh in out] if shades else [(nm, m) for nm, m, _, _ in out]


def _normal_noise(m):
    """Per-vertex angle (deg) between the vertex normal and its ~2-edge smoothed normal field; creases excluded.
    Returns (angles, valid mask, vertex areas, adjacency)."""
    from scipy.sparse import coo_matrix
    v, t = m.verts, m.tris
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    fa = np.linalg.norm(fn, axis=1) / 2
    fnn = fn / np.maximum(2 * fa[:, None], 1e-30)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    area = np.bincount(t.ravel(), weights=np.repeat(fa / 3, 3), minlength=len(v))
    dev = np.zeros(len(v))
    for k in range(3):
        np.maximum.at(dev, t[:, k], 1 - (fnn * vn[t[:, k]]).sum(1))
    sharp = dev > 1 - np.cos(np.radians(35))
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    ee = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(len(v), len(v))).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)), 1)
    near_sharp = sharp | (A @ sharp.astype(float) > 0)
    ns = vn * (area * ~sharp)[:, None]
    for _ in range(4):
        ns = 0.5 * ns + 0.5 * (A @ ns) / deg
    ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-30)
    ang = np.degrees(np.arccos(np.clip((vn * ns).sum(1), -1, 1)))
    return ang, ~near_sharp, area, A


def _bend(m, A):
    """Mean angle (deg) between a vertex normal and its neighbours' normals: how much the surface turns per edge."""
    v, t = m.verts, m.tris
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    C = A.tocoo()
    d = np.degrees(np.arccos(np.clip((vn[C.row] * vn[C.col]).sum(1), -1, 1)))
    return np.bincount(C.row, weights=d, minlength=len(v)) / np.maximum(np.bincount(C.row, minlength=len(v)), 1)


def _shading_samples(obj, n, seed):
    """n area-weighted surface points with the normals the renderer shades with (creases split at 35 deg)."""
    items = obj.leaves() if isinstance(obj, Group) else [("", obj)]
    V, T, N, off = [], [], [], 0
    for _, o in items:
        m = o.to_mesh() if isinstance(o, Solid) else o
        if not len(m.tris):
            continue
        V.append(m.verts)
        T.append(m.tris + off)
        N.append(m.normals if m.normals is not None else m.vertex_normals())
        off += len(m.verts)
    if not V:
        raise GeomError("surface_fidelity on empty geometry")
    V, T, N = np.vstack(V), np.vstack(T), np.vstack(N)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    area = np.linalg.norm(fn, axis=1) / 2
    rng = np.random.default_rng(seed)
    t = rng.choice(len(T), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    tv = T[t]
    P = (1 - u - v)[:, None] * V[tv[:, 0]] + u[:, None] * V[tv[:, 1]] + v[:, None] * V[tv[:, 2]]
    nn = (1 - u - v)[:, None] * N[tv[:, 0]] + u[:, None] * N[tv[:, 1]] + v[:, None] * N[tv[:, 2]]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
    fa = fn[t] / np.maximum(np.linalg.norm(fn[t], axis=1, keepdims=True), 1e-30)
    nn[(nn * fa).sum(1) < 0] *= -1
    return P, nn


def surface_fidelity(obj, source, *, n: int = 20000, region=None, seed: int = 0) -> dict:
    """How well `obj` (the reduced / remeshed / decimated version) keeps the form of `source` (the dense sculpt, the
    fine SDF mesh): the density-independent check surface_noise() cannot give. Samples both surfaces (area-weighted)
    and returns:
      normal_rms / normal_p95  angle (deg) between obj's SHADING normals and the source surface: faceting, lost
                               creases, smeared lips — lower is closer to the sculpt;
      flipped                  share of obj's surface whose normals point > 90 deg away (folded or collapsed thin
                               parts: blades, fins, ears thinner than the triangles);
      dist_mean / dist_p95 / dist_max   (m) both ways (obj -> source and source -> obj: lost detail shows up here),
      dist_rel                 dist_p95 / source size.
    region= a mask (masks.falloff(face, r), ...) restricts it to an area, e.g. compare a uniform vs a density= remesh
    remesh on the face. Same source, different candidates: lower normal_rms = better."""
    from .masks import as_field
    from .surfq import closest_point
    pts, nrm = _shading_samples(obj, n, seed)
    cp = closest_point(source, pts)
    ps, ns = _shading_samples(source, n, seed + 1)
    back = closest_point(obj, ps)
    wa = np.ones(len(pts))
    wb = np.ones(len(ps))
    if region is not None:
        f = as_field(region)
        wa = np.clip(np.asarray(f(pts, nrm), float).reshape(-1), 0, 1)
        wb = np.clip(np.asarray(f(ps, ns), float).reshape(-1), 0, 1)
        if wa.sum() <= 0:
            raise GeomError("surface_fidelity: the region mask is 0 everywhere on obj")
    cosv = np.clip((nrm * cp["normal"]).sum(1), -1, 1)
    ang = np.degrees(np.arccos(cosv))
    d = np.concatenate([cp["dist"], back["dist"]])
    wd = np.concatenate([wa, wb])
    sel = wd > 0.05

    def wpct(x, w, q):
        o = np.argsort(x)
        c = np.cumsum(w[o])
        return float(x[o][min(np.searchsorted(c, q * c[-1]), len(x) - 1)])
    size = float(np.linalg.norm(source.bbox.size)) if hasattr(source, "bbox") else 1.0
    return {"normal_rms": float(np.sqrt((wa * ang ** 2).sum() / wa.sum())),
            "normal_p95": wpct(ang, wa, 0.95),
            "flipped": float((wa * (cosv < 0)).sum() / wa.sum()),
            "dist_mean": float((wd * d).sum() / wd.sum()),
            "dist_p95": wpct(d[sel], wd[sel], 0.95),
            "dist_max": float(d[sel].max()),
            "dist_rel": wpct(d[sel], wd[sel], 0.95) / max(size, 1e-12)}


def surface_noise(obj, *, top: int = 8) -> list[dict]:
    """Shading noise of the largest parts: the angle between each vertex normal and its smoothed neighbourhood
    (~2 edges; creases excluded) — lumps, waviness and crumpled patches that smooth shading shows as 'melted clay'.
    Per part: rms / p99 (deg) and up to 3 hotspots (centre, radius, worst deg, `bend` = how much the surface turns per
    edge there, `kind`):
      'lumps'  — noisy normals on a SMOOTH surface (bend < 8 deg/edge): unintended bumps, SDF waviness, crumples.
                 Fix: remesh(part, edge=...) then relax(part, 20, weight=masks.falloff(centre, radius)).
      'detail' — high-curvature forms only a few triangles wide (eye sockets, knuckles, thin bones, chipped facets):
                 expected faceting at this mesh density; add triangles there only if close-ups show it.
    Compare numbers before/after an edit on the same part; across parts they depend on resolution and detail —
    judge in the clay tile. Flat-shaded parts (shade_flat) are skipped: their facets are intended."""
    from scipy.sparse.csgraph import connected_components
    rows = []
    for nm, m, sh in _world_meshes(obj, top, shades=True):
        if sh <= 1.0:
            continue                      # flat-shaded on purpose (low poly): faceting is the design
        ang, ok, area, A = _normal_noise(m)
        if not ok.any():
            continue
        bend = _bend(m, A)
        rms = float(np.sqrt((area[ok] * ang[ok] ** 2).sum() / max(area[ok].sum(), 1e-30)))
        p99 = float(np.percentile(ang[ok], 99))
        hot = ok & (ang > max(3.0, 2.0 * rms))
        spots = []
        if hot.sum() >= 3:
            sub = A[hot][:, hot]
            n, lab = connected_components(sub, directed=False)
            idx = np.nonzero(hot)[0]
            clusters = sorted(((float(area[idx[lab == k]].sum()), k) for k in range(n)), reverse=True)[:3]
            for _, k in clusters:
                vi = idx[lab == k]
                if len(vi) < 3:
                    continue
                c = (m.verts[vi] * area[vi, None]).sum(0) / max(area[vi].sum(), 1e-30)
                b = float(np.median(bend[vi]))
                spots.append({"center": c.round(4).tolist(),
                              "radius": float(np.linalg.norm(m.verts[vi] - c, axis=1).max()),
                              "max_deg": float(ang[vi].max()), "bend": b, "kind": "lumps" if b < 8.0 else "detail"})
        rows.append({"part": nm, "rms": rms, "p99": p99, "bend": float(np.median(bend[ok])), "hotspots": spots})
    return rows


def _clay_and_noise(obj, top: int = 24):
    """(clay Group, noise-map Group): world-space copies in one clay material; the second tinted red where the
    shading is noisy."""
    from .group import Group
    from .material import material
    from .mesh import Mesh
    clay = material("__clay__", color=(0.74, 0.70, 0.66), roughness=0.35)
    g1, g2 = Group("clay"), Group("noise")
    for i, (nm, m, sh) in enumerate(_world_meshes(obj, top, shades=True)):
        ang, ok, _, _ = _normal_noise(m)
        w = np.clip((ang - 1.0) / 4.0, 0, 1) * ok * (sh > 1.0)
        tint = np.column_stack([np.tile([0.85, 0.1, 0.1], (len(w), 1)), w])
        a = Mesh(m.verts, m.tris, material=clay, name=nm)
        a.shade = 70.0 if sh > 1.0 else 0.0      # flat-shaded parts stay faceted in the clay tile
        b = Mesh(m.verts, m.tris, material=clay, tint=tint, name=nm)
        b.shade = a.shade
        g1.add(f"p{i}", a)
        g2.add(f"p{i}", b)
    return g1, g2


def critique_sheet(obj, path=None, *, size: int = 448, title: str | None = None) -> Image.Image:
    """Review sheet for a critic. Row 1: hero 3/4, low angle, back 3/4, top. Row 2: underside (bellies, chassis,
    what sits on the ground), wireframe of the hero view (slivers, fans, wasted density), a tiny greyscale
    'game distance' render (value separation: do materials read apart?), and flat front/side silhouettes."""
    from .anim import rest_visible
    from .render import _font, render
    obj = rest_visible(obj)
    hero_v = {"azimuth": 35, "elevation": 18, "fov": 30}
    row1 = render(obj, views=[hero_v, {"azimuth": -40, "elevation": 5, "fov": 30},
                              {"azimuth": 150, "elevation": 25, "fov": 30}, "top"], size=size, legend=False)
    under = render(obj, views=[{"azimuth": 25, "elevation": -35, "fov": 30}], size=size, legend=False)
    wire = render(obj, views=[hero_v], size=size, legend=False, wire=True, title="")
    tiny = render(obj, views=[hero_v], size=max(96, size // 4), legend=False, edges=False, grid=False, title="")
    tiny = tiny.convert("L").resize((size, size), Image.NEAREST).convert("RGB")
    sil = [_silhouette(obj, {"azimuth": 0, "elevation": 0}, size), _silhouette(obj, {"azimuth": 90, "elevation": 0}, size)]
    clay_im = noise_im = None
    try:
        g_clay, g_noise = _clay_and_noise(obj)
        if g_clay.children:
            clay_im = render(g_clay, views=[hero_v, {"azimuth": -40, "elevation": 5, "fov": 30}], size=size,
                             legend=False, edges=False, title="")
            noise_im = render(g_noise, views=[hero_v], size=size, legend=False, edges=False, title="")
    except Exception:
        clay_im = noise_im = None
    zooms = []
    try:
        for c, r in detail_spots(obj, 3):
            zooms.append(render(obj, views=[{"azimuth": 35, "elevation": 22, "fov": 30}], size=size, legend=False,
                                focus=tuple(float(x) for x in c), radius=r, title=""))
    except Exception:
        zooms = []
    half = size // 2
    W = max(row1.width, size * 3 + half + 40)
    H = row1.height + size + 40 + ((size + 30) if zooms else 0) + ((size + 30) if clay_im is not None else 0)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    sheet.paste(row1, (0, 0))
    y0 = row1.height + 30
    dr = ImageDraw.Draw(sheet)
    f = _font(14)
    for i, (im, lab) in enumerate(((under, "underside"), (wire, "wireframe (hero)"),
                                   (tiny, "value at game distance (greyscale, tiny)"))):
        x = i * (size + 10)
        sheet.paste(im.resize((size, size)) if im.size != (size, size) else im, (x, y0))
        dr.text((x + 4, y0 - 20), lab, fill=(20, 20, 20), font=f)
    xs = 3 * (size + 10)
    for k, s_ in enumerate(sil):
        sheet.paste(s_.resize((half, half)), (xs, y0 + k * (half + 4)))
    dr.text((xs + 4, y0 - 20), "silhouettes front / side", fill=(20, 20, 20), font=f)
    y1 = y0 + size + 30
    if clay_im is not None:
        sheet.paste(clay_im, (0, y1))
        dr.text((4, y1 - 20), "clay (form only: lumps, dents, faceting, flat planes)", fill=(20, 20, 20), font=f)
        xn = clay_im.width + 10
        sheet.paste(noise_im.resize((size, size)) if noise_im.size != (size, size) else noise_im, (xn, y1))
        dr.text((xn + 4, y1 - 20), "surface noise (red = lumpy shading)", fill=(20, 20, 20), font=f)
        y1 += size + 30
    if zooms:
        for i, z in enumerate(zooms):
            sheet.paste(z.resize((size, size)) if z.size != (size, size) else z, (i * (size + 10), y1))
        dr.text((4, y1 - 20), "close-ups: where small detail concentrates (judge it at this scale)", fill=(20, 20, 20), font=f)
    dr.text((4, H - 18), title or "critique sheet", fill=(20, 20, 20), font=f)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
    return sheet


CHECKLIST = """Critique checklist (answer each with a concrete observation, then list the TOP 3 fixes):
1. Silhouette: readable from the front/side silhouettes? distinctive, or a generic blob/box?
2. Proportions & scale cues: do parts relate believably (thickness of walls/legs/branches, door/handle sizes)?
3. Detail hierarchy: big shapes -> medium forms -> small details? or uniform detail everywhere / none at all?
4. Imperfection: anything perfectly straight, symmetric, evenly spaced, or identical that should not be?
5. Wear & story: where would this be touched, hit, weathered, dirty? is damage there (not spread evenly)?
6. Variation: repeated elements varied in size/rotation/tint? scatter clumped naturally (not uniform noise)?
7. Materials: enough colour/roughness breakup? exposed vs sheltered areas different?
8. Construction logic: do parts connect believably (joints, supports, thickness), nothing floating/intersecting?
9. Style consistency: does every part belong to the same style and level of detail?
10. Density: triangles where the forms need them (curvature, silhouette), none wasted on hidden parts; a triangle
    budget only if the brief sets one?
"""


CLEAN_CHECKLIST = """Clean / mechanical checklist (CAD, products, machines):
A. Function trace: follow the load path, the lubricant/seal path, airflow/cables — does each reach where it must
   and stop where it must? Could it be assembled AND serviced in this order (tool access, fastener reach)?
B. Every part is retained (screws/clips/press fits/keys) and located (shoulders, pilots, dowels).
C. No unbroken edges (chamfer/fillet everything that was machined or moulded; draft on cast/moulded parts).
D. Walls and edge distances: material around holes and threads >= ~1x the hole diameter where it is loaded.
E. Product likeness (named products): ring/button order, proportions, materials vs real references.
F. Surface quality: no shading creases/slivers on smooth surfaces (wireframe tile), crisp ribs and knurls.
"""


STYLIZED_CHECKLIST = """Stylized checklist (round-5 critics scored every first stylized pass 4-5/10 on these):
S1. Hero features: which 2-3 parts are pushed 15-40%? Everything else near true size — uniform 2x thickening of
    every member makes nothing stand out (and clogs open structures).
S2. Hand-made wobble you can SEE from the hero view: hero rings/rims 1-2% out of round, spokes/posts/rafters
    jittered +-2-3 deg and bowed, legs leaning differently; tapers, no ruler-straight or perfectly mirrored parts.
S3. Taut forms, crisp profiles: turned parts as bead-fillet-cove with sharp grooves (not sausages), chunky bevels
    (8-12% of the section) on every member, chamfer + moulding lines instead of pillow rounds; no SDF lumps/facets.
S4. Value structure (greyscale tile): roofs/tops vs walls vs undersides read as distinct bands, like the reference;
    painted light (tint): light tops, cool occlusion in joints/under overhangs, edge highlights on crowns and rims.
S5. Paint is hand-painted, not vinyl: grain/brush breakup, colour designed in clusters (no polka dots or
    chessboards), wear where hands and feet touch, materials matte-satin; no flat fills, no photo micro-noise.
S6. Focal details read from the hero camera: nothing hides them (oversized finials, occluders), motifs and lettering
    big enough (1-1.5x what you think), faces/hands/flyers/doors get the most care.
"""


def _tint_coverage(obj) -> float | None:
    """Fraction of the surface area carrying a painted tint layer (vertex colours)."""
    from .mesh import Mesh
    leaves = [o for _, o in obj.leaves()] if isinstance(obj, Group) else [obj]
    tot = tinted = 0.0
    for o in leaves:
        try:
            m = o.to_mesh() if isinstance(o, Solid) else o if isinstance(o, Mesh) else None
        except Exception:
            m = None
        if m is None or not len(m.tris):
            continue
        P = m.verts[m.tris]
        area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        tot += area.sum()
        if m.tint is not None:
            w = m.tint[:, 3][m.tris].max(1)
            tinted += area[w > 0.02].sum()
    return tinted / tot if tot > 0 else None


def critique_report(obj, *, brief: str | None = None, organic: bool | None = None, clean: bool = False,
                    stylized: bool = False) -> str:
    from ._modules import is_enabled
    from .anim import rest_visible
    obj = rest_visible(obj)
    n = naturalness(obj, organic=organic, clean=clean)
    if stylized and is_enabled("paint"):
        cov = _tint_coverage(obj)
        if cov is not None:
            n["tint_coverage"] = cov
            if cov < 0.5:
                n["flags"].append(f"only {cov * 100:.0f}% of the surface has painted colour (tint): flat fills read as "
                                  "vinyl — paint light tops, cool occlusion and edge highlights (guide stylized)")
        for nm, v in (n.get("symmetry_xy") or {}).items():
            vals = v if isinstance(v, (list, tuple)) else [v]
            if any(isinstance(x, (int, float)) and x >= 0.995 for x in vals):
                n["flags"].append(f"{nm}: perfectly mirror-symmetric ({v}) — no visible hand-made wobble (fine only for "
                                  "a deliberately exact design)")
    lines = ["# Critique", ""]
    if brief:
        lines += [f"**Brief:** {brief}", ""]
    lines += ["## Metrics (automatic)", f"- tris: {n['tris']}", f"- axis-aligned surface: {n['axis_aligned_area'] * 100:.0f}%",
              f"- materials: {n['materials']}"]
    if n.get("symmetry_xy"):
        lines.append(f"- mirror IoU (x, y) of the largest parts: {n['symmetry_xy']}")
    for row in n.get("instance_families", []):
        lines.append(f"- instances {row['family']} x{row['count']}: scale cv {row['scale_cv']}, yaw spread "
                     f"{row['yaw_spread_deg']} deg, layout R={row['R']} ({row['layout']})")
    try:
        noise = surface_noise(obj)
    except Exception:
        noise = []
    if noise:
        lines.append("- surface noise (shading wobble, deg rms/p99 — compare before/after per part; lumps vs detail "
                     "below; judge in the clay tile): " + ", ".join(
            f"{r['part']} {r['rms']:.1f}/{r['p99']:.1f}" for r in noise))
        for r in noise:
            lumps = [h for h in r["hotspots"] if h["kind"] == "lumps"]
            smooth_part = r["bend"] < 6.0
            detail = [h for h in r["hotspots"] if h["kind"] == "detail"]
            if lumps or (smooth_part and r["rms"] > 1.8 and not detail):
                where = "; ".join(f"({', '.join(f'{x:.3g}' for x in h['center'])}) r~{h['radius']:.2g} m "
                                  f"{h['max_deg']:.0f} deg" for h in lumps) or "spread over the part"
                if is_enabled("remesh") and is_enabled("sculpt"):
                    fix = "remesh(part, edge=...) then relax(part, 20, weight=masks.falloff(centre, radius))"
                elif is_enabled("remesh"):
                    fix = "remesh(part, edge=...) for even triangles, then rebuild the bump-free form"
                else:
                    fix = ("rebuild that surface with even topology (a structured sweep/loft or more segments) "
                           "instead of refined boolean caps")
                n["flags"].append(f"{r['part']}: lumps on a smooth surface ({r['rms']:.1f} deg rms) at {where} — "
                                  f"{fix}; see the clay + noise tiles")
            if detail:
                lines.append(f"  - {r['part']}: dense detail at this mesh density (bend {detail[0]['bend']:.0f} deg/edge) "
                             "around " + "; ".join(f"({', '.join(f'{x:.3g}' for x in h['center'])})" for h in detail)
                             + " — expected faceting; add triangles there only if close-ups show it")
    lines += ["", "## Flags"] + ([f"- {f}" for f in n["flags"]] or ["- none"])
    lines += ["", "## " + CHECKLIST]
    if n.get("tint_coverage") is not None:
        lines.insert(lines.index("## Flags") - 1, f"- painted (tint) surface: {n['tint_coverage'] * 100:.0f}%")
    if clean:
        lines += ["", "## " + CLEAN_CHECKLIST]
    if stylized:
        lines += ["", "## " + STYLIZED_CHECKLIST]
    return "\n".join(lines)
