"""Numeric probes for agents: stats, cross-sections as coordinates, rays, gaps/overlaps, contact lint,
and `expect` checks that turn notes into verified facts (recorded on the piece card)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import manifold3d as m3
import numpy as np

from . import diag
from ._util import GeomError, fmt, fmt_vec, rot_align, unit, vec3, m_rot
from .group import Group
from .mesh import Mesh
from .solid import Solid, union

# ---------------------------------------------------------------- stats


def stats(obj, digits: int = 4) -> dict:
    """bbox/size, volume, area, tris, components, genus, manifoldness, materials."""
    if hasattr(obj, "stats"):
        return obj.stats(digits)
    raise GeomError(f"no stats for {type(obj).__name__}")


def describe(obj, digits: int = 4) -> str:
    """Compact multi-line text summary (good to print for an agent)."""
    import yaml
    return yaml.safe_dump(stats(obj, digits), sort_keys=False, default_flow_style=None, width=110).strip()


# ---------------------------------------------------------------- sections


def _as_solid(obj) -> Solid:
    if isinstance(obj, Solid):
        return obj
    if isinstance(obj, Group):
        return obj.merged()
    if isinstance(obj, Mesh):
        return obj.to_solid()
    raise GeomError(f"expected Solid/Group/Mesh, got {type(obj).__name__}")


def section(obj, *, z: float | None = None, plane=None, x: float | None = None, y: float | None = None,
            return_frame: bool = False):
    """Planar cross-section as a list of (N,2) polygons (outer CCW, holes CW).

    z=..: horizontal slice, coordinates (x, y). x=..: coordinates (y, z). y=..: coordinates (x, z).
    plane=(point, normal): arbitrary plane; coordinates in an in-plane basis (reported via return_frame).
    """
    s = _as_solid(obj)
    if z is not None:
        cs = s.m.slice(float(z))
        frame = "(x, y)"
    elif x is not None:
        # rotate so +X becomes +Z: in-plane axes (y, z)
        m = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, -x], [0, 0, 0, 1.0]])
        cs = s.m.transform(m[:3]).slice(0.0)
        frame = "(y, z)"
    elif y is not None:
        m = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, y], [0, 0, 0, 1.0]])
        cs = s.m.transform(m[:3]).slice(0.0)
        frame = "(x, z)"
    elif plane is not None:
        p, n = vec3(plane[0]), unit(plane[1])
        # in-plane basis: v as close to world +Z as possible (+Y if the plane is horizontal), u = v x n
        ref = np.array([0, 0, 1.0]) if abs(n[2]) < 0.95 else np.array([0, 1.0, 0])
        ey = ref - np.dot(ref, n) * n
        ey /= np.linalg.norm(ey)
        ex = np.cross(ey, n)
        R = np.vstack([ex, ey, n])
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = -R @ p
        cs = s.m.transform(m[:3]).slice(0.0)
        frame = f"(u={fmt_vec(ex, 3)}, v={fmt_vec(ey, 3)}) origin {fmt_vec(p)}"
    else:
        raise GeomError("section needs z=, x=, y= or plane=(point, normal)")
    polys = [np.asarray(p, float) for p in cs.to_polygons()]
    return (polys, frame) if return_frame else polys


def section_report(obj, *, digits: int = 4, max_points: int = 24, **kw) -> str:
    """Human/agent readable cross-section: per loop area, bbox, centroid and (simplified) coordinates."""
    polys, frame = section(obj, return_frame=True, **kw)
    lines = [f"section {kw} axes {frame}: {len(polys)} loop(s)"]
    for i, p in enumerate(polys):
        a = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
        lo, hi = p.min(0), p.max(0)
        kind = "outer" if a > 0 else "hole"
        lines.append(f"  loop {i} ({kind}): area {fmt(abs(a), digits)} m2, bbox {fmt_vec(lo, digits)}..{fmt_vec(hi, digits)}"
                     f", size {fmt_vec(hi - lo, digits)}, {len(p)} pts")
        if len(p) <= max_points:
            lines.append("    pts " + " ".join(f"({fmt(x, digits)},{fmt(y, digits)})" for x, y in p))
        else:
            from .shape2d import Shape
            simp = Shape(m3.CrossSection([p])).simplify(max(hi - lo) * 0.01).polygons()
            if simp and len(simp[0]) <= max_points:
                lines.append("    ~pts " + " ".join(f"({fmt(x, digits)},{fmt(y, digits)})" for x, y in simp[0]))
    return "\n".join(lines)


# ---------------------------------------------------------------- rays


@dataclass
class Hit:
    """Ray hit: .dist (m from origin), .point (3,), .normal (3, outward for solids), .part (leaf name)."""
    dist: float
    point: np.ndarray
    normal: np.ndarray
    part: str | None = None

    def __repr__(self):
        return f"Hit(dist={fmt(self.dist)}, point={fmt_vec(self.point)}, normal={fmt_vec(self.normal, 3)}, part={self.part})"


def ray(obj, origin, direction, *, max_dist: float = 1e3) -> list[Hit]:
    """All surface hits along one ray, nearest first (Solid, Mesh, Group). Coincident surfaces of different
    parts are all listed. For many rays at once use rays(obj, origins, dirs) (vectorized)."""
    from .surfq import rays as _rays
    res = _rays(_as_group(obj), vec3(origin, "origin")[None], unit(direction, "direction")[None], max_dist=max_dist,
                first_only=False)[0]
    return [Hit(float(t), p, n, part) for t, p, n, part in res]


def thickness(obj, point, direction) -> float | None:
    """Wall thickness: distance from the first entry to the next exit along a ray (None if no hit)."""
    hs = ray(obj, point, direction)
    if len(hs) < 2:
        return None
    return hs[1].dist - hs[0].dist


# ---------------------------------------------------------------- gaps / overlap / contacts


def _solidify(o) -> Solid:
    if isinstance(o, Solid):
        return o
    if isinstance(o, Group):
        return o.merged()
    if isinstance(o, Mesh):
        st = o.stats()
        if st["closed"]:
            try:
                return o.to_solid()
            except GeomError:
                pass
        from .surface import thicken_down
        return thicken_down(o)
    raise GeomError(f"expected Solid/Mesh/Group, got {type(o).__name__}")


def _point_tri_dist(p, A, B, C):
    """Distance from points p (N,3) to triangles (A, B, C) (N,3 each) — closest-point regions (Ericson)."""
    ab, ac, ap = B - A, C - A, p - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v, w = vb / den, vc / den
    q = A + ab * v[:, None] + ac * w[:, None]                       # interior
    def seg(P0, P1):
        e = P1 - P0
        tt = np.clip(((p - P0) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30), 0, 1)
        return P0 + e * tt[:, None]
    qa, qb, qc = seg(A, B), seg(A, C), seg(B, C)
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    cands = np.stack([q, qa, qb, qc])
    d = np.linalg.norm(cands - p[None], axis=2)
    d[0][~inside] = np.inf
    return d.min(0)


def _contact_patch(a, b, band: float, n: int = 2500) -> float:
    """~sqrt(area) of the part of a's surface within `band` of b's surface (sampled; 0 if none)."""
    from scipy.spatial import cKDTree
    try:
        ma, mb = a.to_mesh(), b.to_mesh()
    except Exception:
        return float("inf")
    if not len(ma.tris) or not len(mb.tris):
        return float("inf")
    lo, hi = np.asarray(b.bbox.min) - band, np.asarray(b.bbox.max) + band
    P = ma.verts[ma.tris]
    sel = np.all(P.max(1) >= lo, 1) & np.all(P.min(1) <= hi, 1)
    if not sel.any():
        return 0.0
    P = P[sel]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    tot = float(area.sum())
    if tot <= 0:
        return 0.0
    rng = np.random.default_rng(0)
    k = rng.choice(len(P), n, p=area / tot)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = P[k, 0] * (1 - s)[:, None] + P[k, 1] * (s * (1 - r2))[:, None] + P[k, 2] * (s * r2)[:, None]
    Q = mb.verts[mb.tris]
    kk = min(8, len(Q))
    _, idx = cKDTree(Q.mean(1)).query(pts, kk)
    idx = idx.reshape(n, -1)
    d = np.full(n, np.inf)
    for j in range(idx.shape[1]):
        T = Q[idx[:, j]]
        d = np.minimum(d, _point_tri_dist(pts, T[:, 0], T[:, 1], T[:, 2]))
    return float(np.sqrt(tot * (d <= band).mean()))


def gap(a, b, search: float = 1.0) -> float:
    """Minimum distance between two objects (Solid/Mesh/Group; 0 if touching/overlapping; capped at `search`)."""
    return float(_solidify(a).m.min_gap(_solidify(b).m, float(search)))


def overlap(a, b) -> float:
    """Volume of the intersection (m3). > 0 means interpenetration. Quiet (no warning when empty)."""
    return float((_solidify(a).m ^ _solidify(b).m).volume())


def overlap_depth(a, b) -> tuple[float, float]:
    """(volume, depth) of the intersection; depth ~ 2*V/A is the typical interpenetration thickness (m).
    Facet-noise overlaps of coaxial/flush parts have tiny depth even when the volume is not zero."""
    inter = _solidify(a).m ^ _solidify(b).m
    v = float(inter.volume())
    if v <= 0:
        return 0.0, 0.0
    area = float(inter.surface_area())
    return v, (2 * v / area if area > 0 else 0.0)


@dataclass
class ContactReport:
    """Result of contacts(). Fields:
      touching:     [(a, b)] parts in contact (gap <= touch_tol, or overlapping within tolerance)
      interference: [(a, b, depth_m, volume_m3)] overlaps deeper than overlap_tol (not ignored/allowed)
      floating:     [names] parts not connected to the main cluster
      hints:        [(floating_part, nearest_part, gap_m)] how far each floating cluster is from the rest
      clusters:     [[names]] connected groups, largest first
      weak:         [(a, b, patch_m)] touching pairs whose contact patch is tiny (a point/edge touch: a part that
                    should sit ON another reads as floating) — patch_m ~ sqrt(contact area)
      tolerances:   dict of the effective touch/overlap tolerances
      ok:           True when everything is one connected cluster (nothing floating)
      ok_strict:    ok and no interference
    Methods: touches(a_glob, b_glob) -> bool, summary(verbose=False).
    """
    touching: list = field(default_factory=list)
    interference: list = field(default_factory=list)
    floating: list = field(default_factory=list)
    hints: list = field(default_factory=list)
    clusters: list = field(default_factory=list)
    near: list = field(default_factory=list)
    weak: list = field(default_factory=list)
    tolerances: dict = field(default_factory=dict)
    unmatched_ignores: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.floating

    @property
    def ok_strict(self) -> bool:
        return self.ok and not self.interference

    @property
    def groups(self):
        return self.clusters

    @property
    def pairs(self):
        out = [(a, b, "touch", 0.0) for a, b in self.touching]
        out += [(a, b, "overlap", v) for a, b, d, v in self.interference]
        out += [(a, b, "near", g) for a, b, g in self.near]
        return out

    def touches(self, a: str, b: str) -> bool:
        """True if some part matching glob a touches (or overlaps) some part matching glob b ('ground' = the ground)."""
        a = "<ground>" if a == "ground" else a
        b = "<ground>" if b == "ground" else b
        for x, y in list(self.touching) + [(i[0], i[1]) for i in self.interference]:
            if (_match(x, a) and _match(y, b)) or (_match(x, b) and _match(y, a)):
                return True
        return False

    def summary(self, verbose: bool = False) -> str:
        tol = self.tolerances
        lines = [f"contacts: {len(self.clusters)} cluster(s), {len(self.touching)} touching pair(s), "
                 f"{len(self.interference)} interference(s), {len(self.floating)} floating"
                 + (f"  [touch_tol {fmt(tol.get('touch_tol', 0) * 1000, 3)} mm, overlap_tol {tol.get('overlap_tol', '')}]"
                    if tol else "")]
        for a, b, d, v in self.interference:
            lines.append(f"  INTERFERENCE {a} <-> {b}: depth ~{fmt(d * 1000, 3)} mm, volume {fmt(v)} m3")
        for f_, n_, g in self.hints:
            lines.append(f"  FLOATING {f_}: nearest {n_} at {fmt(g * 1000, 3)} mm")
        for a, b, s in self.weak:
            lines.append(f"  WEAK CONTACT {a} <-> {b}: contact patch ~{fmt(s * 1000, 3)} mm (touching at a point or "
                         "edge — seat it if it should rest on the other part)")
        if self.floating and not self.hints:
            lines.append(f"  FLOATING: {', '.join(self.floating)}")
        if len(self.clusters) > 1:
            lines.append("  clusters: " + " | ".join(", ".join(c[:5]) + (" ..." if len(c) > 5 else "")
                                                   for c in self.clusters))
        for pat in self.unmatched_ignores:
            lines.append(f"  note: ignore pattern {pat!r} matched no part pair")
        if verbose:
            for a, b in self.touching:
                lines.append(f"  touch {a} <-> {b}")
            for a, b, g in self.near:
                lines.append(f"  near  {a} <-> {b}: gap {fmt(g * 1000, 3)} mm")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()


def _match(name: str, pat: str) -> bool:
    """Glob match on the full path, the leaf name, or instance families ('peg' matches 'peg_3')."""
    import fnmatch
    leaf = name.split("/")[-1]
    for cand in (name, leaf):
        if fnmatch.fnmatch(cand, pat) or fnmatch.fnmatch(cand, pat + "_*") or fnmatch.fnmatch(cand, "*/" + pat):
            return True
    return name.startswith(pat + "/")


def _collect_allow(obj, prefix: str = "") -> list:
    """Allowed-overlap pairs declared on groups (Group.allow_overlap), re-rooted to full paths."""
    out = []
    if isinstance(obj, Group):
        for a, b in getattr(obj, "allow", []):
            out.append((prefix + a, prefix + b))
        for c in obj.children:
            if isinstance(c.obj, Group):
                out += _collect_allow(c.obj, prefix + c.name + "/")
    return out


def _mesh_proxy(o: Mesh):
    """Open Mesh -> thin closed Solid for contact tests: terrain-like (mostly up-facing) surfaces become a slab
    below the surface; sheets (fenders, cards, single-skin panels) a thin shell around it. None if impossible."""
    from .surface import thicken, thicken_down
    size = float(np.max(o.bbox.size)) or 1.0
    try:
        up = float(np.mean(o.face_normals()[:, 2] > 0.5))
        if up > 0.8:
            return thicken_down(o)
        return thicken(o.weld(1e-9), max(size * 0.002, 1e-4))
    except Exception:
        try:
            return thicken_down(o)
        except Exception:
            return None


def _contact_items(obj, level: str, parts, ignore=(), skipped=None):
    """[(owner_name, leaf_name, Solid)] — owners are the parts reported; leaves are what gets tested.
    Parts ignored entirely (single-string ignore patterns) are dropped BEFORE any mesh conversion."""
    if isinstance(obj, Group):
        leaves = obj.leaves()
    elif isinstance(obj, dict):
        leaves = []
        for k, v in obj.items():
            if isinstance(v, Group):
                leaves += [(f"{k}/{p}", o) for p, o in v.leaves()]
            else:
                leaves.append((k, v))
    elif isinstance(obj, (list, tuple)):
        leaves = [(getattr(o, "name", None) or f"part{i}", o) for i, o in enumerate(obj)]
    else:
        raise GeomError("contacts needs a Group, a dict {name: obj} or a list")
    if parts is not None:
        leaves = [(n, o) for n, o in leaves if any(_match(n, p) for p in parts)]
    whole = [it for it in (ignore or ()) if isinstance(it, str)]
    if whole:
        leaves = [(n, o) for n, o in leaves if not any(_match(n, p) for p in whole)]
    out = []
    for n, o in leaves:
        owner = n.split("/")[0] if level == "child" else n
        if isinstance(o, Mesh):
            if len(o.tris):
                sl = _mesh_proxy(o)  # open surfaces as thin slabs/shells so things resting on them connect
                if sl is None:
                    if skipped is not None:
                        skipped.append(n)
                    continue
                sl.name = "__surface__"
                out.append((owner, n, sl))
        elif isinstance(o, Solid) and not o.is_empty():
            out.append((owner, n, o))
    return out


def _ignored(a: str, b: str, ignore, used: set) -> bool:
    for k, it in enumerate(ignore or ()):
        if isinstance(it, str):
            if _match(a, it) or _match(b, it):
                used.add(k)
                return True
        else:
            x, y = it
            if (_match(a, x) and _match(b, y)) or (_match(a, y) and _match(b, x)):
                used.add(k)
                return True
    return False


def contacts(obj, *, touch_tol: float | None = None, overlap_tol: float | None = None, near_tol: float | None = None,
             ignore=(), ground: float | None = None, level: str = "leaf", parts=None,
             min_overlap: float | None = None, weak: bool = True) -> ContactReport:
    """Contact lint for an assembly (Group, dict {name: obj} or list).

    - touching pairs: gap <= touch_tol (default 1e-4 x assembly size, e.g. 0.1 mm per metre) or overlapping
    - interference: overlaps deeper than overlap_tol (default 1e-3 x the smaller part; facet noise of
      exact fits is ignored; sinking into terrain/ground is never interference).
      `ignore=[("tap", "stave*"), "glass"]` silences intended overlaps (globs on full path or leaf name;
      'peg' also matches instances 'peg_0'...). Groups can carry allowances: g.allow_overlap("tap", "stave*")
      — honoured by every parent assembly.
    - floating: parts not connected to the largest cluster, with the nearest part + gap as a hint.
      Designed clearances inside a connected assembly are NOT errors.
    ground=z: treat a floor plane at height z as a part (things resting on it count as connected).
    level='child': report per top-level child (sub-assemblies) instead of per leaf.
    parts=[globs]: only test these parts.
    Open Meshes (terrain) are included as thin one-sided slabs, so props resting on them connect.
    weak=True: also flag touching pairs whose contact patch is tiny (rep.weak) — a shell, cap or plate meant to sit
    on another part but touching it at a single point still "connects".
    """
    allow = _collect_allow(obj) if isinstance(obj, Group) else []
    ignore = list(ignore or ()) + allow
    skipped: list = []
    items = _contact_items(obj, level, parts, ignore, skipped)
    if ground is not None and items:
        allb = [o.bbox for _, _, o in items]
        lo = np.min([b.min for b in allb], axis=0)
        hi = np.max([b.max for b in allb], axis=0)
        from .primitives import box as _box
        pad = float(np.max(hi - lo))
        g = _box(hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad, pad * 0.1, center=False).move(
            lo[0] - pad, lo[1] - pad, ground - pad * 0.1)
        items.append(("<ground>", "<ground>", g))
    if not items:
        raise GeomError("contacts needs at least one Solid/Mesh part")
    big = max(float(np.max(o.bbox.size)) for _, _, o in items)
    ttol = touch_tol if touch_tol is not None else max(1e-6, 1e-4 * big)
    rep = ContactReport()
    rep.tolerances = {"touch_tol": ttol, "overlap_tol": overlap_tol if overlap_tol is not None else "1e-3 x smaller part"}
    owners = []
    for ow, _, _ in items:
        if ow not in owners:
            owners.append(ow)
    oidx = {o: i for i, o in enumerate(owners)}
    n = len(items)
    adj: list[set] = [set() for _ in owners]
    bbs = [(o.bbox.min, o.bbox.max, float(np.max(o.bbox.size))) for _, _, o in items]
    used: set = set()
    seen_pairs: dict = {}
    touch_items: list = []
    los = np.array([b[0] for b in bbs])
    his = np.array([b[1] for b in bbs])
    for i in range(n):
        # broad phase: candidates whose boxes come within touch tolerance
        cand = np.nonzero(np.all(los[i + 1:] <= his[i] + ttol, axis=1) & np.all(his[i + 1:] >= los[i] - ttol, axis=1))[0] + i + 1
        for j in cand:
            oi, oj = oidx[items[i][0]], oidx[items[j][0]]
            if oi == oj:
                continue
            a, b = items[i][2], items[j][2]
            g = float(a.m.min_gap(b.m, 2 * ttol))
            if g > ttol:
                continue
            adj[oi].add(oj)
            adj[oj].add(oi)
            na, nb = items[i][0], items[j][0]
            la, lb = items[i][1], items[j][1]
            key = (min(na, nb), max(na, nb))
            # volume overlap is only possible if the boxes overlap by more than the tolerance
            (alo, ahi, asz), (blo, bhi, bsz) = bbs[i], bbs[j]
            box_ov = np.minimum(ahi, bhi) - np.maximum(alo, blo)
            if np.all(box_ov > ttol):
                v, d = overlap_depth(a, b)
            else:
                v, d = 0.0, 0.0
            otol = overlap_tol if overlap_tol is not None else max(ttol, 1e-3 * min(asz, bsz))
            surf = a.name == "__surface__" or b.name == "__surface__" or "<ground>" in (na, nb)
            if v > 0 and d > otol and not surf and not _ignored(la, lb, ignore, used):
                prev = seen_pairs.get(key)
                if prev is None or d > prev[2]:
                    seen_pairs[key] = (na, nb, d, v)
            elif key not in seen_pairs:
                if (na, nb) not in rep.touching and (nb, na) not in rep.touching:
                    rep.touching.append((na, nb))
                    if not surf:
                        touch_items.append((na, nb, a, b, min(asz, bsz)))
    rep.interference = list(seen_pairs.values())
    if weak:
        for na, nb, a, b, small in touch_items[:300]:
            if (min(na, nb), max(na, nb)) in seen_pairs:
                continue
            band = max(3 * ttol, 0.003 * small)
            s = max(_contact_patch(a, b, band), _contact_patch(b, a, band))
            if s < 0.15 * small:
                rep.weak.append((na, nb, s))
    rep.touching = [t for t in rep.touching if (min(t), max(t)) not in seen_pairs]
    rep.unmatched_ignores = [ig for k, ig in enumerate(ignore) if k not in used and k < len(ignore) - len(allow)
                             and not isinstance(ig, str)]
    if skipped:
        from . import diag
        diag.warn(f"contacts: {len(skipped)} open mesh part(s) could not be thickened and were skipped: "
                  f"{', '.join(skipped[:5])}", "they are not tested; fix their winding/holes or test a proxy")
    # clusters over owners
    m = len(owners)
    seen = [False] * m
    groups = []
    for i in range(m):
        if seen[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            k = stack.pop()
            comp.append(k)
            for q in adj[k]:
                if not seen[q]:
                    seen[q] = True
                    stack.append(q)
        groups.append(comp)
    vol = {}
    for ow, _, o in items:
        vol[ow] = vol.get(ow, 0.0) + float(np.prod(np.maximum(o.bbox.size, 1e-9)))

    def weight(c):
        if ground is not None and oidx.get("<ground>") in c:
            return float("inf")
        return sum(vol[owners[k]] for k in c)
    groups.sort(key=lambda c: -weight(c))
    rep.clusters = [[owners[k] for k in g] for g in groups]
    if len(groups) > 1:
        main = set(groups[0])
        main_items = [k for k in range(n) if oidx[items[k][0]] in main]
        centers = np.array([(bbs[k][0] + bbs[k][1]) / 2 for k in main_items]) if main_items else np.zeros((0, 3))
        for g in groups[1:]:
            rep.floating += [owners[k] for k in g]
            best = None
            g_items = [k for k in range(n) if oidx[items[k][0]] in set(g)]
            for k in g_items[:8]:
                ck = (bbs[k][0] + bbs[k][1]) / 2
                near = np.argsort(np.linalg.norm(centers - ck, axis=1))[:6] if len(centers) else []
                for j in near:
                    mi = main_items[j]
                    gg = float(items[k][2].m.min_gap(items[mi][2].m, 2.0 * big))
                    if best is None or gg < best[2]:
                        best = (items[k][0], items[mi][0], gg)
            if best:
                rep.hints.append(best)
    if near_tol is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if items[i][0] == items[j][0]:
                    continue
                if np.any(bbs[i][0] > bbs[j][1] + near_tol) or np.any(bbs[j][0] > bbs[i][1] + near_tol):
                    continue
                g = float(items[i][2].m.min_gap(items[j][2].m, near_tol + ttol))
                if ttol < g <= near_tol:
                    rep.near.append((items[i][0], items[j][0], g))
    return rep


# ---------------------------------------------------------------- expectations


_CHECKS: list[list[dict]] = []


def _record(entry: dict):
    if _CHECKS:
        _CHECKS[-1].append(entry)
    if not entry["ok"]:
        diag.warn(f"check failed: {entry['what']}: got {entry['got']}, expected {entry['expected']}")


class _CheckCapture:
    def __enter__(self):
        self.log: list[dict] = []
        _CHECKS.append(self.log)
        return self.log

    def __exit__(self, *a):
        _CHECKS.pop()


def capture_checks():
    return _CheckCapture()


def check(label: str, value, expected=None, *, tol: float = 0.0, rel: float = 0.0, max=None, min=None,
          detail: str = "") -> bool:
    """Record a custom check on the piece card (and warn if it fails). Returns whether it passed.

    check("pins fit", overlap(pin, hole) == 0)                    # boolean
    check("centre distance", measure(a, b), 0.060, tol=1e-6)      # value vs expected
    check("leg clearance", gap(leg, rail), min=0.002)             # bounds
    check("joint", "sphere in sleeve, 0-110 deg")                  # a string is recorded as a note (always ok)
    check("seat height", seat.bbox.max[2])                          # so is a bare number
    """
    if isinstance(value, str):
        ok = expected is None or value == expected
        _record({"what": label, "got": value, "expected": "(note)" if expected is None else expected, "ok": ok,
                 "detail": detail})
        return ok
    if expected is None and max is None and min is None:
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
            _record({"what": label, "got": fmt(float(value)), "expected": "(note)", "ok": True, "detail": detail})
            return True                   # a bare number is a recorded measurement, not a pass/fail
        ok = bool(value)
        _record({"what": label, "got": bool(value), "expected": True, "ok": ok, "detail": detail})
        return ok
    v = float(value)
    ok = True
    exp = []
    if expected is not None:
        t = tol + rel * abs(float(expected))
        ok &= abs(v - float(expected)) <= t
        exp.append(f"{fmt(float(expected))} ±{fmt(t, 2)}")
    if max is not None:
        ok &= v <= float(max)
        exp.append(f"<= {fmt(float(max))}")
    if min is not None:
        ok &= v >= float(min)
        exp.append(f">= {fmt(float(min))}")
    _record({"what": label, "got": fmt(v), "expected": ", ".join(exp), "ok": bool(ok), "detail": detail})
    return bool(ok)


def _as_group(obj):
    if isinstance(obj, dict):
        g = Group("checked")
        for k, v in obj.items():
            g.add(k, v)
        return g
    if isinstance(obj, (list, tuple)):
        g = Group("checked")
        for i, v in enumerate(obj):
            g.add(getattr(v, "name", None) or f"part{i}", v)
        return g
    return obj


def expect(obj, *, size=None, min=None, max=None, center=None, volume=None, components: int | None = None,
           genus: int | None = None, max_tris: int | None = None, connected: bool | None = None,
           no_interference: bool | None = None, contacts_ok: bool | None = None, contact_opts: dict | None = None,
           touching=None, tol: float = 1e-3, rel: float = 0.0, label: str = "") -> bool:
    """Assert measurable facts; results are recorded on the piece card (failures warn, build continues).

    size/min/max/center: 3-tuples, None for axes you don't care about: size=(None, None, 0.45).
    volume (m3, use rel= for relative tol), components, genus, max_tris.
    connected=True: assembly forms one connected cluster (no floating parts). contacts_ok is an alias.
    no_interference=True: no overlaps deeper than overlap_tol. contact_opts are passed to contacts()
      (touch_tol, overlap_tol, ignore=[...], ground=z, level='child', parts=[...]).
    touching=[("arm_*", "bottom_plate"), ...]: joints that MUST touch (globs; each pair recorded as a check).
    obj may be a Solid, Mesh, Group, dict {name: obj} or list.
    """
    obj = _as_group(obj)
    pre = f"{label}: " if label else ""
    ok_all = True
    bb = obj.bbox

    def cmp3(name, got, exp):
        nonlocal ok_all
        for k, ax in enumerate("xyz"):
            if exp is None or exp[k] is None:
                continue
            t = tol + rel * abs(exp[k])
            ok = abs(got[k] - exp[k]) <= t
            ok_all &= ok
            _record({"what": f"{pre}{name}.{ax}", "got": fmt(float(got[k])), "expected": f"{fmt(exp[k])} ±{fmt(t, 2)}",
                     "ok": bool(ok)})

    cmp3("size", bb.size, size)
    cmp3("min", bb.min, min)
    cmp3("max", bb.max, max)
    cmp3("center", bb.center, center)
    if volume is not None:
        v = obj.volume if isinstance(obj, Solid) else _as_solid(obj).volume
        t = tol + rel * abs(volume)
        ok = abs(v - volume) <= t
        ok_all &= ok
        _record({"what": f"{pre}volume", "got": fmt(v), "expected": f"{fmt(volume)} ±{fmt(t, 2)}", "ok": bool(ok)})
    if components is not None:
        c = obj.num_components if isinstance(obj, Solid) else _as_solid(obj).num_components
        ok = c == components
        ok_all &= ok
        _record({"what": f"{pre}components", "got": c, "expected": components, "ok": bool(ok)})
    if genus is not None:
        g = obj.genus if isinstance(obj, Solid) else _as_solid(obj).genus
        ok = g == genus
        ok_all &= ok
        _record({"what": f"{pre}genus", "got": g, "expected": genus, "ok": bool(ok)})
    if max_tris is not None:
        nt = obj.stats()["tris"]
        ok = nt <= max_tris
        ok_all &= ok
        _record({"what": f"{pre}tris", "got": nt, "expected": f"<= {max_tris}", "ok": bool(ok)})
    if contacts_ok is not None and connected is None:
        connected = contacts_ok
    if connected is not None or no_interference is not None or touching:
        rep = contacts(obj, **(contact_opts or {}))
        for a_, b_ in (touching or []):
            ok = rep.touches(a_, b_)
            ok_all &= ok
            _record({"what": f"{pre}touching {a_} <-> {b_}", "got": ok, "expected": True, "ok": bool(ok)})
        if connected is not None:
            ok = rep.ok == connected
            ok_all &= ok
            _record({"what": f"{pre}connected", "got": rep.ok, "expected": connected, "ok": bool(ok),
                     "detail": rep.summary() if not ok else ""})
        if no_interference is not None:
            ok = (not rep.interference) == no_interference
            ok_all &= ok
            _record({"what": f"{pre}no_interference", "got": not rep.interference, "expected": no_interference,
                     "ok": bool(ok), "detail": rep.summary() if not ok else ""})
    return ok_all


def measure(a, b) -> float:
    """Distance between two points or anchors; between two shapes (Solid/Mesh/Group/dict) it is their gap (closest
    surface distance, 0 when touching or overlapping)."""
    geo = (Solid, Mesh, Group, dict, list, tuple)
    if isinstance(a, geo) and not (isinstance(a, (list, tuple)) and np.ndim(a) == 1) and isinstance(b, geo) and \
            not (isinstance(b, (list, tuple)) and np.ndim(b) == 1):
        ga, gb = _as_group(a), _as_group(b)
        span = np.maximum(ga.bbox.max, gb.bbox.max) - np.minimum(ga.bbox.min, gb.bbox.min)
        return gap(ga, gb, search=float(np.linalg.norm(span)) + 1.0)
    pa = a.pos if hasattr(a, "pos") else vec3(a)
    pb = b.pos if hasattr(b, "pos") else vec3(b)
    return float(np.linalg.norm(pa - pb))
