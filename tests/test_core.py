import math

import numpy as np
import pytest

from ag3nd import *
from ag3nd import sdf, diag
from ag3nd.solid import mesh_arrays


def approx(a, b, rel=1e-3, abs_=1e-6):
    return abs(a - b) <= max(abs_, rel * abs(b))


# ------------------------------------------------------------------ curves
def test_resample_uniform_by_length():
    c = spline([(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 1)])
    p = c.resample(spacing=0.01).pts
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert d.max() / d.min() < 1.01


def test_polyline_corners_kept():
    sq = polyline([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True)
    pts = sq.resample(spacing=0.3).pts
    for corner in [(0, 0), (1, 0), (1, 1), (0, 1)]:
        assert np.min(np.linalg.norm(pts - corner, axis=1)) < 1e-12


def test_arc_lengths():
    assert approx(arc(radius=2, start=0, end=180).length, 2 * math.pi)
    h = helix(radius=1, pitch=0.5, turns=3)
    assert approx(h.length, 3 * math.hypot(2 * math.pi, 0.5))
    assert approx(polyline([(0, 0), (1, 0), (1, 1)]).fillet(0.3).length, 2 - 0.6 + math.pi * 0.3 / 2, rel=2e-3)


def test_svg_and_path2d():
    c = svg_path("M0 0 L10 0 A5 5 0 0 1 10 10 L0 10 Z", scale=0.1)[0]
    assert approx(c.length, 3 + math.pi * 0.5)
    s = Path2D().move_to(0, 0).line_to(1, 0).arc_to(1, 1, radius=0.5).line_to(0, 1).close().shape()
    assert approx(s.area, 1 + math.pi * 0.125, rel=5e-3)


def test_rmf_closed_frames_continuous():
    fr = circle_curve(1).to3d().frames(count=40)
    assert np.dot(fr.up[0], fr.up[-1]) > 0.95


# ------------------------------------------------------------------ shapes
def test_shape_booleans_and_fillet():
    s = rect(1, 1) - circle(0.2)
    assert approx(s.area, 1 - math.pi * 0.04, rel=1e-2)
    f = rect(1, 1).fillet(0.1)
    assert approx(f.area, 1 - (4 - math.pi) * 0.01, rel=1e-2)


# ------------------------------------------------------------------ primitives / ops
@pytest.mark.parametrize("make,vol,tol", [
    (lambda: box(1, 2, 3), 6.0, 1e-9),
    (lambda: cylinder(0.5, 1, segments=256), math.pi * 0.25, 1e-3),
    (lambda: sphere(1, segments=256), 4 / 3 * math.pi, 3e-3),
    (lambda: torus(1, 0.25, segments=256, minor_segments=128), 2 * math.pi ** 2 * 0.0625, 3e-3),
    (lambda: cone(1, 1, segments=256), math.pi / 3, 1e-3),
    (lambda: tube(1, 0.5, 1, segments=256), math.pi * 0.75, 1e-3),
    (lambda: capsule(0.5, 2, segments=128), math.pi * 0.25 * 1 + 4 / 3 * math.pi * 0.125, 5e-3),
])
def test_primitive_volumes(make, vol, tol):
    s = make()
    assert s.stats()["manifold"]
    assert approx(s.volume, vol, rel=tol)


def test_extrude_bevel_and_errors():
    e = extrude(rect(1, 1), height=0.5, bevel=0.05)
    assert e.genus == 0 and approx(e.size[2], 0.5)
    with pytest.raises(GeomError) as ei:
        extrude(rect(0.1, 1), height=0.5, bevel=0.08)
    assert "hint" in str(ei.value)
    e2 = extrude(rect(1, 1) - circle(0.2), height=0.5, bevel=0.05, bevel_type="chamfer")
    assert e2.genus == 1


def test_revolve_partial_and_axis():
    r = revolve(rect(0.5, 1, center=False).move(0.2, 0), angle=270, segments=256)
    assert approx(r.volume, 0.75 * math.pi * (0.7 ** 2 - 0.2 ** 2), rel=3e-3)
    r2 = revolve(rect(0.5, 1, center=False), angle=90, segments=256)
    assert approx(r2.volume, 0.25 * math.pi * 0.25, rel=3e-3)


def test_sweep_miter_frame_and_morph():
    sq = polyline([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], closed=True)
    fr = sweep(rect(0.1, 0.1), sq)
    assert fr.genus == 1 and approx(fr.volume, 0.04, rel=1e-6)
    m = sweep([(0, circle(0.1)), (1, rect(0.05, 0.3))], spline([(0, 0, 0), (0, 0.5, 0.5), (0, 1, 0)]))
    assert m.stats()["manifold"]


def test_sweep_self_intersection_warns():
    with diag.capture() as log:
        sweep(circle(0.3), arc(radius=0.1, start=0, end=180).to3d())
    assert any("self-intersects" in w for w in log)


def test_loft():
    lo = loft([rect(1, 1), circle(0.4), rect(0.3, 0.6)], heights=[0, 1, 2])
    assert lo.genus == 0 and approx(lo.size[2], 2)


def test_booleans_keep_materials_and_warn_on_miss():
    a = box(1).material("steel")
    b = sphere(0.3).move(0, 0, 0.5).material("gold")
    u = a | b
    assert {m.name for m in u.materials} == {"steel", "gold"}
    m = u.to_mesh()
    assert {mm.name for mm in m.mats} == {"steel", "gold"}
    with diag.capture() as log:
        a - box(0.1).move(5, 0, 0)
    assert any("does not touch" in w for w in log)


def test_mate_and_at():
    table = box(1, 1, 0.05).at(z_min=0.7)
    lamp = cylinder(0.1, 0.3)
    placed = lamp.mate("bottom", to=table.anchor("top"))
    assert approx(placed.bbox.z_min, 0.75)
    side = box(0.2).mate("left", to=table.anchor("right"))
    assert approx(side.bbox.x_min, 0.5)


def test_uv_and_normals_export_split():
    c = cylinder(0.3, 1)
    pos, tv, nrm, uv, ids, ok, tint = mesh_arrays(c, 35)
    assert tint is None
    fn = np.cross(pos[tv[:, 1]] - pos[tv[:, 0]], pos[tv[:, 2]] - pos[tv[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    assert np.einsum("tkj,tj->tk", nrm[tv], fn).min() > 0.5
    assert ok.all()


# ------------------------------------------------------------------ deform / sdf / surfaces
def test_deformers():
    bar = box(0.1, 0.1, 1, center=False).refine_to_length(0.02)
    assert bend(bar, 90).stats()["manifold"]
    lat = Lattice(sphere(0.5), divisions=(2, 2, 2))
    lat.scale_layer("z", -1, 0.3)
    assert lat.apply(sphere(0.5)).volume < sphere(0.5).volume
    rock = displace(icosphere(0.5, subdivisions=3), 0.05, seed=1)
    assert rock.stats()["manifold"]
    ap = along_path(box(1, 0.1, 0.05, center=False).refine_to_length(0.02), spline([(0, 0, 0), (1, 1, 0), (2, 0, 0)]))
    assert ap.stats()["manifold"]


def test_sdf_mesh():
    s = sdf.sphere(0.5).mesh(voxel=0.02)
    assert approx(s.volume, 4 / 3 * math.pi * 0.125, rel=2e-2)
    body = sdf.sphere(0.3).smooth_union(sdf.capsule((0, 0, 0), (0, 0, 0.6), 0.1), k=0.1).mesh(voxel=0.02)
    assert body.num_components == 1


def test_surfaces():
    tm = triangulate(rect(2, 1) - circle(0.3), spacing=0.1)
    assert tm.num_tris > 100
    assert approx(tm.area, 2 - math.pi * 0.09, rel=2e-2)
    terr = heightfield(lambda x, y: 0.1 * np.sin(x), size=(4, 4), res=16)
    assert terr.num_tris == 512
    shell = thicken(revolve_surface(spline([(0.3, 0), (0.5, 0.3), (0.4, 0.6)]), segments=32), 0.01)
    assert shell.stats()["manifold"]


# ------------------------------------------------------------------ probes / export
def test_probes():
    s = box(1, 2, 0.5) - cylinder(0.3, 1).move(0, 0, -0.5)
    polys = section(s, z=0.0)
    assert len(polys) == 2
    hs = ray(s, (0, -5, 0.1), (0, 1, 0))
    assert len(hs) == 4 and approx(hs[0].dist, 4.0)
    a, b = box(1), box(1).move(1.001, 0, 0)
    assert approx(gap(a, b), 0.001, rel=1e-2)
    rep = contacts({"a": a, "b": b, "c": box(1).move(5, 0, 0)})
    assert "c" in rep.floating


def test_export_roundtrip(tmp_path):
    g = Group("g")
    g.add("a", box(1).material("steel"))
    g.add("b", sphere(0.3).move(0, 0, 1).material("gold"))
    p = export_glb(g, tmp_path / "g.glb")
    m = load(p)
    assert approx(m.bbox.z_max, 1.3, rel=1e-3)
    assert approx(m.bbox.z_min, -0.5, rel=1e-3)


def test_render(tmp_path):
    try:
        img = render(box(1) | sphere(0.6), tmp_path / "r.png", size=128)
    except GeomError as e:
        pytest.skip(str(e))
    assert img.size[0] >= 256


def test_piece_cache(tmp_path, monkeypatch):
    import ag3nd.workspace as pc
    (tmp_path / "ag3nd.toml").write_text("")
    (tmp_path / "pieces").mkdir()
    (tmp_path / "pieces" / "leg.py").write_text(
        "from ag3nd import *\n@piece(notes='leg')\ndef leg(h=0.4):\n    return box(0.05,0.05,h).on_floor()\n")
    (tmp_path / "pieces" / "table.py").write_text(
        "from ag3nd import *\n@piece()\ndef table(h=0.4):\n    g = Group('t')\n"
        "    g.add('top', box(1,1,0.04).at(z_min=h))\n    g.add('leg', use('leg', h=h))\n    return g\n")
    pr = pc.project(tmp_path)
    g, card = pr.build("table")
    assert card["deps"][0]["name"] == "leg"
    assert pr.is_fresh("table", {"h": 0.4})
    (tmp_path / "pieces" / "leg.py").write_text(
        "from ag3nd import *\n@piece(notes='leg')\ndef leg(h=0.4):\n    return box(0.06,0.06,h).on_floor()\n")
    assert not pr.is_fresh("table", {"h": 0.4})  # dependency changed -> stale
    g2, card2 = pr.build("table")
    assert card2["geometry_hash"] != card["geometry_hash"]
    pc._PROJECT = None
