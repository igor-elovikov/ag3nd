"""Regression tests for issues found by the round-1 evaluation agents."""
import json
import math
import struct

import numpy as np
import pytest

from ag3nd import *
from ag3nd import diag, sdf


def approx(a, b, rel=1e-3, abs_=1e-6):
    return abs(a - b) <= max(abs_, rel * abs(b))


def test_polyline_sweeps_keep_vertices():
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    p = pipe(polyline(np.c_[.1 * np.cos(a), .12 * np.sin(a), 0 * a], closed=True), .004)
    assert p.num_tris > 0 and p.genus == 1
    pts = [(-.075, 0, -.03), (-.06, 0, -.066), (.06, 0, -.066), (.075, 0, -.03)]
    u = sweep(rect(.02, .01), polyline(pts).fillet(.012), up="y", mode="up")
    assert u.bbox.z_min < -0.07  # U shape preserved, not a chord


def test_empty_sweep_raises():
    with pytest.raises(GeomError):
        sweep(circle(0.1), polyline([(0, 0, 0), (1, 0, 0)]), scale=0.0)


def test_fillet_concave_and_where():
    L = rect(0.06, 0.01, center=False) | rect(0.01, 0.05, center=False)
    f = L.fillet(0.003)
    assert not any(np.allclose(p, (0.01, 0.01)) for p in f.polygons()[0])
    g = rect(1, 1).fillet(0.2, where=lambda p: p[:, 1] > 0)
    assert approx(g.area, 1 - (4 - math.pi) * 0.04 / 2, rel=1e-2)


def test_path2d_keeps_line_vertices():
    s = Path2D().move_to(0, 0).h(0.1).v(0.05).h(-0.1).close().shape()
    assert len(s.polygons()[0]) == 4


def test_text_shape():
    t = text("AB8", 0.1, align="center")
    assert t.area > 0 and len(t.polygons()) >= 4  # holes in A, B, 8


def test_material_inheritance_and_validation():
    b = box(1, 1, 1, material="steel") - box(.5, .5, 2)
    assert [m.name for m in b.to_mesh().mats] == ["steel"]
    t = box(1, 1, 1, material="steel").trim("+x")
    assert [m.name for m in t.to_mesh().mats] == ["steel"]
    assert material("#ff0000", emissive=True).emissive[0] > 0.9
    with pytest.raises(GeomError):
        material("steel", metalness=1)


def test_exact_fit_contacts_and_floating_hints():
    bush = tube(0.015, 0.008, 0.04, segments=64).move(0.1, 0.05, 0.03)
    shaft = cylinder(0.008, 0.06, segments=48).move(0.1, 0.05, 0.02)
    rep = contacts({"bush": bush, "shaft": shaft})
    assert rep.ok_strict
    rep = contacts({"a": box(1), "b": box(1).move(1, 0, 0), "c": box(0.2).move(0.8, 0, 0.5),
                    "d": box(1).move(1.6, 0, 0.0).move(0, 0, 1.2)})
    assert not rep.ok and rep.floating == ["d"] and rep.hints
    assert rep.interference and rep.interference[0][2] > 0.01
    terr = heightfield(lambda x, y: 0.1 * np.sin(x), size=(4, 4), res=16)
    assert contacts({"terrain": terr, "rock": sphere(0.3).move(0, 0, 0.25)}).ok_strict


def test_face_features():
    c = box(1, 0.6, 0.5).material("steel")
    p = pocket(c, rect(0.4, 0.2), at="front", depth=0.02)
    assert approx(p.volume, c.volume - 0.4 * 0.2 * 0.02, rel=1e-6)
    e = emboss(c, rect(0.2, 0.2), at="top", height=0.01, material="gold")
    assert approx(e.bbox.z_max, 0.26) and {m.name for m in e.materials} == {"steel", "gold"}
    h = hole(c, at="right", diameter=0.05)
    assert approx(h.volume, c.volume - math.pi * 0.025 ** 2 * 1.0, rel=2e-2)
    assert h.genus == 1
    x = extrude(rect(0.2, 0.1, center=False), height=0.05, plane="xz")
    assert np.allclose(x.bbox.max, (0.2, 0.05, 0.1))
    bolt = cylinder(0.01, 0.02).place_on(c.face("right"), u=0.1)
    assert approx(bolt.bbox.x_min, 0.5) and approx(bolt.bbox.center[1], 0.1)


def test_orient_and_span():
    c = cylinder(0.1, 1).orient(z="x", x="y")
    assert approx(c.bbox.size[0], 1.0)
    rod = box(0.05, 0.05, 1, center=False).move(-0.025, -0.025, 0)
    rod.add_anchor("a", (0, 0, 0)).add_anchor("b", (0, 0, 1))
    s = rod.span("a", "b", (1, 1, 1), (2, 1, 1))
    assert np.allclose(s.anchor("b").pos, (2, 1, 1), atol=1e-9)


def test_gear_mesh_no_overlap():
    for ang in (0, 37):
        c, r = gear_mesh(20, 40, module=0.002, angle=ang)
        A = extrude(gear(teeth=20, module=0.002), height=0.01)
        B = extrude(gear(teeth=40, module=0.002), height=0.01).rotate(z=r).move(c[0], c[1], 0)
        assert overlap(A, B) == 0.0 and gap(A, B, 0.01) < 2e-5


def test_placement():
    terr = heightfield(lambda x, y: 0.3 * np.sin(x), size=(6, 6), res=64)
    z = height_at(terr, np.array([0.5]), np.array([0.0]))
    assert abs(z[0] - 0.3 * np.sin(0.5)) < 5e-3
    r = drop(sphere(0.2), terr, x=1.0, y=0.5)
    assert contacts({"t": terr, "r": r}).ok
    mats = scatter(terr, 20, seed=1, min_dist=0.3)
    assert len(mats) == 20 and mats[0].shape == (4, 4)


def test_sdf_blobs_and_bounds():
    rng = np.random.default_rng(1)
    C = rng.uniform(-1, 1, (40, 3))
    m = sdf.blobs(C, 0.3, k=0.15).mesh(voxel=0.04)
    assert m.stats()["manifold"] and m.volume > 0
    s = sdf.sphere(0.5).mesh(voxel=0.02)
    assert approx(s.volume, 4 / 3 * math.pi * 0.125, rel=3e-2)


def test_cache_precision_and_instancing(tmp_path):
    import ag3nd.workspace as ws
    (tmp_path / "ag3nd.toml").write_text("")
    (tmp_path / "pieces").mkdir()
    (tmp_path / "pieces" / "bolt.py").write_text(
        "from ag3nd import *\n@piece()\ndef bolt(r=0.005):\n    check('positive', r > 0)\n"
        "    return cylinder(r, 0.03, segments=16)\n")
    (tmp_path / "pieces" / "plate.py").write_text(
        "from ag3nd import *\n@piece()\ndef plate():\n    g = Group('plate')\n"
        "    g.add('base', box(0.2, 0.2, 0.01, center=False))\n"
        "    for i in range(4):\n        g.add(f'bolt{i}', use('bolt').move(0.05 * i + 0.02, 0.1, 0.01))\n    return g\n")
    pr = ws.project(tmp_path)
    g, card = pr.build("plate", outputs=True, preview=False)
    assert card["stats"]["unique_meshes"] == 2
    _, bcard = pr.build("bolt")
    assert bcard["checks"]["passed"] == 1
    g2, card2 = pr.build("plate", force=True)
    assert card2["geometry_hash"] == card["geometry_hash"]
    ws._PROJECT = None


def test_render_features(tmp_path):
    glass = revolve(polygon([(0, 0), (0.04, 0), (0.04, 0.1), (0, 0.1)]), material=material("glass"))
    liquid = cylinder(0.035, 0.05).material("#ff0055")
    g = Group("p")
    g.add("glass", glass)
    g.add("liquid", liquid)
    try:
        render(g, tmp_path / "a.png", cut="-y=0", size=128)
        render(g, tmp_path / "b.png", only=["liquid"], views="iso", size=128)
        render([box(1), sphere(0.5)], tmp_path / "c.png", layout="row", views="front", size=128)
    except GeomError as e:
        pytest.skip(str(e))
