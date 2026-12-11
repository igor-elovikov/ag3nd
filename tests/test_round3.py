"""Regression tests for round-2 findings and the round-3/4 toolkits (images, damage, natural scatter, critique)."""
import math
import numpy as np
import pytest

from ag3nd import *
from ag3nd import rand, sdf, serialize, diag


def test_simplify_after_cache_roundtrip(tmp_path):
    s = sdf.ellipsoid((.1, .2, .1)).mesh(voxel=.008, reduce=0)
    serialize.save(s, tmp_path / "a.npz")
    l = serialize.load(tmp_path / "a.npz")
    assert l.simplify(0.004).num_tris < 0.5 * l.num_tris


def test_arc_segments_survive_to3d():
    c = Path2D().move_to(0, 0).line_to(.01, 0).arc_to(.0135, .0035, radius=.0035, segments=48).line_to(.0135, .03).curve()
    assert len(c.flatten()) == len(c.to3d("xz").flatten())


def test_bevel_after_fillet_is_safe():
    e = extrude(rect(0.01, 0.01).fillet(0.002), height=0.004, bevel=0.0019)
    assert e.stats()["manifold"]


def test_union_inherits_material_and_shade():
    a = sphere(0.5).material("stone").shade_smooth(70)
    u = a | box(0.2).move(0.5, 0, 0)
    assert [m.name for m in u.to_mesh().mats] == ["stone"] and u.shade == 70


def test_emissive_strength_export(tmp_path):
    import json, struct
    b = box(1).material("#ff0000", emissive=4.0)
    p = export_glb(b, tmp_path / "e.glb")
    data = p.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    js = json.loads(data[20:20 + n])
    assert "KHR_materials_emissive_strength" in js["extensionsUsed"]
    assert max(js["materials"][0]["emissiveFactor"]) <= 1.0


def test_contacts_touching_allow_and_groups():
    g = Group("t")
    g.add("plate", box(1, 1, 0.1))
    g.add("peg_0", cylinder(0.05, 0.3).move(0.2, 0, -0.1))
    g.add("peg_1", cylinder(0.05, 0.3).move(-0.2, 0, -0.1))
    rep = contacts(g)
    assert rep.interference and rep.touches("peg", "plate")
    g.allow_overlap("peg", "plate")
    assert contacts(g).ok_strict
    outer = Group("o")
    outer.add("sub", g)
    outer.add("floor", box(2, 2, 0.1).move(0, 0, -0.2))
    assert not contacts(outer).interference  # allowance inherited by the parent
    assert expect(outer, touching=[("sub/peg*", "sub/plate")])
    assert gap(g, box(0.1).move(3, 0, 0), 5.0) > 2.0


def test_surface_queries_and_features():
    hull = sphere(0.5) | box(1, 0.4, 0.4)
    a = surface_anchor(hull, face="top", u=0.0, v=0.0)
    assert abs(a.pos[2] - 0.5) < 0.02
    p = pocket(hull, circle(0.05), at="top", depth=0.02)
    assert p.volume < hull.volume
    with diag.capture() as log:
        pocket(box(1), circle(0.05), at=Anchor.make((5, 0, 0), "+x"), depth=0.01)
    assert any("removed nothing" in w for w in log)
    c = pocket(sphere(0.5), rect(0.2, 0.2), at="front", depth=0.01, conform=True)
    assert c.volume < sphere(0.5).volume
    r = rays(sphere(0.5), np.array([[0, -2, 0], [0, -2, 0.3]]), np.array([[0, 1, 0]]))
    assert r["hit"].all() and np.allclose(np.linalg.norm(r["point"], axis=1), 0.5, atol=0.01)
    cp = closest_point(box(1), np.array([[0, 0, 2.0]]))
    assert abs(cp["dist"][0] - 1.5) < 1e-6
    pts, nrm = surface_sample(sphere(1), 100, seed=1)
    assert np.allclose(np.linalg.norm(pts, axis=1), 1, atol=0.03)


def test_natural_scatter_and_regularity():
    terr = heightfield(lambda x, y: 0.1 * np.sin(x), size=(10, 10), res=32)
    m, info = scatter(terr, 120, seed=2, return_info=True)
    assert len(m) == 120 and rand.regularity(info["points"])["R"] < 0.95
    m2, info2 = scatter(terr, 60, process="poisson", min_dist=0.6, seed=3, return_info=True)
    assert rand.regularity(info2["points"])["R"] > 1.2
    assert info["scales"].std() > 0.05
    s = rand.power_law(1000, 0.01, 1.0, 2.3, seed=1)
    assert np.median(s) < 0.03 and s.max() > 0.3


def test_damage_tools():
    blk = chamfer_box(0.6, 0.4, 0.3, 0.004).material("stone")
    c = chip_edges(blk, density=10, size=(0.006, 0.05), seed=3)
    assert c.volume < blk.volume and c.stats()["manifold"]
    w = wear_edges(c, 0.004, seed=1, refine=0.03)
    assert w.stats()["manifold"]
    k = crack(blk, start=(-0.1, -0.2, 0.15), direction=(1, 0, 0), length=0.3, width=0.006, depth=0.02, seed=2)
    assert k.volume < blk.volume
    pnt = paint(sphere(0.5).material("stone"), lambda p: p[:, 2] > 0.2, material("foliage", name="moss"))
    assert {m.name for m in pnt.materials} >= {"stone", "moss"}
    d = dent(cylinder(0.1, 0.2).refine_to_length(0.01), (0.1, 0, 0.1), 0.04, 0.008)
    assert d.volume < cylinder(0.1, 0.2).volume
    j = jitter_transforms([np.eye(4)] * 5, pos=0.01, rot=2, seed=1)
    assert not np.allclose(j[0], j[1])


def test_naturalness_flags():
    g = Group("rows")
    for i in range(10):
        g.add(f"b{i}", box(0.2).move(i * 0.5, 0, 0))
    n = naturalness(g, organic=True)
    assert any("identical scale" in f for f in n["flags"])
    assert naturalness(sphere(0.5), organic=True)["symmetry_xy"]


def test_image_tools(tmp_path):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (400, 600), "white")
    d = ImageDraw.Draw(im)
    d.polygon([(150, 550), (250, 550), (230, 100), (170, 100)], fill="black")
    p = tmp_path / "s.png"
    im.save(p)
    g = ref_grid(p, tmp_path / "g.png")
    assert g.exists()
    sh = trace_image(p, height=1.0, mode="dark")
    assert abs(sh.size[1] - 1.0) < 1e-6 and abs(sh.size[0] - 100 / 450) < 0.02
    model = extrude(sh, height=0.1, plane="xz", center=True)
    r = match_view(model, p, view={"azimuth": 0, "elevation": 0}, mode="dark", out=tmp_path / "m.png")
    assert r.iou > 0.9


def test_sdf_extrude_and_union_culling():
    s = sdf.extrude(rect(0.16, 0.1, corner_radius=0.03), 0.04, round=0.012).mesh(voxel=0.003)
    assert abs(s.size[2] - 0.04) < 0.003
    caps = [sdf.capsule((i * 0.1, 0, 0), (i * 0.1, 0, 0.3), 0.02) for i in range(20)]
    u = sdf.union(*caps).mesh(voxel=0.01)
    assert u.num_components == 20


def test_sweep_dome_sampling():
    dome = sweep(circle(0.1), line((0, 0, 0), (0, 0, 1)), scale=lambda t: np.sqrt(np.clip(1 - t ** 2, 0, 1)) + 1e-3)
    assert abs(dome.volume - 2 / 3 * math.pi * 0.01) < 0.002


def test_self_use_guard(tmp_path):
    import ag3nd.workspace as ws
    (tmp_path / "ag3nd.toml").write_text("")
    (tmp_path / "pieces").mkdir()
    (tmp_path / "pieces" / "loop.py").write_text("from ag3nd import *\n@piece()\ndef loop(a=1):\n    return use('loop', a=2)\n")
    pr = ws.project(tmp_path)
    with pytest.raises(GeomError):
        pr.build("loop")
    ws._PROJECT = None
