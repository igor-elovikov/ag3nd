"""0.4: surface painting (masks, paint, tint), cameras and photo matching."""
import json
import struct

import numpy as np
import pytest
from PIL import Image

import ag3nd as a
from ag3nd import masks as mk


def test_paint_follows_mask_contour_exactly():
    c = a.cylinder(0.3, 0.8).material("paint", color=(0.2, 0.4, 0.7))
    p = a.paint(c, a.sdf.sphere(0.25).move(0.3, 0, 0.4), "rust")
    assert {m.name for m in p.materials} == {"paint", "rust"}
    assert abs(p.volume - c.volume) < 1e-9 * 1e3          # painting never changes the geometry
    assert p.num_tris < c.num_tris + 8000                   # default budget
    m = p.to_mesh()
    rust = m.tris[np.array([m.mats[i].name == "rust" for i in m.tri_mat])]
    P = m.verts[np.unique(rust)]
    d = np.linalg.norm(P - [0.3, 0, 0.4], axis=1)
    assert d.max() < 0.25 + 1e-3                           # border lies on the sphere, not on voxels


def test_paint_signed_callable_and_on_filter():
    b = a.box(1, 1, 1).material("wood")
    p = a.paint(b, lambda P: P[:, 2], "bottom")             # old contract: negative inside
    names = [m.name for m in p.materials]
    assert "bottom" in names
    q = a.paint(p, mk.facing("+z"), "moss", on="wood")      # only repaint wood
    m = q.to_mesh()
    bottom_tris = np.array([m.mats[i].name == "bottom" for i in m.tri_mat])
    assert bottom_tris.any()


def test_tint_survives_boolean_and_exports_color0(tmp_path):
    b = a.box(1, 1, 1).material("paint", color=(0.8, 0.1, 0.1))
    t = a.tint(b, mk.height(-0.5, 0.5).invert(), (0.2, 0.15, 0.1), strength=0.8)
    assert t.to_mesh().tint is not None
    r = t - a.cylinder(0.2, 2)
    assert r.to_mesh().tint is not None
    path = tmp_path / "t.glb"
    a.export(r, path)
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    js = json.loads(raw[20:20 + n])
    assert any("COLOR_0" in pr["attributes"] for me in js["meshes"] for pr in me["primitives"])


def test_masks_exposure_occlusion_curvature():
    crate = a.box(0.6, 0.6, 0.6).move(0, 0, 0.3)
    floor = a.box(2, 2, 0.05).move(0, 0, -0.025)
    g = a.Group("s"); g.add("crate", crate); g.add("floor", floor)
    occ = mk.occlusion(g, samples=48)
    v = occ(np.array([[0.31, 0, 0.02], [0, 0, 0.61]]), np.array([[1.0, 0, 0], [0, 0, 1.0]]))
    assert v[0] > 0.3 and v[1] < 0.1
    sky = mk.exposure(g, "sky", samples=48)
    s = sky(np.array([[0, 0, 0.61], [0.31, 0, 0.5]]), np.array([[0, 0, 1.0], [1.0, 0, 0]]))
    assert s[0] > 0.9 and 0.3 < s[1] < 0.7
    cur = mk.curvature(crate)
    k = cur(np.array([[0.3, 0.3, 0.6], [0, 0, 0.6]]))
    assert k[0] > 0.5 and abs(k[1]) < 0.2


def test_solve_camera_recovers_pose_and_exact_match(tmp_path):
    model = a.box(0.4, 0.3, 0.6).move(0, 0, 0.3)
    true = a.Camera.look_at((1.2, -1.6, 0.9), (0.05, 0, 0.3), size=(640, 480), fov=38, principal=(300, 260))
    pts3 = np.array([[x, y, z] for x in (-0.2, 0.2) for y in (-0.15, 0.15) for z in (0, 0.6)])
    px, _ = true.project(pts3)
    cam = a.solve_camera(px, pts3, (640, 480), principal=(300, 260))
    assert cam.rms < 0.1
    assert np.linalg.norm(cam.position - true.position) < 1e-3
    img = a.render_camera(model, true)
    img.save(tmp_path / "ref.png")
    r = a.match_view(model, tmp_path / "ref.png", camera=cam)
    assert r.iou > 0.98


def test_rectify_plane_and_scan_line(tmp_path):
    im = Image.new("RGB", (400, 300), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    d.line([(100, 0), (100, 299)], fill="black", width=3)
    d.line([(250, 0), (250, 299)], fill="black", width=3)
    im.save(tmp_path / "lines.png")
    s = a.scan_line(tmp_path / "lines.png", row=150)
    centres = [r[2] for r in s["runs"]]
    assert len(centres) == 2 and abs(centres[0] - 100) < 1 and abs(centres[1] - 250) < 1
    flat = a.rectify_plane(tmp_path / "lines.png", quad=[(0, 300), (400, 300), (400, 0), (0, 0)], size_m=(4, 3),
                           px_per_m=50)
    assert flat.size == (200, 150)


def test_fit_view_finds_azimuth(tmp_path):
    model = a.box(0.8, 0.2, 0.5).move(0, 0, 0.25) | a.box(0.2, 0.6, 0.2).move(0.3, 0.2, 0.6)
    a.render(model, tmp_path / "ref.png", views=[{"azimuth": 40, "elevation": 20}], size=300, edges=False,
             grid=False, legend=False, title="")
    view, r = a.fit_view(model, tmp_path / "ref.png", fov=(None,), exclude=[(0, 0, 300, 20)])
    assert r.iou > 0.9


def test_allow_overlap_survives_use(tmp_path, monkeypatch):
    proj = tmp_path / "p"
    (proj / "pieces").mkdir(parents=True)
    (proj / "ag3nd.toml").write_text('units = "m"\n')
    (proj / "pieces" / "pair.py").write_text(
        "from ag3nd import *\n@piece\ndef pair():\n    g = Group('pair')\n    g.add('a', box(1, 1, 1))\n"
        "    g.add('b', box(1, 1, 1).move(0.5, 0, 0))\n    g.allow_overlap('a', 'b')\n    return g\n")
    (proj / "pieces" / "top.py").write_text(
        "from ag3nd import *\n@piece\ndef top():\n    return use('pair')\n")
    from ag3nd.workspace import Project
    monkeypatch.chdir(proj)
    geom, _ = Project(proj).build("top")
    assert geom.allow == [("a", "b")]


def test_per_instance_tints_keep_instancing(tmp_path):
    stone = a.box(0.3, 0.2, 0.15).material("stone", color=(0.6, 0.58, 0.55))
    mats = [a.xf.move(i * 0.35, 0, 0) for i in range(6)]
    g = a.Group("wall")
    g.add("s", stone, at=mats, tint=a.rand.tints(6, value=0.1, seed=3))
    path = tmp_path / "w.glb"
    a.export(g, path)
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    js = json.loads(raw[20:20 + n])
    pos = {pr["attributes"]["POSITION"] for me in js["meshes"] for pr in me["primitives"]}
    assert len(pos) == 1                     # one geometry shared by all six
    assert len(js["materials"]) >= 5         # but tinted materials
    from ag3nd import serialize
    serialize.save(g, tmp_path / "g.npz")
    g2 = serialize.load(tmp_path / "g.npz")
    assert g2.children[0].tint is not None
    img = a.render(g, views=["front"], size=128)
    assert img.size[0] > 0
