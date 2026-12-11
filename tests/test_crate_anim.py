"""Provenance, P() params, data pieces, per-import invalidation, animation, skins, gating."""
import json

import numpy as np
import pytest

import ag3nd.workspace as ws
from ag3nd import *
from ag3nd.anim import Clip, flipbook
from ag3nd.export import read_glb

LEG = '''from ag3nd import *
@piece
def leg(h=0.4):
    return cylinder(0.02, h).material("wood")
'''
CHAIR = '''from ag3nd import *
from ag3nd.anim import Clip
from lib.dims import SEAT
@piece
def chair(height=P(0.45, 0.3, 0.6, unit="m"), legs=P(4, choices=[3, 4])):
    g = Group("chair")
    g.add("seat", box(SEAT, SEAT, 0.03).move(0, 0, height).material("wood"))
    corners = use("lines")["corners"][:legs]
    g.add("leg", use("leg", h=height), at=[xf.move(x, y, 0) for x, y in corners])
    door = Group("door").add("panel", box(0.3, 0.02, 0.5).move(0.15, 0, 0.25))
    g.add("door", door, at=xf.move(-0.2, -0.25, 0))
    g.animate(Clip("open").rotate("door", [(0, 0), (1, 90)], axis="z"))
    return g
'''
LINES = '''from ag3nd import *
import numpy as np
@piece
def lines():
    return {"corners": np.array([[x, y] for x in (-0.18, 0.18) for y in (-0.18, 0.18)]),
            "rail": spline([(0, 0, 0), (0.2, 0.1, 0), (0.4, 0, 0)]), "seat": 0.4, "tag": "v1"}
'''
STOOL = '''from ag3nd import *
@piece
def stool():
    return use("leg", h=0.3)
'''


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ag3nd.toml").write_text('units = "m"\n')
    (tmp_path / "pieces").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "dims.py").write_text("SEAT = 0.4\n")
    for nm, src in (("leg", LEG), ("chair", CHAIR), ("lines", LINES), ("stool", STOOL)):
        (tmp_path / "pieces" / f"{nm}.py").write_text(src)
    ws._PROJECT = None
    pr = ws.project(tmp_path)
    yield pr
    ws._PROJECT = None


def test_provenance_tags_in_export(proj, tmp_path):
    g, card = proj.build("chair")
    leg_key = proj.key("leg", {"h": 0.45})
    export_glb(g, tmp_path / "c.glb")
    js, _ = read_glb(tmp_path / "c.glb")
    tags = {n["name"]: n.get("extras", {}).get("piece") for n in js["nodes"]}
    assert tags["leg_0"] == leg_key and tags["leg_3"] == leg_key
    assert tags["seat"] is None and tags["chair"] == proj.key("chair", proj.resolve_params(proj.load_def("chair"), {}))
    assert len(js["meshes"]) == 3      # seat, leg (instanced 4x), door panel


def test_param_specs_coercion_and_warnings(proj):
    _, card = proj.build("chair", {"height": 0.5})
    assert card["param_specs"]["height"]["min"] == 0.3
    assert card["param_specs"]["legs"]["choices"] == [3, 4]
    d = proj.load_def("chair")
    assert proj.resolve_params(d, {"height": 1})["height"] == 1.0          # int -> float like the default
    assert proj.key("chair", proj.resolve_params(d, {"height": 1})) == \
        proj.key("chair", proj.resolve_params(d, {"height": 1.0}))
    with pytest.raises(GeomError):
        proj.resolve_params(d, {"legs": 5})
    _, c2 = proj.build("chair", {"height": 0.7})
    assert any("outside its range" in w for w in c2.get("warnings", []))


def test_param_sweep(proj):
    rows = param_sweep("chair", samples=2)
    assert len(rows) >= 4 and all(r["ok"] for r in rows)
    assert {r["params"].get("height") for r in rows} >= {0.3, 0.6}


def test_data_piece_roundtrip(proj):
    d, card = proj.build("lines")
    assert card["type"] == "data" and "geometry_hash" in card
    assert isinstance(d["corners"], np.ndarray) and d["corners"].shape == (4, 2)
    assert abs(d["rail"].length - card_len(d["rail"])) < 1e-12
    d["tag"] = "changed"                    # use() returns copies
    d2, _ = proj.build("lines")
    assert d2["tag"] == "v1"
    ws._PROJECT = None
    d3, _ = ws.project(proj.root).build("lines")   # loaded from the JSON cache
    assert np.allclose(d3["corners"], d2["corners"]) and abs(d3["rail"].length - d2["rail"].length) < 1e-9


def card_len(c):
    return c.length


def test_lib_invalidation_per_import(proj):
    k = {n: proj.key(n, proj.resolve_params(proj.load_def(n), {})) for n in ("chair", "leg")}
    (proj.root / "lib" / "dims.py").write_text("SEAT = 0.41\n")
    p2 = ws.Project(proj.root)
    assert p2.key("leg", {"h": 0.4}) == k["leg"]
    assert p2.key("chair", p2.resolve_params(p2.load_def("chair"), {})) != k["chair"]
    _, card = proj.build("chair")
    assert card["imports"] == ["lib/dims.py"]


def test_clip_pose_and_export(tmp_path):
    g = Group("box")
    g.add("lid", Group("lid").add("plate", box(0.4, 0.4, 0.02).move(0, 0.2, 0.01)), at=xf.move(0, -0.2, 0.3))
    g.add("base", box(0.4, 0.4, 0.3).move(0, 0, 0.15))
    g.animate(Clip("open").rotate("lid", [(0, 0), (1, 100)], axis="x"))
    assert g.clip_names() == ["open"]
    rest_top = g.child("lid").bbox.max[2]
    posed = g.pose("open", 1.0)
    assert posed.child("lid").bbox.max[2] > rest_top + 0.3      # lid swung up about its hinge
    lint = []
    export_glb(g, tmp_path / "b.glb", lint=lint)
    js, _ = read_glb(tmp_path / "b.glb")
    a = js["animations"][0]
    assert a["name"] == "open" and len(a["channels"]) == 3 and a["extras"]["duration"] == 1.0
    lid = next(n for n in js["nodes"] if n["name"] == "lid")
    assert "matrix" not in lid and "rotation" in lid
    assert not lint
    # cache round trip keeps clips
    from ag3nd import serialize
    serialize.save(g, tmp_path / "g.npz")
    g2 = serialize.load(tmp_path / "g.npz")
    assert g2.clip_names() == ["open"] and np.allclose(g2.pose("open", 0.5).bbox.max, g.pose("open", 0.5).bbox.max)


def test_pivot_lint(tmp_path):
    g = Group("bad").add("arm", box(0.1, 0.1, 0.1).move(1, 0, 0))
    g.animate(Clip("spin").rotate("arm", [(0, 0), (1, 90)]))
    lint = []
    export_glb(g, tmp_path / "x.glb", lint=lint)
    assert any("pivot" in x for x in lint)


def test_skin_pose_and_export(tmp_path):
    arm = Group("arm")
    arm.add("upper", Group("upper").add("lower", Group("lower"), at=xf.move(0, 0, 0.3)))
    tube = cylinder(0.03, 0.6, segments=16).to_mesh()
    arm.add("skin", Mesh(tube.verts, tube.tris))
    arm.skin("skin", ["upper", "upper/lower"])
    arm.animate(Clip("bend").rotate("upper/lower", [(0, 0), (1, 90)], axis="x"))
    bent = arm.pose("bend", 1.0).child("skin").bbox
    assert bent.max[2] < 0.45 and bent.size[1] > 0.2
    export_glb(arm, tmp_path / "a.glb")
    js, _ = read_glb(tmp_path / "a.glb")
    sk_node = next(i for i, n in enumerate(js["nodes"]) if "skin" in n)
    assert sk_node in js["scenes"][0]["nodes"]                 # skinned meshes sit at the scene root
    prim = js["meshes"][js["nodes"][sk_node]["mesh"]]["primitives"][0]
    assert "JOINTS_0" in prim["attributes"] and "WEIGHTS_0" in prim["attributes"]


def test_flipbook():
    fb = flipbook([sphere(0.1 + 0.02 * i) for i in range(4)], fps=4)
    assert [c.name for c in fb.pose("cycle", 0.6).children] == ["frame_002"]
    assert [c.name for c in fb.pose("cycle", 0.0).children] == ["frame_000"]


def test_module_gating(monkeypatch):
    from ag3nd._modules import filter_markdown
    monkeypatch.setenv("AG3ND_MODULES", "sculpt")
    with pytest.raises(GeomError, match="disabled for this job"):
        chip_edges(box(1, 1, 1))
    assert remesh.__ag3nd_module__ == "remesh"
    text, hidden = filter_markdown("# A\n## Dmg\n<!-- module: damage -->\nchips\n## Sc\n<!-- module: sculpt -->\nsoft\n## B\nb\n")
    assert "chips" not in text and "soft" in text and "b" in text and hidden == ["damage"]
    monkeypatch.delenv("AG3ND_MODULES")
    text, hidden = filter_markdown("## Dmg\n<!-- module: damage -->\nchips\n")
    assert "chips" in text and not hidden


def test_skin_weights_survive_normal_splits(tmp_path):
    """A box mesh splits every corner for flat normals: each exported vertex must keep its own vertex's weights."""
    from ag3nd.export import glb_view
    g = Group("rig")
    g.add("top", Group("top"), at=xf.move(0, 0, 0.5))
    m = box(0.2, 0.2, 1.0).move(0, 0, 0.5).to_mesh()
    m = Mesh(m.verts, m.tris)                                   # no normals: the export computes (and splits) them
    g.add("body", m)
    w = np.where(m.verts[:, 2:3] > 0.5, [[0.0, 1.0]], [[1.0, 0.0]])
    g.add("base", Group("base"))
    g.skin("body", ["base", "top"], weights=w)
    export_glb(g, tmp_path / "s.glb")
    js, b = read_glb(tmp_path / "s.glb")
    node = next(n for n in js["nodes"] if "skin" in n)
    prim = js["meshes"][node["mesh"]]["primitives"][0]
    acc = js["accessors"]
    pos = np.frombuffer(glb_view(js, b, acc[prim["attributes"]["POSITION"]]["bufferView"]), np.float32).reshape(-1, 3)
    jnt = np.frombuffer(glb_view(js, b, acc[prim["attributes"]["JOINTS_0"]]["bufferView"]), np.uint16).reshape(-1, 4)
    wts = np.frombuffer(glb_view(js, b, acc[prim["attributes"]["WEIGHTS_0"]]["bufferView"]), np.float32).reshape(-1, 4)
    assert len(pos) == len(jnt) == 24                           # 8 corners x 3 faces
    top = pos[:, 1] > 0.5                                       # world Y-up: height is glTF y
    main = jnt[np.arange(len(jnt)), wts.argmax(1)]
    assert np.all(main[top] == 1) and np.all(main[~top] == 0)
