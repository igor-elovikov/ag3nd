"""build123d (B-rep) in ag3nd: tessellation into Solids/Meshes, assemblies, anchors, units, pieces that return
build123d shapes and use_brep for the exact shape in other pieces."""
import build123d as bd
import numpy as np
import pytest

import ag3nd.workspace as ws
from ag3nd import *


def _filleted_box():
    with bd.BuildPart() as p:
        bd.Box(0.1, 0.06, 0.02)
        bd.fillet(p.edges().filter_by(bd.Axis.Z), 0.005)
    return p


def test_from_brep_solid_and_mesh():
    p = _filleted_box()
    s = from_brep(p, material="aluminum")
    assert isinstance(s, Solid) and s.stats()["manifold"] and s.materials[0].name == "aluminum"
    assert np.allclose(s.bbox.size, (0.1, 0.06, 0.02), atol=1e-6)
    assert abs(s.volume - p.part.volume) / p.part.volume < 0.01
    c = bd.Cylinder(0.02, 0.05)
    n = [from_brep(c, tolerance=0.01, angular_tolerance=a).num_tris for a in (0.5, 0.2, 0.05, 0.5)]
    assert n[0] < n[1] < n[2] and n[3] == n[0]          # follows the tolerance every time (no stale OCC mesh)
    m = from_brep(p, mesh=True)
    assert isinstance(m, Mesh) and m.normals is not None and len(m.normals) == len(m.verts)
    mm = from_brep(bd.Box(100, 50, 20), units="mm")
    assert np.allclose(mm.bbox.size, (0.1, 0.05, 0.02))


def test_assembly_colours_and_anchors():
    a = bd.Box(0.02, 0.02, 0.02)
    a.label, a.color = "body", bd.Color(0.8, 0.1, 0.1)
    b = bd.Cylinder(0.005, 0.03).moved(bd.Location((0.03, 0, 0)))
    b.label = "pin"
    g = from_brep(bd.Compound(label="kit", children=[a, b]).moved(bd.Location((0, 0, 0.1))))
    assert isinstance(g, Group) and g.name == "kit" and g.names() == ["body", "pin"]
    assert np.allclose(g.child("pin").bbox.center, (0.03, 0, 0.1), atol=1e-6)
    assert g.child("body").materials[0].color[0] == pytest.approx(0.8, abs=0.02)
    top = brep_anchor(bd.Box(0.1, 0.1, 0.1).faces().sort_by(bd.Axis.Z)[-1])
    assert np.allclose(top.pos, (0, 0, 0.05)) and np.allclose(top.normal, (0, 0, 1))
    axle = brep_anchor(bd.Cylinder(0.01, 0.1).edges().filter_by(bd.GeomType.CIRCLE)[0])
    assert np.allclose(np.abs(axle.normal), (1, 0, 0)) or np.allclose(np.abs(axle.normal), (0, 1, 0))


def test_pieces_return_brep_and_use_brep(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ag3nd.toml").write_text("")
    (tmp_path / "pieces").mkdir()
    (tmp_path / "pieces" / "housing.py").write_text('''import build123d as bd
from ag3nd import *
@piece
def housing(w=0.12):
    with bd.BuildPart() as p:
        bd.Box(w, 0.08, 0.04)
        bd.fillet(p.edges().filter_by(bd.Axis.Z), 0.008)
        bd.offset(amount=-0.002, openings=p.faces().sort_by(bd.Axis.Z)[-1])
    return p.part
''')
    (tmp_path / "pieces" / "device.py").write_text('''import build123d as bd
from ag3nd import *
@piece
def device():
    shell = use_brep("housing")
    port = bd.Pos(0.06, 0, 0.01) * bd.Cylinder(0.006, 0.03, rotation=(0, 90, 0))
    knob = cylinder(0.01, 0.012).move(0, 0, 0.04).material("rubber")
    return Group("device").add("housing", from_brep(shell - port)).add("knob", knob)
''')
    ws._PROJECT = None
    pr = ws.project(tmp_path)
    try:
        g, card = pr.build("housing")
        assert isinstance(g, Solid) and card["stats"]["manifold"] and "use_brep('housing')" in card["brep"]
        d, c2 = pr.build("device")
        assert d.names() == ["housing", "knob"] and [x["name"] for x in c2["deps"]] == ["housing"]
        assert d.child("housing").volume < g.volume                       # the CAD port was cut
        ws._PROJECT = None
        g2, card2 = ws.project(tmp_path).build("housing")                  # cached: same geometry
        assert card2["geometry_hash"] == card["geometry_hash"]
        assert isinstance(use_brep("housing"), bd.Shape)
        with pytest.raises(GeomError, match="has no B-rep"):
            use_brep("device")
    finally:
        ws._PROJECT = None
