"""Fixes from the job reports (round of 0.6.0a1 jobs): export shading of moved copies, group pivots, rest-hidden
nodes in renders, beauty views, zebra, check notes, clip interp, module gating, measure/ray, loft correspondence,
fillet micro-edges, stale dependency outputs, prompt composition."""
import json
import subprocess
import sys

import numpy as np
import pytest

import ag3nd.workspace as ws
from ag3nd import *
from ag3nd.anim import Clip, flipbook, rest_visible
from ag3nd.export import glb_view, read_glb


def _smooth_tris(path) -> int:
    js, b = read_glb(path)
    n = 0
    for m in js["meshes"]:
        for pr in m["primitives"]:
            acc = js["accessors"]
            P = np.frombuffer(glb_view(js, b, acc[pr["attributes"]["POSITION"]]["bufferView"]), np.float32).reshape(-1, 3)
            N = np.frombuffer(glb_view(js, b, acc[pr["attributes"]["NORMAL"]]["bufferView"]), np.float32).reshape(-1, 3)
            I = np.frombuffer(glb_view(js, b, acc[pr["indices"]]["bufferView"]), np.uint32).reshape(-1, 3)
            fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            dev = np.max([1 - np.abs(np.sum(N[I[:, k]] * fn, axis=1)) for k in range(3)], axis=0)
            n += int((dev > 1e-3).sum())
    return n


def test_shade_flat_on_a_moved_copy_exports_flat(tmp_path):
    """rotate() makes an instance copy of the unrotated base; its shade_flat() must reach the export."""
    s = (cylinder(0.05, 0.3, segments=16) - box(0.2, 0.02, 0.05).move(0, 0, 0.15)).rotate(x=90).shade_flat()
    export_glb(s, tmp_path / "f.glb")
    assert _smooth_tris(tmp_path / "f.glb") == 0
    export_glb(Group("g").add("a", s).add("b", s.move(0.2, 0, 0)), tmp_path / "g.glb")
    js, _ = read_glb(tmp_path / "g.glb")
    assert len(js["meshes"]) == 1 and _smooth_tris(tmp_path / "g.glb") == 0     # still one shared mesh


def test_moved_group_keeps_its_pivot(tmp_path):
    hinge = Group("hinge").add("plate", box(0.2, 0.1, 0.5).move(0.1, 0, 0.25))
    g = Group("rig").add("hinge", hinge.move(1, 0, 0))
    assert np.allclose(g.children[0].matrix[:3, 3], (1, 0, 0)) and g.children[0].obj is hinge
    g.animate(Clip("turn").rotate("hinge", [(0, 0), (1, 90)], axis="z"))
    lint = []
    export_glb(g, tmp_path / "h.glb", lint=lint)
    assert not lint
    bb = g.pose("turn", 1.0).bbox
    assert np.allclose([bb.min[0], bb.max[1]], [0.95, 0.2], atol=1e-6)      # turned about x=1, not the origin
    mated = hinge.mate("bottom", to=box(1, 1, 0.1).anchor("top"))
    g2 = Group("r2").add("hinge", mated)
    assert g2.children[0].obj is hinge                                       # mate() keeps the frame too
    edited = hinge.move(2, 0, 0)
    edited.add("knob", sphere(0.02))
    g3 = Group("r3").add("h", edited)
    assert np.allclose(g3.children[0].matrix, np.eye(4)) and len(g3.children[0].obj.children) == 2


def test_rest_hidden_nodes_are_not_rendered():
    fb = flipbook([sphere(0.1), sphere(0.1).move(1, 0, 0), sphere(0.1).move(2, 0, 0)], fps=3)
    assert [c.name for c in rest_visible(fb).children] == ["frame_000"]
    from ag3nd.render import _collect
    assert len(_collect(rest_visible({"fb": fb}), None)) == 1
    img = render(fb, views=["front"], size=96)
    assert img.size[0] > 0


def test_beauty_named_views():
    from ag3nd.beauty import _named_view
    assert _named_view("front") == {"azimuth": 0.0, "elevation": 0.0, "fov": 30.0}
    assert round(_named_view("right")["azimuth"]) == 90 and round(_named_view("iso")["azimuth"]) == 45
    assert _named_view("top")["elevation"] == 89.5 and _named_view("az180el0")["azimuth"] == 180
    with pytest.raises(GeomError):
        _named_view("sideways")


def test_zebra_render():
    img = render(sphere(0.1, segments=48), views=["iso"], color_by="zebra", size=128)
    a = np.asarray(img.convert("L"), float)
    assert a.min() < 40 and a.max() > 215                                    # black and white stripes


def test_check_notes_and_clip_interp():
    from ag3nd.probe import capture_checks
    with capture_checks() as c:
        check("seat height", 0.28)
        check("joint", "sphere in sleeve")
    assert float(c[0]["got"]) == 0.28 and c[0]["expected"] == "(note)" and c[0]["ok"] and c[1]["got"] == "sphere in sleeve"
    with pytest.raises(GeomError):
        Clip("x").rotate("a", [(0, 0), (1, 90)], interp="cubic")


def test_irregular_with_stylized(monkeypatch):
    monkeypatch.setenv("AG3ND_MODULES", "stylized")
    irregular(box(1, 1, 1), 0.01)
    monkeypatch.setenv("AG3ND_MODULES", "")
    with pytest.raises(GeomError, match="damage or stylized"):
        irregular(box(1, 1, 1), 0.01)
    with pytest.raises(GeomError, match="runs Blender"):
        beauty(box(1, 1, 1), "x.png")                                        # jobs never run Blender
    monkeypatch.delenv("AG3ND_MODULES")
    assert beauty.__ag3nd_module__ == "blender"                              # framework development still can


def test_measure_and_ray_accept_shapes():
    assert measure(box(1, 1, 1), box(1, 1, 1).move(3, 0, 0)) == pytest.approx(2.0)
    assert measure((0, 0, 0), (3, 4, 0)) == pytest.approx(5.0)
    hits = ray({"a": box(1, 1, 1)}, (0, 0, 5), (0, 0, -1))
    assert hits and hits[0].dist == pytest.approx(4.5)


def test_loft_keeps_correspondence():
    sq = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float) * 0.05
    sk = np.array([(-1.4, -0.6), (1.4, -0.6), (0.6, 1.4), (-0.6, 1.4)]) * 0.05
    s = loft([sq, sk, sq], heights=[0, 0.1, 0.2], resample=False, smooth=False)
    assert s.num_tris == 20
    with pytest.raises(GeomError):
        loft([sq, np.vstack([sk, sk[:1] * 0.5])], heights=[0, 0.1], resample=False)


def test_fillet_leaves_no_micro_edges():
    s = polygon([(0, 0), (0.012, 0), (0.006, 0.009)]).fillet(0.0012, concave=False)
    for c in s.polygons():
        e = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
        assert e.min() > 1e-5
    offset_stack(s, [(0, 0), (0.001, 0.0007)])


def test_build_refreshes_rebuilt_dependency_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ag3nd.toml").write_text("")
    (tmp_path / "pieces").mkdir()
    (tmp_path / "pieces" / "leg.py").write_text("from ag3nd import *\n@piece\ndef leg(h=0.4):\n    return cylinder(0.02, h)\n")
    (tmp_path / "pieces" / "stool.py").write_text("from ag3nd import *\n@piece\ndef stool():\n"
                                                  "    return Group('stool').add('leg', use('leg'))\n")
    run = lambda *a: subprocess.run([sys.executable, "-m", "ag3nd.cli", *a], cwd=tmp_path, capture_output=True, text=True)
    assert run("build", "leg", "--no-preview").returncode == 0
    k0 = (tmp_path / "build" / "leg" / "card.yaml").read_text().split("piece: ")[1].split()[0]
    (tmp_path / "pieces" / "leg.py").write_text("from ag3nd import *\n@piece\ndef leg(h=0.4):\n    return cylinder(0.03, h)\n")
    r = run("build", "stool", "--no-preview")
    assert r.returncode == 0 and "refreshed build/ outputs of 1 rebuilt dependency" in r.stderr
    k1 = (tmp_path / "build" / "leg" / "card.yaml").read_text().split("piece: ")[1].split()[0]
    assert k0 != k1
