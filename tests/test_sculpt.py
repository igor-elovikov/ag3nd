"""0.5: remesh, soft transforms, falloff/geodesic weights, local smoothing, surface-noise critique."""
import numpy as np
import pytest

import ag3nd as a
from ag3nd import masks as mk
from ag3nd import sdf


def _blob():
    return (sdf.sphere(0.1).smooth_union(sdf.capsule((0, 0, 0), (0.15, 0, 0.05), 0.04), 0.04)).mesh(voxel=0.006)


@pytest.mark.parametrize("backend", ["auto", "builtin"])
def test_remesh_even_triangles_same_surface(backend):
    s = _blob()
    r = a.remesh(s, edge=0.008, backend=backend)
    q = a.mesh_quality(r)
    assert q["slivers"] < 0.01 and q["min_angle_p5"] > 30 and q["valence6"] > 0.6 and q["edge_cv"] < 0.25
    assert abs(r.volume - s.volume) < 0.01 * s.volume


@pytest.mark.parametrize("backend", ["auto", "builtin"])
def test_remesh_keeps_creases_and_materials(backend):
    box = a.remesh(a.box(0.4, 0.3, 0.2), edge=0.03, backend=backend)
    assert np.allclose(box.bbox.size, [0.4, 0.3, 0.2], atol=1e-6) and abs(box.volume - 0.024) < 1e-6
    painted = a.paint(a.sphere(0.2, segments=48).material("skin", color=(0.8, 0.6, 0.5)),
                      sdf.sphere(0.12).move(0.15, 0, 0.1), a.material("spot", color=(0.9, 0.9, 0.8)))
    r = a.remesh(painted, edge=0.02, backend=backend)
    assert {m.name for m in r.materials} == {"skin", "spot"}


def test_remesh_open_mesh_and_tint():
    disk = a.triangulate(a.circle(0.2), spacing=0.03)
    r = a.remesh(disk, edge=0.015)
    assert abs(r.bbox.size[0] - 0.4) < 1e-3 and a.mesh_quality(r)["slivers"] < 0.01
    t = a.tint(a.sphere(0.2, segments=32), mk.height(0, 0.2), (1, 0, 0), strength=1.0, detail=False)
    rt = a.remesh(t, edge=0.02)
    m = rt.to_mesh()
    top = m.verts[:, 2] > 0.15
    assert m.tint is not None and m.tint[top, 3].mean() > 0.6


def test_soft_transforms():
    s = a.remesh(a.sphere(0.1, segments=48), edge=0.006)
    moved = a.soft(s, mk.falloff((0, -0.1, 0), 0.05), move=(0, -0.03, 0))
    assert moved.bbox.min[1] < -0.125 and abs(moved.bbox.max[1] - 0.1) < 1e-3       # only the front moved
    inflated = a.soft(s, mk.falloff((0.1, 0, 0), 0.04), inflate=0.01)
    assert inflated.bbox.max[0] > 0.108
    leaned = a.soft(s, mk.height(0.0, 0.1), rotate=((1, 0, 0), 25), pivot=(0, 0, 0))
    assert leaned.volume > 0.9 * s.volume
    scaled = a.soft(s, 1.0, scale=1.5, pivot=(0, 0, 0))
    assert abs(scaled.bbox.size[0] - 0.3) < 2e-3
    T = np.eye(4)
    T[:3, 3] = (1, 0, 0)
    g = a.Group("g")
    g.add("b", s, at=T)
    gg = a.soft(g, mk.falloff((1, -0.1, 0), 0.05), move=(0, -0.03, 0))
    assert gg.bbox.min[1] < -0.125 and abs(gg.bbox.center[0] - 1.0) < 0.01


def test_soft_warns_on_folds():
    from ag3nd import diag
    s = a.remesh(a.sphere(0.1, segments=32), edge=0.01)
    with diag.capture() as w:
        a.soft(s, mk.falloff((0, -0.1, 0), 0.01, profile="constant"), move=(0, 0.25, 0))
    assert any("folded" in x for x in w)


def test_soft_interior_falloff_warns_and_normalizes():
    from ag3nd import diag
    s = a.remesh(a.sphere(0.1, segments=32), edge=0.01)
    w = mk.falloff((0, 0, 0), 0.13)                      # centred inside: ~0.14 on the surface
    with diag.capture() as log:
        weak = a.soft(s, w, scale=(1.14, 1, 1))
    assert any("peaks at" in x for x in log)
    assert weak.bbox.size[0] / s.bbox.size[0] < 1.05
    full = a.soft(s, w, scale=(1.14, 1, 1), normalize=True)
    assert abs(full.bbox.size[0] / s.bbox.size[0] - 1.14) < 0.01
    with diag.capture() as log:
        same = a.soft(s, mk.falloff((1, 0, 0), 0.1), move=(0, 0, 1))
    assert same is s and any("weight is 0" in x for x in log)


def test_density_remesh_hits_budget_on_dense_input():
    from ag3nd import sdf
    m = sdf.smooth_union(sdf.box((0.3, 0.2, 0.15)), sdf.sphere(0.12), k=0.04).mesh(voxel=0.0025, reduce=0)
    assert m.num_tris > 60_000
    r = a.remesh(m, tris=1500, density=mk.falloff((0.15, 0, 0.1), 0.1), ratio=2.5)
    assert 1200 < r.num_tris < 1900
    g = a.Group("g")
    g.add("m", m)
    rg = a.remesh(g, tris=1500, density=mk.falloff((0.15, 0, 0.1), 0.1), ratio=2.5)
    leaf = rg.flatten()[0][1]
    assert 1200 < leaf.num_tris < 1900


def test_remesh_warns_on_collapsed_thin_parts_and_fidelity():
    from ag3nd import diag, sdf
    blade = sdf.box((0.05, 0.003, 0.04), round=0.0012).mesh(voxel=0.0003)
    with diag.capture() as log:
        bad = a.remesh(blade, tris=160)
    assert any("faces away" in x for x in log)
    fb = a.surface_fidelity(bad, blade)
    with diag.capture() as log:
        good = a.remesh(blade, edge=0.001)
    assert not any("faces away" in x for x in log)
    fg = a.surface_fidelity(good, blade)
    assert fb["flipped"] > 0.1 and fg["flipped"] < 0.01 and fg["normal_rms"] < fb["normal_rms"] / 4
    box = a.box(0.2, 0.1, 0.05)
    assert a.surface_fidelity(a.remesh(box, tris=500), box)["normal_rms"] < 1.0      # creases kept: exact


def test_geodesic_does_not_leak_across_gaps():
    u = (a.box(0.2, 0.06, 0.01).move(0.1, 0, 0.0125) | a.box(0.2, 0.06, 0.01).move(0.1, 0, -0.0125)
         | a.box(0.01, 0.06, 0.035).move(0.005, 0, 0))
    u = a.remesh(u, edge=0.004)
    src = np.array([[0.18, 0.0, 0.0175]])
    other = np.array([[0.18, 0.0, -0.0175]])
    assert mk.geodesic(u, src, 0.06)(other, np.array([[0, 0, -1.0]]))[0] == 0
    assert mk.falloff(src, 0.06)(other, None)[0] > 0.2
    assert mk.geodesic(u, src, 0.06)(np.array([[0.16, 0, 0.0175]]), np.array([[0, 0, 1.0]]))[0] > 0.4
    strip = mk.falloff(a.Polyline([(0, 0, 0), (1, 0, 0)]), 0.1)
    assert strip(np.array([[0.5, 0.05, 0]]), None)[0] > 0.3


def test_local_relax_and_surface_noise():
    from ag3nd.critique import critique_report, surface_noise
    lumpy = a.remesh(sdf.sphere(0.2).mesh(voxel=0.02), edge=0.01)
    clean = a.remesh(a.sphere(0.2, segments=64), edge=0.01)
    n_l, n_c = surface_noise(lumpy)[0]["rms"], surface_noise(clean)[0]["rms"]
    assert n_l > 1.5 > 1.0 > n_c
    smooth = a.relax(lumpy, 30)
    assert surface_noise(smooth)[0]["rms"] < 0.6 * n_l
    local = a.relax(lumpy, 30, weight=mk.falloff((0.2, 0, 0), 0.08))
    from scipy.spatial import cKDTree
    before = lumpy.to_mesh().weld(1e-9).verts
    after = local.to_mesh().weld(1e-9).verts
    d, _ = cKDTree(before).query(after)
    assert d[after[:, 0] < -0.1].max() < 1e-9 and d.max() > 1e-4      # only the weighted region moved
    assert "surface noise" in critique_report(lumpy)


def test_remesh_density_and_adaptive_keep_the_budget():
    creature = (sdf.sphere(0.15).smooth_union(sdf.capsule((0, 0, 0), (0.5, 0, 0.05), 0.06), 0.05)
                .smooth_union(sdf.sphere(0.08).move(0.55, 0, 0.08), 0.04)).mesh(voxel=0.005)
    head = np.array([0.55, 0, 0.08])

    def lens(r):
        m = r.to_mesh().weld(1e-9)
        E = np.concatenate([m.tris[:, [0, 1]], m.tris[:, [1, 2]], m.tris[:, [2, 0]]])
        mid = (m.verts[E[:, 0]] + m.verts[E[:, 1]]) / 2
        L = np.linalg.norm(m.verts[E[:, 0]] - m.verts[E[:, 1]], axis=1)
        near = np.linalg.norm(mid - head, axis=1) < 0.1
        return L[near].mean(), L[~near].mean()
    r = a.remesh(creature, tris=6000, density=mk.falloff(head, 0.15), ratio=3.0)
    near, far = lens(r)
    assert far / near > 1.5 and abs(r.num_tris - 6000) < 900 and a.mesh_quality(r)["slivers"] < 0.01
    r2 = a.remesh(creature, tris=6000, adaptive=0.7)
    near2, far2 = lens(r2)
    assert far2 / near2 > 1.15 and abs(r2.num_tris - 6000) < 900
