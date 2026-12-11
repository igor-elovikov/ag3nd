"""Polycurve profiles in sweep / sweep_surface: exact drawn vertices, matched across keyframes and f(t), smooth
interpolation, exact edge rings."""
import numpy as np
import pytest

from ag3nd import *


def section(w, h, r):
    """Closed CCW rounded section from the bottom centre: lines and arcs (9 segments with the closing line)."""
    return (Path2D((0, 0)).line_to(w / 2 - r, 0).arc_to(w / 2, r, radius=r)
            .line_to(w / 2, h - r).arc_to(w / 2 - r, h, radius=r)
            .line_to(-(w / 2 - r), h).arc_to(-w / 2, h - r, radius=r)
            .line_to(-w / 2, r).arc_to(-w / 2 + r, 0, radius=r).close())


AXIS = polyline([(0, 0, 0), (1, 0, 0)])          # profile (x, y) -> world (s, -x, y) with up="z"


def test_match_profiles_structure():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert len(match_profiles([sq])[0]) == 4                       # straight edges stay single edges
    a, b = match_profiles([section(0.4, 0.2, 0.05), section(0.6, 0.3, 0.02)])
    assert len(a) == len(b) > 9
    i = int(np.argmin(np.linalg.norm(a - (0.15, 0), axis=1)))      # the corner where the first arc starts
    assert np.allclose(a[i], (0.15, 0)) and np.allclose(b[i], (0.28, 0))
    a, b = match_profiles([section(0.4, 0.2, 0.05), section(0.6, 0.3, 0.02)], 40)
    assert len(a) == len(b) == 40
    edges = [1, 3, 1, 3, 1, 3, 1, 3, 1]
    (c,) = match_profiles([section(0.4, 0.2, 0.05)], edges)
    assert len(c) == sum(edges) and np.allclose(c[0], (0, 0)) and np.allclose(c[1], (0.15, 0))
    with pytest.raises(GeomError, match="segment counts"):
        match_profiles([section(0.4, 0.2, 0.05), sq])
    a, b = match_profiles([section(0.4, 0.2, 0.05), circle_curve(0.1)], 32, match="length")
    assert len(a) == len(b) == 32
    with pytest.raises(GeomError, match="winds the other way"):
        match_profiles([sq, sq[::-1]])


def test_sweep_keys_pass_through_every_key():
    keys = [(0, section(0.4, 0.2, 0.05)), (0.5, section(0.6, 0.35, 0.08)), (1, section(0.3, 0.15, 0.04))]
    s = sweep(keys, AXIS, up="z", mode="up")
    assert s.stats()["manifold"]
    v = np.unique(np.round(s.to_mesh().verts, 12), axis=0)
    at = v[np.abs(v[:, 0] - 0.5) < 1e-9]
    key = match_profiles([k[1] for k in keys])[1]
    got = np.column_stack([-at[:, 1], at[:, 2]])
    assert len(got) == len(key)
    assert max(np.min(np.linalg.norm(got - p, axis=1)) for p in key) < 1e-9

    def width_at(interp, t=0.25):
        w = sweep(keys, AXIS, up="z", mode="up", interp=interp, count=5).to_mesh().verts
        return np.ptp(w[np.abs(w[:, 0] - t) < 1e-9][:, 1])
    assert width_at("linear") == pytest.approx(0.5)
    assert width_at("spline") > 0.5 + 1e-3          # smooth through the middle key: it bulges past the linear blend


def test_sweep_exact_edge_rings_and_count():
    keys = [(0, section(0.4, 0.2, 0.05)), (1, section(0.3, 0.3, 0.05))]
    edges = [1, 2, 1, 2, 1, 2, 1, 2, 1]
    K, R = sum(edges), 6
    s = sweep(keys, AXIS, up="z", mode="up", samples=edges, count=R)
    assert s.stats()["manifold"]
    assert s.num_tris == 2 * K * (R - 1) + 2 * (K - 2)                # side quads + two caps, nothing else


def test_sweep_fn_open_closed_and_errors():
    s = sweep(lambda t: section(0.3 + 0.2 * t, 0.2, 0.05), spline([(0, 0, 0), (0.5, 0.2, 0.1), (1, 0, 0)]))
    assert s.stats()["manifold"]
    with pytest.raises(GeomError, match="segment counts"):
        sweep(lambda t: section(0.3, 0.2, 0.05) if t < 0.5 else [(0, 0), (1, 0), (1, 1)], AXIS)
    with pytest.raises(GeomError, match="closed profile"):
        sweep(spline([(-0.2, 0), (0, 0.1), (0.2, 0)]), AXIS)
    open_p = Path2D((-0.2, 0)).line_to(-0.1, 0.1).arc_to(0.1, 0.1, radius=0.12, cw=True).line_to(0.2, 0)
    assert sweep(open_p, AXIS).stats()["manifold"]                   # a solid closes (a copy of) the Path2D
    m = sweep_surface([(0, open_p), (1, open_p)], AXIS, count=5)
    assert isinstance(m, Mesh) and m.num_tris == 2 * 4 * (len(match_profiles([open_p], closed=False)[0]) - 1)
    pts = sweep([(-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05)], AXIS)   # a point list, not keys
    assert pts.num_tris == 2 * 4 + 2 * 2
    with pytest.raises(GeomError, match="mix Shapes and curves"):
        sweep([(0, rect(0.1, 0.1)), (1, section(0.3, 0.2, 0.05))], AXIS)


def test_sweep_closed_path_wraps_keys():
    sq = lambda w, h: polyline([(-w, -h), (w, -h), (w, h), (-w, h)], closed=True)
    r = sweep([(0, sq(0.02, 0.02)), (0.5, sq(0.05, 0.01))], circle_curve(0.3).to3d())
    st = r.stats()
    assert st["manifold"] and r.genus == 1
    # interp='linear' and an explicit station count: the profile at t=0 and its wrap match (no seam step)
    r2 = sweep([(0, sq(0.02, 0.02)), (0.5, sq(0.05, 0.01))], circle_curve(0.3).to3d(), interp="linear", count=16)
    assert r2.stats()["manifold"] and r2.num_tris == 2 * 4 * 16
