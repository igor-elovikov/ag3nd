"""0.4.2: tint layers and per-triangle materials survive Mesh -> Solid conversions."""
import numpy as np
from PIL import Image

import ag3nd as a


def _grid(n=6):
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    v = np.column_stack([x.ravel(), y.ravel(), 0.1 * np.sin(3 * x.ravel())])
    q = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    t = np.vstack([np.column_stack([q, q + 1, q + n + 1]), np.column_stack([q, q + n + 1, q + n])])
    return v, t


def test_single_material_mesh_keeps_tint_through_to_solid():
    b = a.box(1, 1, 1).to_mesh()
    tint = np.zeros((len(b.verts), 4))
    tint[:, :3] = (0.8, 0.1, 0.1)
    tint[:, 3] = (b.verts[:, 2] > 0).astype(float)
    m = a.Mesh(b.verts, b.tris, material="paint", tint=tint)
    s = m.weld(1e-9).to_solid()
    out = s.to_mesh()
    assert out.tint is not None and out.tint[:, 3].max() > 0.99 and out.tint[:, 3].min() < 0.01
    assert [x.name for x in out.mats] == ["paint"]


def test_thicken_keeps_materials_and_tint():
    v, t = _grid()
    tm = (np.arange(len(t)) % 2).astype(np.int64)
    tint = np.column_stack([np.ones((len(v), 3)) * 0.2, v[:, 0]])
    m = a.Mesh(v, t, tri_mat=tm, mats=[a.material("cloth"), a.material("leather")], tint=tint)
    s = a.thicken(m, 0.02)
    assert s.volume > 0
    out = s.to_mesh()
    assert {x.name for x in out.mats} == {"cloth", "leather"}
    assert out.tint is not None and out.tint[:, 3].max() > 0.9
    plain = a.thicken(a.Mesh(v, t, material="cloth"), 0.02)      # untinted single material: unchanged path
    assert plain.to_mesh().tint is None


def _true_cam(eye=(1.2, -1.6, 0.9), target=(0.05, 0, 0.3), fov=38, size=(640, 480), principal=(300, 260)):
    return a.Camera.look_at(eye, target, size=size, fov=fov, principal=principal)


def test_solve_camera_curves_pin_a_round_object():
    true = _true_cam()
    t = np.linspace(0, 2 * np.pi, 200)
    rim = np.column_stack([0.3 * np.cos(t), 0.3 * np.sin(t), np.full_like(t, 0.6)])
    base = np.column_stack([0.2 * np.cos(t), 0.2 * np.sin(t), np.zeros_like(t)])
    pts = np.array([[0, 0, 0.0], [0, 0, 0.6], [0.3, 0, 0.6], [0, 0.3, 0.6]])
    px, _ = true.project(pts)
    rim_px, _ = true.project(rim[::7])
    base_px, _ = true.project(base[::9])
    cam = a.solve_camera(px, pts, (640, 480), principal=(300, 260), init=dict(azimuth=30, elevation=20, distance=2),
                         curves=[(rim_px, rim), (base_px, base)])
    assert np.linalg.norm(cam.position - true.position) < 0.02 and abs(cam.f / true.f - 1) < 0.02


def test_solve_camera_warns_when_depth_is_ambiguous():
    true = _true_cam(eye=(0.3, -6.0, 0.4), fov=8)
    pts = np.array([[x, 0.0, z] for x in (-0.3, -0.1, 0.1, 0.3) for z in (0.0, 0.3, 0.6)])   # one plane, far away
    px, _ = true.project(pts)
    px = px + np.random.default_rng(0).normal(0, 0.8, px.shape)
    cam = a.solve_camera(px, pts, (640, 480), principal=(300, 260))
    assert cam.info["warnings"] and 6 < cam.fov < 120
    fixed = a.solve_camera(px, pts, (640, 480), principal=(300, 260), f=true.f)
    assert np.linalg.norm(fixed.position - true.position) < 0.3


def test_solve_camera_level_and_joint_views_share_dimensions():
    W, H = 640, 480
    eye1, eye2 = np.array([2.0, -3.0, 0.8]), np.array([-2.5, -2.4, 0.8])
    cams = [a.Camera.look_at(e, (e[0] * 0.1, 0, 0.8), size=(W, H), fov=40, principal=(320, 160)) for e in (eye1, eye2)]

    def pts(p):
        h = p[0]                                    # unknown height, the same object in both photos
        return np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.3, 0.3) for z in (0, h)] + [[0, 0, h + 0.2]])

    true = pts([1.7])
    views = []
    for c in cams:
        px, _ = c.project(true)
        views.append(dict(points_2d=px, points_3d=pts, image_size=(W, H), level=True, fit_principal=True))
    out, p = a.solve_cameras(views, params0=[1.2])
    assert abs(p[0] - 1.7) < 0.01
    for c, t in zip(out, cams):
        assert np.linalg.norm(c.position - t.position) < 0.02 and abs(c.R[2, 2]) < 1e-3


def test_material_redefinition_and_max_tris_warn():
    from ag3nd import diag
    from ag3nd import masks as mk
    with diag.capture() as w:
        a.material("panel_x", color=(1, 0, 0))
        a.material("panel_x", color=(0, 0, 1))
    assert any("redefined" in s for s in w)
    c = a.cylinder(0.3, 0.8).material("steel")
    with diag.capture() as w:
        a.tint(c, mk.height(0, 0.8), (0.2, 0.2, 0.2), max_tris=10)
    assert any("TOTAL triangle cap" in s for s in w)


def test_polygon_ref_mask_and_preview(tmp_path):
    from PIL import ImageDraw
    from ag3nd.imageref import mask_preview, polygon_mask
    im = Image.new("RGB", (200, 160), (240, 240, 240))
    ImageDraw.Draw(im).rectangle([60, 40, 140, 120], fill=(40, 40, 40))
    im.save(tmp_path / "p.png")
    m = polygon_mask(tmp_path / "p.png", [(60, 40, 140, 120)], exclude=[[(60, 40), (80, 40), (60, 60)]])
    assert m.shape == (160, 200) and 6000 < m.sum() < 6600
    out = mask_preview(tmp_path / "p.png", m, tmp_path / "prev.png")
    assert out.exists()
    from ag3nd.imageref import _ref_masks
    f, o = _ref_masks(tmp_path / "p.png", None, "auto", None, {"include": [(60, 40, 140, 120)]}, None, None, None)
    assert f.sum() > 6400


def test_critique_stylized_flags_flat_fills():
    from ag3nd.critique import critique_report
    from ag3nd import masks as mk
    c = a.cylinder(0.3, 0.8).material("wood", color=(0.6, 0.4, 0.2))
    r = critique_report(c, stylized=True)
    assert "painted (tint) surface: 0%" in r and "Stylized checklist" in r and "mirror-symmetric" in r
    t = a.tint(c, mk.height(0, 0.8), (1, 0.9, 0.8), strength=0.5, detail=False)
    assert "painted colour (tint)" not in critique_report(t, stylized=True)


def test_match_view_ignore_occluders_and_exclude_with_ref_mask(tmp_path):
    from PIL import ImageDraw
    model = a.box(0.4, 0.3, 0.6).move(0, 0, 0.3)
    cam = a.Camera.look_at((1.2, -1.6, 0.9), (0.0, 0, 0.3), size=(320, 240), fov=38)
    ref = a.render_camera(model, cam)
    d = ImageDraw.Draw(ref)
    d.rectangle([140, 60, 175, 200], fill=(30, 120, 30))       # a "tree" in front of the subject
    ref.save(tmp_path / "ref.png")
    full = a.match_view(model, tmp_path / "ref.png", camera=cam)
    occl = a.match_view(model, tmp_path / "ref.png", camera=cam, ignore=[(140, 60, 175, 200)])
    assert occl.iou >= full.iou - 1e-6
    m = np.ones((240, 320), bool)
    from ag3nd.imageref import _ref_masks
    f, o = _ref_masks(tmp_path / "ref.png", None, "auto", None, m, [(0, 0, 160, 240)], None, None)
    assert not o[:, :150].any()


def test_curvature_on_anisotropic_meshes():
    from ag3nd import masks as mk
    plank = a.rounded_box(0.5, 0.2, 0.03, 0.009)          # hull of spheres: long thin triangles along the edges
    c = mk.convex(plank)
    edge = c(np.array([[0.2474, 0, 0.01236]]), np.array([[0.7071, 0, 0.7071]]))[0]
    top = c(np.array([[0, 0, 0.015]]), np.array([[0, 0, 1.0]]))[0]
    assert edge > 0.7 and top < 0.05
    cyl = a.cylinder(0.01, 0.4)                             # revolve: side curvature 1/(2r) -> 2Hr = 0.5 at r=5 mm
    side = mk.curvature(cyl, radius=0.005)(np.array([[0.01, 0, 0.2]]), np.array([[1.0, 0, 0]]))[0]
    assert 0.35 < side < 0.65


def test_sdf_mesh_target_tris_projects_onto_surface():
    from ag3nd import sdf
    f = sdf.sphere(0.1).smooth_union(sdf.capsule((0, 0, 0), (0.15, 0, 0.05), 0.04), 0.04)
    s = f.mesh(voxel=0.002, target_tris=4000)
    assert 3000 < s.num_tris <= 4200
    v = s.to_mesh().verts
    assert np.abs(f(v)).max() < 2e-4                       # every vertex on the smooth surface
    coarse = f.mesh(voxel=0.008)
    assert np.abs(f(coarse.to_mesh().verts)).max() > np.abs(f(v)).max()


def test_tint_warns_when_mask_is_sharper_than_the_mesh():
    from ag3nd import diag
    from ag3nd import masks as mk
    c = a.cylinder(0.05, 0.4, segments=12)
    with diag.capture() as w:
        a.tint(c, mk.noise(0.004, seed=1).smoothstep(0.45, 0.55), (0, 0, 0), detail=False)
    assert any("changes inside triangles" in s for s in w)
    with diag.capture() as w:
        a.tint(c, mk.height(0, 0.4), (1, 1, 1), strength=0.4, detail=False)
    assert not any("changes inside triangles" in s for s in w)


def test_solid_decimate_stays_manifold():
    s = a.sphere(0.1, segments=64)
    d = s.decimate(target_tris=800)
    assert d.num_tris <= 900 and d.volume > 0.9 * s.volume


def test_triangulate_spacing_has_no_flat_slivers_and_thickens():
    sh = a.polygon([(-0.13, 0.22), (0.01, 0.21), (-0.07, 0.11)]).fillet(0.01)
    for sp in (0.01, 0.006, 0.004):
        m = a.triangulate(sh, spacing=sp)
        P = m.verts[m.tris]
        area = np.abs(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2])
        assert area.min() > 0
        assert a.thicken(m, 0.005).volume > 0


def test_contacts_flags_point_contacts_as_weak():
    base = a.box(0.4, 0.4, 0.1).move(0, 0, 0.05)
    seated = a.box(0.1, 0.1, 0.05).move(0, 0, 0.125)                 # sits flat on the base
    ball = a.sphere(0.05, segments=32).move(0.12, 0.12, 0.15)        # rests on a single point
    g = a.Group("t")
    g.add("base", base); g.add("seated", seated); g.add("ball", ball)
    r = a.contacts(g)
    assert r.ok
    weak = {tuple(sorted((x, y))) for x, y, _ in r.weak}
    assert ("ball", "base") in weak and ("base", "seated") not in weak
    assert "WEAK CONTACT" in r.summary()


def test_tint_add_tris_is_an_increment():
    from ag3nd import masks as mk
    c = a.cylinder(0.3, 0.8, segments=24)
    n0 = c.num_tris
    t = a.tint(c, mk.noise(0.05, seed=2), (0.2, 0.2, 0.2), add_tris=500)
    assert n0 < t.num_tris <= n0 + 500 + 50


def test_load_glb_keeps_materials_and_vertex_colours(tmp_path):
    from ag3nd import masks as mk
    red = a.sphere(0.1).material("redp", color=(0.8, 0.2, 0.2))
    blue = a.tint(a.box(0.2, 0.2, 0.2).material("bluep", color=(0.2, 0.3, 0.8)), mk.height(-0.1, 0.1),
                  (1, 1, 1), strength=0.6)
    g = a.Group("t")
    g.add("r", red)
    g.add("b", blue.move(0.4, 0, 0))
    a.export_glb(g, tmp_path / "m.glb")
    m = a.load(tmp_path / "m.glb")
    names = {x.name for x in m.mats}
    assert {"redp", "bluep"} <= names and m.tint is not None
    r = [x for x in m.mats if x.name == "redp"][0]
    assert abs(r.color[0] - 0.8) < 0.03 and abs(r.color[1] - 0.2) < 0.03
    assert np.allclose(m.bbox.min, [-0.1, -0.1, -0.1], atol=1e-4)


def test_pocket_clears_curved_faceted_shell():
    from ag3nd.features import _anchor
    from ag3nd.ops import offset_stack
    cyl = a.cylinder(0.1, 0.3, segments=10).rotate(z=18)
    win = a.rounded_rect(0.06, 0.03, 0.008)
    out = a.pocket(cyl, win, at="front", depth=0.004)
    anc, u, v = _anchor(cyl, "front", 0.0, 0.0)
    prism = offset_stack(win, [(-0.0035, 0.0), (0.05, 0.0)]).place_on(anc, u=u, v=v)
    assert a.overlap(out, prism) < 1e-12              # nothing left above the floor inside the opening


def test_closest_point_exact_on_long_thin_parts():
    spar = a.cylinder(0.1, 30.0, segments=8).move(0, 0, -15)       # long triangles: centroids far from most points
    hull = a.box(4, 4, 1).move(5, 0, 0)
    g = a.Group("t")
    g.add("spar", spar)
    g.add("hull", hull)
    pts = np.array([[0.1, 0, 12.0], [0.0, 0.1, -13.0], [0.0, 0.0, 0.0], [5, 0, 0.5]])
    r = a.closest_point(g, pts)
    assert r["dist"][0] < 0.02 and r["dist"][1] < 0.02 and abs(r["dist"][2] - 0.0924) < 0.01 and r["dist"][3] < 1e-9
    m = a.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], mats=["flag_red"])
    assert m.mats[0].name == "flag_red"
