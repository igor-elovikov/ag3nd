# ag3nd — agent API reference

Functional geometry in Python: geometry in → geometry out. No scene, no selection, no modes.
`from ag3nd import *` gives everything below. Numpy everywhere; never loop in Python over vertices.
Full docs of anything: `ag3nd api <name>` — functions, classes and methods (`ag3nd api mate`, `ag3nd api Solid.place_on`,
`ag3nd api SDF.mesh`); `ag3nd api --full` lists all signatures.
**Craft guides** (read the relevant ones before modelling): `ag3nd guide` lists the guides of the enabled modules
(critique, product, scatter and image always; organic and sculpt with sculpting; imperfection and damage with wear &
damage; weathering with vertex paint; stylized). Sections of modules disabled by AG3ND_MODULES (the job runner sets it) are not shown
here, and their functions raise "disabled for this job".

## The loop (do not stop at the first build)
blockout (proportions, silhouette) → build → `ag3nd critique <piece> --brief "..."` → fix the top 3 issues → repeat
(≥ 3 passes for organic/hero assets, ≥ 2 for props) → imperfection/damage/colour pass (masks → paint/tint).
First builds are almost always too schematic: primitive shapes, perfect symmetry, even spacing, identical repeats,
one flat colour. If you can spawn a subagent, ask a blind critic (critique sheet + brief only). See `ag3nd guide critique`.

## Conventions (printed on every card)
- Units **meters**, angles **degrees**. **Z up**, front faces **-Y** (the front view looks along +Y), right = +X.
- glTF export converts to Y-up — never convert yourself.
- 2D profiles live in (x, y). `segments=` always means points per FULL circle (default grows with radius:
  16 @ 2 mm, 20 @ 15 mm, 28 @ 5 cm, 56 @ 0.5 m; `config.detail` scales all defaults).
- Every op returns a new object. Transforms: `.move(x,y,z)`, `.rotate(z=90)` (X then Y then Z, world axes) /
  `.rotate(axis="x", angle=30, about=p)`, `.scale(s | (sx,sy,sz), about=p)`, `.mirror("x")` (x→-x),
  `.align("z", "x")` (MINIMAL rotation taking local Z to X — roll is whatever is minimal),
  `.orient(z="x", x="y")` (fully defined: local Z→X and local X→Y; prefer this over chains of rotations).
- Placement without arithmetic: `.at(x=0, y=0, z_min=0)` (bbox targets: x/y/z = center, x_min…z_max),
  `.center("xy")`, `.on_floor()`, `obj.bbox.min/.max/.size/.center/.z_max`.
- Matrices (4x4, compose with @, rightmost first): `xf.move`, `xf.rotate`, `xf.scale`, `xf.mirror`, `xf.align`,
  `xf.frame(origin, z=normal, x=..., spin=, scale=)`, `xf.apply(m, pts)`, `xf.invert`.

## Workflow (pieces, cards, cache)
Project = folder with `ag3nd.toml`, `pieces/*.py` (one semantic part per file), `lib/*.py` shared helpers
(import them as `from lib.helpers import *`; a lib/ change rebuilds only the pieces that import that module, directly
or through other lib modules — the card lists them under `imports:`).
```python
# pieces/chair_leg.py
from ag3nd import *

@piece(notes="Tapered leg. Origin at floor contact, +Z up.")
def chair_leg(height=0.45, top=0.04, bottom=0.03):      # params = keyword defaults (JSON values)
    leg = loft([rect(bottom, bottom), rect(top, top)], heights=[0, height], smooth=False).material("wood")
    leg.add_anchor("seat", (0, 0, height), "+z")         # named attach frame (pos, outward normal, up)
    expect(leg, size=(None, None, height))               # notes -> checks (recorded on the card)
    return leg                                           # Solid | Mesh | Group
```
- `use("chair_leg", height=0.5)` → geometry (built once, then cached; inside a piece it records a dependency).
  Repeated `use()` of the same piece shares one mesh → instances in exports (also after .move/.mate).
- `ag3nd run script.py` runs a scratch script with the project root and lib/ importable.
- CLI: `ag3nd build chair_leg height=0.5` → `build/chair_leg@<key>/` for parameter variants, `build/chair_leg/`
  for defaults: `card.yaml`, `preview.png` (materials), `parts.png` (groups: part colours + labels); installed clients
  store the piece too (below). `ag3nd export NAME out.glb [--meta]` writes a file for another tool.
  `ag3nd card NAME`, `ag3nd list`, `ag3nd render NAME --views iso right --color-by part --only "wheel*" --cut y=0 --focus -1,0,2 --radius 0.3`,
  `ag3nd probe NAME --section z=0.3 --contacts --level child --ray 0,-1,0.2:0,1,0`, `ag3nd init DIR`,
  `ag3nd critique NAME --brief "..." [--organic|--clean|--stylized]` (critique.png + critique.md), `ag3nd build NAME --deps` (refresh
  build/ outputs of dependencies too).
- One `@piece` per file (file name = piece name); `use("file:func")` reaches extra pieces in a file. A piece may not
  `use()` itself.
- **Read cards, not sources**, of pieces you only assemble (`piece_card(name)` in Python, `ag3nd catalog` for all of them).
  Open a source only to edit it.
- Other projects: list them in `ag3nd.toml` → `[projects]` `arch = "../architecture"`, then `use("@arch/house")`,
  `ag3nd catalog @arch`. Their pieces build/cache in their own project; deps are tracked across projects.
- Fresh and cached builds return identical geometry; `geometry_hash` on the card proves determinism.
`ag3nd card <piece> --tris` — triangle count table by part family (instances counted), most expensive first.

**User-facing parameters** (the job viewer draws a control for each and rebuilds on change):
```python
@piece
def chair(height=P(0.45, 0.30, 0.60, step=0.01, unit="m", label="Seat height"), legs=P(4, choices=[3, 4, 5]),
          arms=P(False), wobble=0.002):          # plain defaults stay internal
```
`P(default, min, max, step=, choices=, unit=, label=, help=)` — the function receives the plain value; values are
coerced to the default's type; out-of-range values build with a card warning. `param_sweep("chair", samples=4)` /
`ag3nd sweep chair` builds min/max/corners/choices plus random samples and reports checks, warnings and build time
per sample: a parametric model must hold over its whole range.

**Contract pieces** — one source for dimensions, curves and points that several pieces must agree on:
```python
@piece
def hull_lines(length=12.0):                     # returns a dict: numbers, lists, numpy arrays, curves, anchors
    return {"stations": np.linspace(0, length, 9), "sheer": spline([...]), "beam": 3.2}
lines = use("hull_lines")                        # in other pieces: a cached, dependency-tracked copy
```


## 2D shapes (`Shape`; outer contours CCW, holes CW automatically)
`rect(w, h, center=True, corner_radius=0)`, `rounded_rect(w,h,r)`, `circle(r, segments=, center=(0,0))`, `ellipse(rx, ry)`,
`polygon(pts)`, `ngon(n, r, rotation=0)`, `star(n, r_out, r_in)`, `slot(length, width)`, `ring(r_out, r_in)`,
`sector(r, start, end, r_inner=0)`, `stroke(curve_or_pts, width, join="round"|"miter", cap="round"|"square")`,
`text("A-17", size=0.05, font=None|"bold"|path, align="left"|"center"|"right", valign="baseline"|"center"|...)`,
`gear(teeth=, module=, bore=, backlash=0, pressure_angle=20)` (a tooth is centred on +X; mesh two gears with
`gear_mesh(za, zb, module=, angle=)` → (centre_xy, rotation_deg) for gear B),
`Shape.from_curve(closed_2d_curve)`, `Path2D().move_to().line_to().h().v().arc_to(x,y,radius=r,cw=,large=,segments=).cubic_to(c1,c2,p).quad_to(c,p).close().shape()`
(straight segments keep exact vertices, curves are flattened adaptively), `svg_path("M0 0 L ...", scale=0.001)` → 2D curves.
Ops: `a | b`, `a - b`, `a & b`, `.offset(d, join="round"|"miter"|"square")`, `.fillet(r)` (all corners; convex=/concave=),
`.fillet(r, where=lambda p: p[:,1] > 0)` (only selected vertices), `.chamfer(d)`, `.move(x,y)`, `.rotate(deg)`,
`.scale(sx,sy)`, `.mirror("x")`, `.symmetrize("x")`, `.hull()`, `.simplify(tol)`, `.resample(spacing)`, `.polygons()`,
`.area`, `.bounds`, `.size`, `.contains(pts)`.

## Curves (2D or 3D; exact arc length)
`polyline(pts, closed=False)` (`.fillet(r)` rounds corners), `spline(pts, closed=False, kind="catmull"|"bspline")`,
`bezier([P0,C0,C1,P1,...])`, `line(a,b)`, `arc(radius=, start=, end=, center=, plane="xy"|"xz"|"yz", segments=)`,
`circle_curve(r)`, `helix(radius=, pitch=, turns=, taper=1)`, `join(c1, c2, ...)`.
Methods: `.length`, `.point(t)`, `.tangent(t)` (t = 0..1 by length), `.resample(spacing=|count=)` (uniform by length,
corners kept) → Polyline `.pts`, `.flatten()` (adaptive points), `.frames(...)`, `.to3d("xy"|"xz"|"yz")`, transforms, `.reversed()`.
**Path frames**: tangent t, `up`, side = t × up = the RIGHT side when looking along the path. A sweep profile point
(x, y) lands at pos + x·right + y·up. mode="up" keeps `up` (default +Z) vertical (roads, rails, trims);
mode="rmf" = rotation-minimizing (twisty 3D paths, helices). Polyline paths: every vertex is a mitered joint.

## Solids (`Solid`: watertight manifold; robust booleans)
Placement: `.move(x,y,z)`, `.rotate(x=, y=, z=)`, `.scale(s)`, `.mirror(normal)`, `.transform(4x4)` (any xf matrix).
Primitives (Z-up; boxes centered; cylinders/cones/capsules/prisms start at z=0 unless `center=True`):
`box(sx, sy, sz, center=True)`, `rounded_box(sx,sy,sz,r)`, `chamfer_box(sx,sy,sz,c)`, `cylinder(r, h, r_top=None)`,
`rounded_cylinder(r, h, edge)`, `cone(r, h)`, `sphere(r)`, `icosphere(r, subdivisions=2)`, `ellipsoid(rx,ry,rz)`,
`torus(R, r)`, `capsule(r, h)`, `tube(r_out, r_in, h)`, `prism(n, r, h)`, `wedge(sx, sy, sz)`, `pyramid(base, h)`,
`polyhedron(verts, faces)`. All take `material=`, round ones `segments=`. Cylinder/tube/circle vertices start at
angle 0 (+X): give mating round parts the same `segments` and don't spin them about their axis (exact fits).
Booleans: `a | b`, `a - b`, `a & b`, `union(list)`, `difference(a, cutters...)`, `intersection(...)`, `hull(*solids, points=)`.
**Cut faces take the cutter's material if it has one, otherwise the target's**. Warnings fire when a cutter misses,
or when a cutter face is flush with the target surface (extend cutters ~1 mm past surfaces).

Building ops (→ Solid with UVs in meters):
- `extrude(shape, height=, bevel=0, bevel_type="round"|"chamfer", bevel_top=, bevel_bottom=, twist=, scale_top=, center=False, plane="xy", flip=False)`
  — **plane**: "xy" (extrude +Z), "xz" (draw as seen from the FRONT: x→X, y→Z; extrudes +Y = backwards),
  "yz" (draw as seen from the RIGHT: x→Y, y→Z; extrudes −X), or an Anchor/face (x→face right, y→face up,
  extrudes outward along the normal). Bevels are profile-level (error tells the max safe size; `shape.fillet(r>=bevel)` makes any bevel safe).
- `offset_stack(shape, [(z, inset), ...], plane=)` — mouldings, stepped plinths, button caps, flared cutters (inset<0 grows).
- `revolve(shape, angle=360, start=0, segments=, axis="z", clip=None)` — profile x = radius, y = height; partial angles get caps.
- `sweep(profile, path, up="z", mode="rmf"|"up", twist=0, scale=1, count=|spacing=, at=[t...])` — profile Shape (holes ok);
  `profile=[(0, shapeA), (1, shapeB)]` morphs; closed path → ring. scale/twist: number, (start, end), [(t, v)...] or f(t);
  sampling refines itself where the scale ramp curves (round domes/tips); `at=` forces extra stations.
- **Edge-loop sweeps** (polymodelling with exact vertices): the profile may be a closed polycurve — `Path2D`, `polyline`,
  `spline`, `arc` or (N,2) points — a list of keys `[(t, polycurve), ...]` or `f(t) -> polycurve`. Every section is
  resampled to the same vertices: segment k (a straight edge, or one Path2D command: arc, cubic) gets the same number
  of edges in every section, so vertex i always connects to vertex i. Draw every section with ONE function and
  different numbers (same commands, same order, same direction). `samples=None` keeps straight edges single and
  splits curves by radius, `samples=64` sets the vertex count, `samples=[1, 4, 2, ...]` the edges per segment.
  `interp="spline"` (default: smooth through every key) | "linear" | "ease"; keys are always stations; adaptive
  stations follow the changing section, `count=`/`spacing=` set the edge rings exactly (+1 per key).
  `match="length"` resamples differently drawn sections by length (circle → rounded rect).
  `match_profiles(sections, samples)` → the matched (K,2) point arrays (plot or check them).
  ```python
  def section(w, h, r):                  # same commands every time -> matched edge loops
      return (Path2D((0, 0)).line_to(w/2 - r, 0).arc_to(w/2, r, radius=r).line_to(w/2, h - r)
              .arc_to(w/2 - r, h, radius=r).line_to(-(w/2 - r), h).arc_to(-w/2, h - r, radius=r)
              .line_to(-w/2, r).arc_to(-w/2 + r, 0, radius=r).close())
  hull = sweep([(0, section(0.40, 0.15, 0.05)), (0.4, section(0.55, 0.32, 0.06)), (1, section(0.45, 0.18, 0.06))],
               spline(keel_pts), up="z", mode="up", samples=[1, 4, 3, 4, 4, 4, 3, 4, 1])
  ```
- `pipe(path, radius, inner=0)`, `loft(shapes, heights=[...])` or `loft(shapes, path=curve, at=[t...], samples=N)`;
  `loft(sections, ..., resample=False)` keeps each section's own points (same count; pass (N,2) arrays) so vertex i
  joins vertex i — exact edge flow for teeth, panels and hard-surface skins.
- Arrays: `linear_array(obj, count, step)`, `radial_array(obj, count, angle=360, axis="z", center=)`,
  `path_array(obj, curve, count=|spacing=, align=True)`, `mirror_union(obj, "x")`, `solid.symmetrize("x")`.
Solid methods: `.material(m)`, `.recolor({"old": "new"})`, `.bbox`, `.size`, `.volume`, `.area`, `.genus`, `.num_tris`,
`.components()`, `.clean(min_volume=)` (drop crumbs), `.keep_largest(n)`, `.offset(d)` (grow/shrink; exact for flat
faces), `.shell(t)` (hollow), `.refine(n)`, `.refine_to_length(l)`, `.smooth(sharp_angle=60, edge_smoothness=0, refine=4)`,
`.simplify(tol)`, `.trim(normal, point)` (keep the normal side), `.split(normal, point)`, `.hull()`, `.warp(fn)`,
`.shade_smooth(angle=70)` / `.shade_flat()` (normal split angle used by render/export), `.to_mesh()`, `.stats()`.

## Features on faces (no rotation chains)
Profiles are drawn in FACE-LOCAL 2D: x = face right, y = face up, as seen looking AT the face from outside.
`at` = face name of the target ("front" "back" "left" "right" "top" "bottom") or any Anchor; u/v shift on the face.
Face names snap to the REAL surface under (u, v) (not the bbox plane), so features work after raised parts and on
curved hulls; `conform=True` follows a curved surface (decals on a hull, recess in a dome). Zero-volume pockets warn.
- `pocket(obj, shape, at="front", depth=, u=, v=, spin=, chamfer=0, through=False, conform=False, material=None)`
- `engrave(obj, text("No.7", 0.03), at="top", depth=0.001)`, `emboss(obj, shape, at=, height=, bevel=0, material=)`
- `boss(obj, at=, radius=, height=, hole=0)`, `hole(obj, at=, diameter=, depth=None(through), counterbore=(d, depth), countersink=d)`
- `panel_line(obj, point=, normal=, width=0.003, depth=0.002)` — groove wrapping around the body where a plane cuts it.
- `bolt_pattern(count=, radius=)` / `(count=, spacing=(du, dv))` / `(grid=(nu, nv, du, dv))` → [(u, v)] for loops.
- 3D parts on faces: build them around the origin with +Z = outward, then `bolt.place_on(crate.face("front"), u=, v=, spin=)`.
- On curved/organic surfaces: `surface_anchor(obj, face="left", u=, v=)` or `surface_anchor(obj, point, direction)` →
  Anchor on the actual surface with the smooth surface normal (eyes on a head, buttons on a controller shell).
- Bbox faces are WORLD-box faces of the object as it is now; `obj.local_face("back")` is the object's own face before
  it was rotated/placed (oriented box).
- Anchor frames: `a.right`, `a.up`, `a.normal`, `a.pos`, `a.frame()` (4x4: columns right, up, normal, pos),
  `a.at(u, v, w)` (shift in face coords), `a.flipped()`.

## CAD with build123d (exact B-rep) — mix it with direct modelling
build123d (OpenCascade) ships with ag3nd. Use it where CAD is the right tool — precise mechanical and product
parts: sketches with constraints, exact fillets and chamfers, shells, drafts, threads, lofted/swept surfaces,
exact booleans — and ag3nd's direct modelling where that is faster or freer (organic forms, SDF, deforms,
sculpting, scattering). One model can mix both; the B-rep is tessellated into ag3nd geometry.
```python
import build123d as bd                       # not `from build123d import *`: names clash (extrude, loft, Shape, ...)
from ag3nd import *

@piece
def housing(w=P(0.12, 0.08, 0.2, unit="m")):  # model in METERS (build123d is unitless) or pass units="mm"
    with bd.BuildPart() as p:
        bd.Box(w, 0.08, 0.04)
        bd.fillet(p.edges().filter_by(bd.Axis.Z), 0.008)
        bd.offset(amount=-0.002, openings=p.faces().sort_by(bd.Axis.Z)[-1])   # shell, open top
    return p.part                             # tessellated automatically; the exact B-rep is cached

@piece
def device():
    shell = use_brep("housing")               # the exact B-rep back (dependency tracked) for more CAD work
    port = bd.Pos(0.06, 0, 0.01) * bd.Cylinder(0.006, 0.03, rotation=(0, 90, 0))
    cad = from_brep(shell - port, material="plastic_white")       # -> Solid: booleans with ag3nd solids work
    knob = (cylinder(0.01, 0.012) | sphere(0.01).move(0, 0, 0.012)).material("rubber").move(0, 0, 0.04)
    return Group("device").add("housing", cad).add("knob", knob)
```
- `from_brep(shape, tolerance=, angular_tolerance=0.2, units="m"|"mm", material=, mesh=False, anchors={})` —
  build123d shape or BuildPart → watertight `Solid`; `mesh=True` → `Mesh` with exact CAD shading (smooth inside each
  B-rep face, crisp across face borders) but no booleans. An assembly (a Compound with labelled children) becomes
  a `Group` named by the labels; a build123d colour becomes the material.
- **Tessellation is part of the model:** everything ends as triangles. `tolerance` is the chordal deviation (default
  0.05 % of the part's size), `angular_tolerance` the max angle per segment (radians; 0.1 for close-up fillets and
  holes). Check with `render(..., wire=True)` and `color_by="zebra"`.
- `brep_anchor(face | edge | Location | Plane)` → Anchor (face centre + normal; an edge's midpoint + tangent as a
  hinge/axle axis) for mate/snap; or `from_brep(part, anchors={"seat": face})`.
- A piece that returns a build123d shape gets `brep:` on its card; `use_brep(name, **params)` returns that exact
  shape in other pieces. Meshes do not go back to B-rep: keep the CAD source as the source.

## Imperfection & damage (see `ag3nd guide imperfection` and `ag3nd guide damage`)
<!-- module: damage -->
- `irregular(obj, amount, scale=, seed=, axes=, refine=)` — low-frequency warp: bowed planks, wavy walls, lumpy stones.
- `chip_edges(solid, density=chips/m, size=(min,max), alpha=2.2, clustering=0.6, corner_bias=3, depth=0.7, material=)` —
  irregular bites out of convex edges/corners; power-law sizes; clustered impact sites; fresh-break material.
- `wear_edges(solid, amount, refine=edge_len)` — patchy erosion of convex edges. `dent(solid, center, radius, depth)`.
- `crack(solid, start=, direction=, length=, width=, depth=, branches=2)` — jagged, tapering, follows the surface.
- `dent(solid, center, radius, depth, normal=)` — pass normal= on thin sheets (both skins' normals cancel).
- `jitter_transforms(mats, pos=, rot=, scale=)` — hand-laid imperfection for repeated parts.
- `sharp_edges(solid)` — convex edge/corner data for your own damage logic.

## Surface colour: masks, paint, tint (`ag3nd guide weathering`, `ag3nd guide stylized`)
<!-- module: paint -->
Colour breakup is driven by MASKS = fields over surface points (position + normal), built from causes:
```python
from ag3nd import masks as mk
sky   = mk.exposure(scene, "sky")        # sky light/rain received: open top 1, open wall ~0.5, underside/sheltered 0
occ   = mk.occlusion(scene)              # ambient occlusion: creases, contacts, undersides near other parts
edge  = mk.convex(body)                  # convex edges/corners (wear, chips); mk.cavity(body) creases (dirt, moss)
damp  = mk.ground(z=0, height=0.4, wobble=0.08)       # 1 at the ground fading upward, noisy top edge
up    = mk.facing("+z")                  # tops; mk.height(z0, z1), mk.coord("x", a, b) ramps
noise = mk.noise(0.2, seed=1)            # fbm ~0..1 (mean 0.5) — shape with smoothstep, never use raw
runs  = mk.drips(mk.sample_where(body, edge * noise.smoothstep(0.6, 0.7), 12), length=0.3, width=0.03)
blob  = mk.spots(0.15, coverage=0.3); near = mk.near(bolt_points, 0.05); reg = mk.region(sdf_or_solid, soft=0.02)
m = (occ * 0.7 + mk.cavity(body) * 0.5).clip() * noise.remap(0.3, 0.8)     # combine: + - * / ~ .max .min
m.smoothstep(a, b) / .remap(a, b, c, d) / .pow(k) / .invert() / .warp(amount, scale)    # shape borders
mk.show(body, m, "agent-work/mask.png")        # LOOK at a mask before using it
```
- `paint(obj, mask, material, threshold=0.5, on="paint*", detail=)` — HARD region (rust, moss, bare metal, decals):
  the border follows the mask exactly (local refinement, no voxels); default border detail 1.5% of the size and
  refinement adds at most +100% / +3k triangles per call (detail= finer for smoother borders).
  mask may also be an SDF (negative inside), a Solid region, or fn(points) -> bool / signed (negative inside).
- `tint(obj, mask, (r, g, b), strength=1, on=, detail=)` — SOFT vertex-colour layer (grime, sun fade, damp, soot,
  value/hue gradients); layers stack; survives booleans; exported as glTF COLOR_0. Prefer tint for gradients and
  paint for distinct materials. Group: masks are world space (per_instance=False keeps instancing).
- `breakup(obj, amount=0.08, scale=, hue=)` — low-contrast two-scale value/hue variation (kills the flat CG look).
- Per-instance colour without breaking instancing: `g.add("stone", stone, at=mats, tint=rand.tints(len(mats), value=0.1))`.

## Natural distributions (`rand.` — never use uniform rng for natural things; `ag3nd guide scatter`)
Points: `rand.cluster_points(area, n, clusters=, spread=, min_dist=)` (natural clumps), `rand.poisson_disk(area, r)`
(even, never touching), `rand.density_points(area, n, density=rand.noise_density(scale=))` (patches), `rand.jittered_grid`,
`rand.gaps_along(length, mean, cv=)` (irregular spacing along a line). Values: `rand.lognormal(n, median, spread)` (sizes),
`rand.power_law(n, xmin, xmax, alpha)` (rocks/debris/chips), `rand.von_mises(n, mean, kappa)` (preferred angles),
`rand.normal`. Variation: `rand.tints(n, value=, hue=, warm=)` (per-instance colour multipliers for Group.add; paint module),
`rand.vary_material(mat, seed)`, `rand.variants(make, n)` (geometry variants).
Check: `rand.regularity(points)` (Clark-Evans R: ~1 uniform-random, >1.2 even, >1.6 grid, <0.9 clustered).

## Deformers (Solid, Mesh or Group; they move existing vertices → refine coarse inputs)
`bend(obj, angle, axis="z", direction="x")`, `twist(obj, angle, axis="z")`, `taper(obj, end, start=1, axis="z", curve=f)`,
`along_path(obj, path, axis="x", up="z", fit="stretch"|"none", twist=, scale=, refine=edge_len)` (warns if too coarse),
`Lattice(obj, divisions=(2,2,2))` → edit `.points` / `.scale_layer("z", -1, 0.5)` / `.move_layer(...)` → `.apply(obj)`,
`displace(obj, amount, freq=4, kind="fbm"|"ridged"|"voronoi"|"perlin", seed=, refine=, fn=lambda p, n: ...)`,
`warp(obj, fn)`; `relax(obj, iterations=5)` with the sculpting module.

## Remeshing
<!-- module: remesh -->
- `remesh(obj, edge=m | tris=N, backend="auto"|"gpytoolbox"|"builtin"|"pymeshlab"|"pyacvd")`: isotropic re-triangulation of the
  SAME surface — near-equilateral triangles, creases/boundaries/material borders kept, tint carried over. Do it before
  local edits and on lumpy SDF / sliver loft / boolean results. `mesh_quality(obj)` → edge cv, min angles, valence.
  Reducing a dense sculpt/scan/fine-SDF to a count is 4-12x faster with the optional `acvd` extra (`uv sync --extra acvd`).
  Triangles where they show: `remesh(part, tris=N, density=masks.falloff(head, 0.3), ratio=3)` (up to 3x smaller triangles
  there) and/or `adaptive=0..1` (smaller where the surface curves more); the total stays about N.
- Checks: `surface_noise(obj)` → per part shading noise (deg rms, for before/after comparisons AT THE SAME triangle
  count — coarser triangles read noisier, so a reducing remesh raises it even when the forms improve) and hotspots
  classified 'lumps' (smooth surface: remesh + relax there) or 'detail' (forms a few triangles wide: expected faceting
  at that density). `surface_fidelity(reduced, dense, region=mask)` → how well a reduced / remeshed / decimated version
  keeps the dense sculpt's form: shading-normal deviation (deg rms, p95), flipped share (collapsed thin parts) and
  distances both ways. Density-independent: compare a uniform vs a `density=` remesh of the same sculpt, on the face
  (`region=`). `remesh` warns when part of its output faces away from the source (blades/fins thinner than the
  triangles).

## Sculpting by code: soft transforms, local smoothing (`ag3nd guide sculpt`)
<!-- module: sculpt -->
- `soft(obj, weight, move=(dx,dy,dz), scale=s|(sx,sy,sz), rotate=(axis, deg), inflate=m, pivot=, fn=, normalize=False,
  verbose=False)`: soft (proportional) transform — each vertex blends toward the transformed position by its weight
  0..1 (pivot defaults to the weighted centre). Refines where the weight changes; warns on folds. Groups: world space.
  The edit is weight x transform: a falloff centred INSIDE the volume (a joint) peaks well below 1 on the skin and
  delivers a fraction of the transform — it warns below 0.5; `normalize=True` scales the surface peak to 1,
  `verbose=True` prints the peak weight and the displacement achieved.
- Weights: `masks.falloff(point|points|Curve|solid, radius, profile="smooth"|"sphere"|"root"|"sharp"|"linear"|
  "constant")`; `masks.geodesic(obj, points, radius)` (along the surface: no leaking across lips, fingers, folds);
  multiply with any mask (`* masks.facing("-y") * masks.height(z0, z1)`).
- `relax(obj, iterations, weight=mask)`: LOCAL smoothing brush (Taubin) — remesh coarse meshes first.
- Checks: `ag3nd critique` has a clay tile (form only) and a surface-noise map.

## SDF (organic / blobby; `sdf.` namespace; negative inside, IQ conventions)
`sdf.sphere(r, center)`, `sdf.box(size, center, round=)`, `sdf.capsule(a, b, r, r_b=None)`, `sdf.cylinder(r, h, center, round=)`,
`sdf.cone(r1, r2, h, center)`, `sdf.torus(R, r)`, `sdf.ellipsoid(radii)`, `sdf.tube(points, radii)`, `sdf.from_curve(curve, radius_ramp)`,
`sdf.blobs(centers, radii, k)` (fast metaballs), `sdf.plane(normal, offset)` (value n·p − offset; infinite, intersect it).
Combine: `|`, `-`, `&`, `a.smooth_union(b, k)`, `.smooth_difference`, `.smooth_intersection`, `.round(r)`, `.shell(t)`,
`.move/.rotate/.scale/.align`, `.mirror("x")`, `.elongate(h)`, `.twist(deg_per_m)`, `.bend(k)`, `.repeat(spacing, count)`,
`.displace(amount, freq=, kind=, fn=)` (grows bounds by 1.5×amount).
Product/hard-surface fields: `sdf.from_shape(shape2d)` (2D distance, infinite in Z), `sdf.extrude(shape, height, round=,
top=f(x,y), bottom=f(x,y))` (pillowy rounded extrusions with height-field caps — controller shells, soap bars, cushions).
Custom fields: `sdf.SDF(f, bounds)` with f((N,3)) -> (N,), negative inside, bounds containing the surface.
Mesh: `field.mesh(voxel=0.01, material=, relax=3, reduce=0.15, clean=True, smooth_angle=70)` → Solid. Game meshes of
smooth organic forms: `field.mesh(voxel=fine, target_tris=20000)` (decimate + relax + project onto the field). Narrow-band
(cost ~ surface area); unions are bbox-culled (many primitives are fine); keep round()/k ≥ 2–3 voxels; bounds
auto-expand; large smooth products look best with relax=6, reduce=0.05.
SDF is best for blobby/merged forms; sweeps/lofts/revolves are cheaper and crisper for tubes, shells, blades.

## Open surfaces (`Mesh`): terrain, cards, ribbons, cloth
`grid(sx, sy, nx=, ny=)`, `plane(sx, sy)`, `heightfield(fn(x,y), size=(sx,sy), res=128)`, `delaunay(points)`,
`triangulate(shape, spacing=None|d)`, `revolve_surface(curve_2d)`, `sweep_surface(profile_pts, path)` (open
profiles; also keys / f(t) / samples= like edge-loop sweeps: body panels, half sections),
`loft_surface(curves)`, `card(w, h)` (double-sided foliage quad), `thicken(mesh, t)` → Solid, `thicken_down(mesh)`.
Mesh: `.material()`, `.double_sided()`, `.flip()`, `.decimate(ratio)`, `.to_solid()`, `.box_uv(scale)`, `.shade_smooth()`, `Mesh.concat([...])`.
Noise (vectorized over (N,3)): `noise.perlin(p)`, `noise.fbm(p, octaves=)`, `noise.ridged(p)`, `noise.voronoi(p)`.

## Placing on surfaces
`height_at(terrain, x, y, normals=False)` (vectorized), `drop(obj, terrain, x=, y=, sink=0, align=0..1, spin=)` (rests the
object's lowest footprint on the surface, no floating on slopes),
`scatter(terrain, count, process="cluster"|"poisson"|"density"|"grid", clusters=, spread=, min_dist=, density=f(x,y),
scale=median|(lo,hi) (lognormal), tilt=4, align=, spin_kappa=, avoid=[objs], max_slope=, sink=, seed=)`
→ 4x4 matrices: `g.add("tuft", tuft, at=mats)` (instanced). Use several variants + tints for repeated natural items.
Surface queries (vectorized, cached): `rays(obj, origins, dirs)`, `closest_point(obj, pts)`, `surface_sample(obj, n)`.

## Materials
`.material("steel")` presets: steel dark_steel iron aluminum brass gold copper silver wood dark_wood light_wood plastic
plastic_black plastic_white rubber glass stone dark_stone brick concrete plaster roof_tile leather cloth bone skin bark
foliage grass dirt sand water crystal emissive screen. Or `"#rrggbb"`, `(r,g,b)`, any name (auto colour + warning).
A material defined with a colour/finish in a piece (`material("hull", color=..., roughness=...)`) is reused by name
later in the same piece (`.material("hull")`). Roughness/metallic show in previews (gloss vs satin vs matte).
`material(spec, name=, color=, alpha=, metallic=0..1, roughness=0..1, emissive=True|strength|colour, double_sided=)`,
e.g. `material("#ff3b2f", name="led", emissive=True)`, `material("glass", alpha=0.25)`.

## Assemblies, anchors, mating
```python
g = Group("chair")                                   # or Group("chair", {"seat": seat, "back": back})
g.add("seat", seat)                                  # children keep identity -> glTF nodes
g.add("leg", leg, at=[xf.move(x, y, 0) for x, y in corners])   # instances
lamp = lamp.mate("bottom", to=table.anchor("top"))   # normals face each other, ups aligned; gap=, spin=
cap = cap.snap("bottom", to=post.anchor("top"))      # translate only
rod = rod.span("eye_a", "eye_b", p1, p2)             # orient a->b along p1->p2 (pistons, braces)
```
Every object has bbox anchors `top bottom left right front back center` plus your own
`add_anchor(name, pos, normal, up=None)` (or `add_anchor(name, anchor)`). up=None → world +Z projected onto the face
(+Y when the normal is vertical). Cards print pos/normal/up of every anchor.
`mate(spin=θ)` rotates about the target normal, right-hand rule (counter-clockwise looking at the target face).
**Hinge chains**: give both joint anchors the PIN AXIS as normal (e.g. +Y) and the link direction as up, then
`link2 = link2.mate("joint_a", to=link1.anchor("joint_b"), flip=False, spin=angle)`.
Group: `.child("seat")` (placed) / `.child("seat", local=True)` (as added — instance source), `g["a/b"]`, `.leaves()`,
`.merged()` (→ one Solid), `.bbox` (exact), `.names()`, `.allow_overlap(a, b)`.
`mate(..., slide=True)`: fix orientation + distance to the target plane only (put it against a wall where it is).
`drop(obj, surface, x=, y=, pivot="bbox"|"origin"|anchor)` warns when an object would balance on a small contact.

## Feedback: look AND measure
- `render(obj, "out.png", views=("front","right","top","iso"), color_by="material"|"part"|"normal"|"zebra", wire=, labels=,
  focus=(x,y,z), radius=, cut=, only=["glob*"], hide=[...], layout="row", size=512)`.
  views: presets (front back left right top bottom iso iso_left iso_back iso_back_right persp persp_back persp_left
  persp_low), 'az30el20' / 'az30el20fov35' strings, or {azimuth, elevation, fov} dicts (azimuth 0 = front, 90 = right;
  fov None = ortho). cut: 'front'|'back'|'left'|'right'|'top' removes the half facing that view (look inside);
  'x=0' removes x > 0, '-y=0' removes y < 0, (point, normal) removes the side the normal points to.
  Ortho views share one scale (grid spacing in each title bar); iso/persp show a scale bar. Back faces render magenta
  (inside-out) except double-sided materials; cut views shade cut interiors dark. Transparent materials blend.
  Pass a dict `{"name": obj}` or list to render several objects (labels use the dict keys; layout="row" spreads them).
- `color_by="zebra"`: reflected stripes — kinks and wobbles in the stripes are dents, facets and highlight breaks
  (smooth shells, blends, fillets); silhouettes and IoU never show them. Hidden-at-rest nodes (a clip's `visible`
  False at t=0) are not drawn unless you pass `clip=`.
- `compare(before, after, "diff.png")` — same cameras, changed pixels highlighted.
- `plot_section(obj, "s.png", z=0.3 | x= | y= | plane=(p, n))` — filled cross-section, parts coloured, metric grid.
- `describe(obj)` / `stats(obj)` — bbox, volume, tris, components, genus.
- `section(obj, z=)` → list of (N,2) polygons (x=: (y,z) coords; y=: (x,z); plane=(p,n): v ≈ +Z);
  `section_report(...)` → printable text (areas, bboxes, points).
- `ray(obj, origin, direction)` → [Hit(.dist, .point, .normal, .part)] (coincident surfaces of different parts all listed);
  `thickness(obj, p, dir)`; `gap(a, b)`; `overlap(a, b)` (m³); `overlap_depth(a, b)` → (volume, typical depth); `measure(a, b)`.
- `contacts(assembly, touch_tol=, overlap_tol=, ignore=[("bolt*", "plate"), "glass"], ground=z, level="leaf"|"child")`
  → report: `.ok` (one connected cluster = nothing floating), `.ok_strict` (also no interference), `.floating`, `.hints`
  (nearest part + gap per floating part), `.interference` [(a, b, depth, vol)], `.touching`, `.clusters`, `.weak`
  [(a, b, patch_m)] (touching at a point/edge only — a plate or shell that should SIT on the other); print it.
  Designed clearances inside a connected assembly are fine; facet noise of exact fits is ignored; terrain Meshes count.
- `expect(obj, size=(None,None,0.45), min=, max=, center=, volume=, components=1, genus=, max_tris=,
  connected=True, no_interference=True, touching=[("arm_*", "bottom_plate"), ...], contact_opts={...}, tol=1e-3, rel=)`
  — obj may be a dict/list too. `report.touches("a*", "b")`. Intended interpenetration declared on a sub-assembly:
  `g.allow_overlap("tap", "stave*")` — every parent's contacts() honours it. Ignore globs also match instance families
  ('peg' matches 'peg_0'); unmatched patterns are reported; the summary prints the effective tolerances.
- `naturalness(obj, organic=True | clean=True)` — flags too-perfect / schematic results (axis-aligned area, mirror
  symmetry, identical instance scales/orientations, uniform-random layouts, single flat material); clean=True for CAD,
  products and machines (no imperfection flags). Families under 15 instances are not judged on layout.
- `critique_sheet(obj, "critique.png")` + `critique_report(obj, brief=, clean=, stylized=)` (= `ag3nd critique [--clean|--stylized]`):
  hero/low/back/top views + underside + wireframe (slivers, fans) + tiny greyscale value render + silhouettes.
- `check("label", value_or_bool, expected=, tol=, min=, max=)` — any custom fact recorded on the card.
Failed checks are printed on the card with details; the build continues so you can look at the result.

## Working from reference images (photos, schematics, sketches, concept art) — `ag3nd guide image`
1. READ, don't guess: `ref_grid(img, "agent-work/g.png", crop=(x0,y0,x1,y1), zoom=3)` (labels stay in full-image px);
   `scan_line(img, row=412)` → subpixel runs (stroke centres in drawings, edges in photos);
   `edge_profile(img, rows=40)` → (row, left, right, width, centre) for tapers/proportions.
2. CAMERA (photos with perspective): click 6+ points you can identify on both photo and model, then
   `cam = solve_camera(px_points, model_points_m, image_size=(W, H))` (4-5 points: give f= or init=dict(azimuth=,
   elevation=, distance=)); unknown dimensions too: `cam, dims = solve_camera(px, lambda d: pts(d), size, params0=d0)`.
   Round parts: `curves=[(edge_px, model_polyline (K,3) or params -> (K,3)), ...]` (rims, wheels, labels, arches —
   matched by distance to the projected curve). `level="roll"|True` (no roll | also a horizontal optical axis, for
   perspective-corrected photos), `fov_range=(2, 120)`, `loss="soft_l1"` for a few bad clicks. Several photos of the
   same object: `cams, dims = solve_cameras([dict(points_2d=, points_3d=fn, image_size=, ...), ...], params0=d0)`.
   READ `cam.info["warnings"]`: near-coplanar or distant points leave focal length and distance ambiguous (fix f=,
   add the same feature near and far, or curves=).
   `print(cam)` shows pose, focal length, principal point, rms (px). `render_camera(model, cam, "agent-work/cmp.png",
   photo=img)` → photo | model through that camera | overlay. Without points: `view, r = fit_view(model, img)`.
3. PLANES: `rectify_plane(img, quad=[BL, BR, TR, TL px], size_m=(w, h), px_per_m=400)` → metric front-on image
   (façades, panels, a chair back) → `ref_grid` / `trace_image(..., px_per_m=400)`; or with camera=cam + origin/u/v.
4. Silhouettes → shapes: `trace_image(img, crop=, height=|width=|px_per_m=, mode="auto"|"dark")` → Shape;
   `image_profile(img, height=, smooth=2)` → (radius, z) for revolve; `silhouette_mask(img, crop=, exclude=[rects or
   polygons in full-image px], include=, close_gaps=px, key=(r,g,b), fill_holes=, preview="agent-work/mask.png")` — remove
   rulers/stands/hands/labels; preview= draws the mask edge on the photo (LOOK at it zoomed: shadows sneak in).
   Cluttered photos: hand-trace — `ref_mask=[polygon, rect, ...]` or `dict(include=[...], exclude=[...])` straight into
   match_view/fit_view, or `from ag3nd.imageref import polygon_mask, mask_preview`. Occluders in FRONT of the subject
   (trees, people, a gate): `match_view(..., ignore=[rects/polygons])` drops those pixels from BOTH masks.
5. COMPARE: `r = match_view(model, img, camera=cam | view={azimuth, elevation, fov, distance}, crop=, exclude=,
   ref_mask=, align="height"|"width"|"bbox", out="agent-work/m.png")` → `r.iou` (outline: holes filled on both sides),
   `r.iou_holes` (see-through gaps kept on both sides — frames, chairs, lattices), aspect + width-error bands, and a
   4-panel image (reference | model | overlay | reference mask). Photos 0.85+, clean drawings 0.95+; report both.
6. Infer hidden sides from construction logic and state each inference in the piece notes; never trust one number:
   look at the overlay.

## Animation (clips of keyframes; exported as glTF animations)
Motion is data: a `Clip` names nodes of a Group by path and keys them over time. Deltas apply in the node's OWN
frame (the frame the part was built in), so a part built around its joint turns about the joint:
`node(t) = child_matrix @ move(t) @ rotate(axis, angle(t)) @ scale(t)`.
```python
door = Clip("open").rotate("door_L", [(0, 0), (1.5, 95)], axis="z")          # degrees about the node's own axis
cycle = (Clip("cycle", loop=True)
         .rotate("crank", [(0, 0), (1, 360)], axis="y")
         .move("piston", [(0, (0, 0, 0)), (0.5, (0, 0, 0.12)), (1, (0, 0, 0))])
         .visible("flame", [(0, False), (0.45, True), (0.55, False)]))
g.animate(door).animate(cycle)            # validated paths; clips on sub-groups merge by name on export
g.pose("cycle", t=0.25)                    # static posed Group: render / contacts / expect it at that time
render(g, "agent-work/p.png", clip="open", t=1.5); render_camera(g, cam, clip="cycle", t=0.5)
ag3nd render NAME --clip cycle --t 0.25
```
- Check a mechanism through the cycle: `for t in np.linspace(0, cycle.duration, 12): contacts(g.pose("cycle", t))`.
- Rest pose (no clip playing) is the built geometry; t=0 should usually equal it.
- Poses that need re-meshing (bone-attached SDF): build one geometry per sampled pose and
  `flipbook([pose0, pose1, ...], fps=12, clip="walk")` → a Group whose frames are shown in turn (≤ 240 frames).
- The export lint warns about unnamed nodes and rotating parts whose pivot is far from their geometry (card warnings
  `hierarchy: ...`).

## Rigging: skins (skeleton + weights)
<!-- module: rig -->
```python
arm = Group("arm")
arm.add("upper", Group("upper").add("lower", Group("lower").add("hand", Group("hand"), at=xf.move(0, 0, 0.28)),
                                    at=xf.move(0, 0, 0.3)))            # empty Groups are bones (joint frames)
arm.add("skin", sleeve_mesh)                                         # a Mesh child (solid.to_mesh())
arm.skin("skin", ["upper", "upper/lower", "upper/lower/hand"])       # auto weights by distance to bone segments
arm.animate(Clip("wave").rotate("upper/lower", [(0, 0), (1, 70)], axis="x"))
arm.pose("wave", 1.0)                                                # linear-blend skinned, for renders/probes
```
- `arm.skin(mesh, joints, weights=(n_verts, n_joints) | (n_verts, 4) with indices=)` for your own weights;
  `auto_weights(mesh, group, joints, mesh_path=, power=4)` → (indices, weights) to edit before skinning.
- Exported as a glTF skin (JOINTS_0/WEIGHTS_0 + inverse bind matrices); clips on the bones animate it in any viewer.

## Path-traced renders (Blender; framework development only, not in jobs)
<!-- module: blender -->
- `beauty(obj, "b.png", views=["az35el18", "az-140el25"], size=640, samples=48)` / `ag3nd beauty <piece>` —
  path-traced Blender Cycles render (seconds): real gloss/metal/glass, vertex colours, soft shadows. Use it to judge
  materials and painted colour; use render() for fast iteration. `beauty(obj, "b.png", camera=cam, photo=img)`:
  through a solved photo camera (exact pose, focal length, principal point), next to the photo; `focus=(x, y, z),
  radius=` frames a close-up of a big asset; lighting `sky=0.35, sun=3.2, sun_dir=, exposure=, ground_color=` (a light
  ground bounces light into soffits/undersides like a sunny photo). The ground plane is
  dropped automatically for views from below (`ground=` forces it).

## Export, clients / optional extras
`export_glb(obj, "x.glb")` (Y-up; hierarchy, materials, anchors as node extras, clips → glTF animations, skins → glTF
skins), `export(obj, "x.glb"|"x.stl"|"x.obj"|"x.ply")`, `load("ref.glb"|"ref.obj"|"ref.stl")` (Z-up; materials and vertex
colours kept). CLI: `ag3nd export NAME out.glb [name=value ...] [--meta]` (`--meta` adds `out.glb.json`: card, params,
param specs and the Python source of the piece and the project modules it imports). `config.detail`,
`config.sharp_angle` (default 35°).

**Clients** store built pieces: a USD package, an engine's prefabs, files for another tool. Installed ones receive every
`ag3nd build` (ag3nd.toml `[clients] use = [...]` picks them; `AG3ND_CLIENTS=none` disables them), add file formats to
`export`/`load` and may support `use_asset(path, **params)` (reuse a stored asset; with params, rebuild it from its
embedded source). Their sections follow when installed.
CAD parts: build123d via `from_brep` / `use_brep` (section above). Optional (if installed):
`from ag3nd.uvtools import uv_unwrap` (xatlas atlas UVs).

## Tips that avoid common mistakes
- Build each piece in its own canonical frame (origin at a meaningful contact point), then place with mate/snap/at/place_on.
- Hard-surface: bevel profiles (`extrude(bevel=)`, `rect(corner_radius=)`, `.fillet()`), `offset_stack` for chamfered
  plates/caps, `pocket(chamfer=)` for recesses, `rounded_box`/`chamfer_box`. Organic: SDF + smooth unions, or
  sweeps with scale ramps; `displace` (+ `relax` with the sculpting module) for rocks/bark.
- Check numbers after every significant step (`describe`, `expect`, `section_report`), then render once to judge form.
  Zoom with `focus=` + `only=` when parts occlude each other; use `cut=` to see inside.
- Fewer triangles (when the brief limits them): explicit `segments=` on small round details; `sdf.mesh(reduce=| target_tris=)`, `.simplify(tol)`, `Solid.decimate(target_tris=)`.
- Errors carry a `hint:` line — read it.
