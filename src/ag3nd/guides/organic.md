# Guide: organic and natural forms

Secondary forms (planes, bulges, creases, a jaw pushed 15 %), lumps and local reshaping: `ag3nd guide sculpt`
(remesh → soft() / relax(weight=) → clay + surface-noise check).

Organic ≠ blobby. Read the form as **gesture + volumes + flow + surface**.

## Form
- **Gesture first:** one main curve per form (a spine for a creature, a lean for a tree, a sag for a branch).
  Build along a spline (sweep/loft/along_path/sdf.from_curve), never a straight axis.
- **Taper everything:** limbs, branches, stems, horns, tails taper and bulge (scale ramps with keys, not linear).
  Joints are thicker than the shafts between them; tips get pointed or rounded deliberately.
- **Overlapping volumes:** muscles/rocks/roots are separate masses blended with `smooth_union(k)`. k ≈ 20–40% of the
  smaller radius; too big = melted, too small = glued-on balls.
- **Asymmetry:** offset left/right by 2–8% in size and position, tilt the head/cap/crown a few degrees.
- **Contrast of curvature:** pair soft long curves with a few tighter accents (brow, knuckle, rim, ridge). All-soft
  reads as plush; all-tight reads as faceted.
- **Avoid tubes:** constant-radius cylinders read as pipes. Use radius ramps, elliptical sections, flattened
  undersides (`& sdf.plane`) and twists.

## Surface (layered displacement, big → small)
1. Large: lattice / bend / irregular(amount≈2–5% of size, scale≈size) — breaks the primitive.
2. Medium: `displace(kind="ridged"|"fbm", amount≈0.5–2%, freq≈3–8 per object)` — ridges, lumps, strata.
3. Small: only where it reads at game distance (bark grooves, scales via voronoi, pores via texture later).
Anisotropy: stretch noise along growth (bark along the trunk: `fn=` with scaled coordinates).

## SDF tips
- voxel ≤ smallest feature / 3; `round()` / k ≥ 2–3 voxels; sharp features (claws, ear tips, eyelids) as separate Solids.
- Flat bases: `& sdf.plane("-z", ...)`; carve with `smooth_difference`.
- Clean shading: keep `shade_smooth(60–80)` (SDF meshes default 70); `relax` 3–6 for large smooth products.
- A lighter mesh without lumps: mesh FINE and decimate onto the surface — `field.mesh(voxel=0.6 mm for a 35 cm
  character, target_tris=20000)`; coarse voxels + reduce shade as lumps and facets (round 5 sprite).

## Colour breakup
Use 2–4 materials or tints: darker in crevices/undersides, lighter/sun-bleached on exposed tops, tips different
(fox tail tip, coral tips, mushroom cap underside). `paint(obj, region, material)` with an SDF/noise region.

## Plants & trees
Branching: lengths and radii shrink by ~0.6–0.8 per generation (with ±15% lognormal noise), angles 25–55° with
von Mises spread, phototropism (tips bend up), gravity sag on long branches. Foliage: clumps (cluster process),
not one ball; leaves/needles as cards in clusters at branch tips, varied tint per clump.
