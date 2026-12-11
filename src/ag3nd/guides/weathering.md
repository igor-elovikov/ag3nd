# Guide: weathering — colour from causes (masks → paint / tint)

Vertex paint and material damage. Geometry damage (chips, cracks, dents, wear) is the damage guide.

## Tools
- Colour = masks from causes (`ag3nd api masks`): `tint()` for soft layers, `paint()` for distinct materials.
- Order after the geometry: paint (distinct materials: rust, moss, bare metal) → tint (grime, fade, damp last).
- Repeated elements: per-instance tints keep instancing (`g.add(..., tint=rand.tints(n, value=0.1))`).

## Weathering recipes (masks; never one height cut, never per-triangle confetti)
```python
from ag3nd import masks as mk
sky, occ = mk.exposure(scene, "sky"), mk.occlusion(scene)
fade  = tint(obj, sky * mk.facing("+z") * mk.noise(0.4, seed=1).remap(0.2, 0.8), (0.85, 0.82, 0.76), strength=0.35)
grime = tint(fade, (occ * 0.8 + mk.cavity(obj) * 0.5).clip() * mk.noise(0.15, seed=2).remap(0.3, 0.9),
             (0.12, 0.10, 0.08), strength=0.6)
mud   = tint(grime, mk.ground(z=0, height=0.35, wobble=0.1) * mk.spots(0.08, coverage=0.5, seed=3), (0.33, 0.25, 0.17))
rust  = paint(mud, (mk.convex(obj).smoothstep(0.3, 0.6) * mk.noise(0.05, seed=4).smoothstep(0.45, 0.55)), "rust",
              on="paint*")                                  # paint loss on hit edges only
runs  = tint(rust, mk.drips(mk.sample_where(rust, mk.convex(obj).smoothstep(0.5, 0.7), 10, seed=5), length=0.25,
             width=0.025), (0.45, 0.24, 0.12), strength=0.7)    # rust runs start at a source and taper down
```
- Mud and splash come FROM somewhere (wheels throw a fan backwards/up; rain splashes 20-40 cm up walls) — use
  mk.near(source)/directional masks, not a horizontal band ("bathtub ring" is the classic tell).
- Rust starts at chips, seams, bolts and water traps and runs down; sun fade sits on surfaces that face the sky.
- Colour breakup must be LOW-frequency relative to the mesh and aligned with geometry; fine patterns (lichen
  rosettes, moss cushions, leaf litter) are geometry decals, not noise-thresholded paint. Rule of thumb: mask
  features >= 3x the local edge length, or let tint/paint refine (`detail=`); finer masks draw the triangles
  (shards, starbursts on fan-triangulated caps). `max_tris=` is the TOTAL triangle cap of the result: a value below
  the current count disables refinement.
- Dark and black paint: darker grime is invisible on it. Grime there reads as a SHEEN change (oily satin vs dusty
  matte: `paint()` into a rougher/glossier variant) plus deposits that are LIGHTER or warmer than the paint (grey
  ash on a smokebox, brown oil film, road dust).
- Curvature masks are physically normalised (2 x mean curvature x smoothing radius): smooth surfaces read ~0, sharp
  edges ~1; thresholds depend on the radius, so check them with `masks.show(obj, mask)`.

## Story audit
Every colour layer implies an age or an event: pale fresh breaks next to moss, clean drums in a ruin and sun fade on undersides are contradictions. Pick one story with the geometry damage and make every layer agree.
