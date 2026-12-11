# Guide: imperfection (making things look made, used and real)

Perfection is the strongest tell of a generated model. Add imperfection deliberately and **non-uniformly**.

## Human-made objects
- **Nothing is perfectly straight:** planks bow (irregular(amount≈0.3–1% of length, axes=(0,0,1))), walls lean
  0.2–1°, roofs sag between rafters, shelves sag under load.
- **Hand-placed repeats:** bricks, tiles, planks, rivets, books get small offsets/rotations: `jitter_transforms(mats,
  pos≈1–3% of size, rot≈0.5–2°)`. Mass-produced industrial parts: much less (0.1–0.3°) — match the story.
- **Edges:** real edges are never razor sharp — bevel/chamfer them (profile bevel, rounded_box) at 1–3% of size;
  then wear the exposed ones (`wear_edges`).
- **Variation:** planks of slightly different widths (`rand.gaps_along(..., cv=0.1–0.2)`), books of different heights,
  stones of different sizes (lognormal) — never identical clones in a visible row.
- **Colour breakup:** per-instance tints that keep instancing (`g.add(..., at=mats, tint=rand.tints(n, value=0.08))`),
  `breakup(obj, amount=0.05–0.1)` for value variation inside a part, `tint()` with exposure/occlusion masks for
  grime at the bottom, bleaching on top, darker where hands touch.

## Match imperfection to the story type (the most common over-correction)
| story | what "imperfection" means | avoid |
|---|---|---|
| clean product / CAD / new machine | precise geometry, every edge broken, parting lines and gaps, fastener clocking, draft on moulded parts | random jitter, chips, grime |
| museum / conserved piece | crisp, slightly hand-made; wear = **sheen change** (polish where touched) and tiny rub-throughs | brown "wear" stains, colour blotches |
| used everyday object | polish + light grime where hands/feet go, small dents/scuffs at contact points | evenly sprinkled damage |
| neglected / weathered / ruin | fade, rust runs, chips, moss, dirt — all from exposure and one story | random noise coat, mixed age signals |
| stylized | imperfection is drawn into the SHAPES (wobbly lines, leaning, exaggerated wear) and painted gradients | photo-real micro noise |

## Natural objects
- Strata, cracks and grain run in one direction per object (anisotropic noise along it).
- Weathering rounds exposed convexities first; concavities collect dirt/moss (paint them).

## Displacement layering
| layer | amplitude (of object size) | wavelength | tool |
|---|---|---|---|
| shape break | 1–5% | 0.5–2 × size | irregular(), Lattice |
| forms | 0.3–1% | 0.1–0.3 × size | displace(fbm/ridged) |
| detail | 0.05–0.3% | small | displace(voronoi/perlin) where it reads |
Always vary amplitude over the surface (multiply by a low-frequency mask) so it isn't an even "noise coat".

## Where imperfection goes (story first)
Touched → worn/polished; hit → chipped/dented; walked on → hollowed/smoothed; rained on → streaks/moss on top,
dirt at the base; stressed → cracks starting at corners and holes.
