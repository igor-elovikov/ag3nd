# Guide: scattering and distributions (never uniform random)

Uniform random points (rng.uniform / rng.random positions, uniform size ranges) look artificial: real things
clump, keep their distance, and come in skewed size mixes. The eye spots both grids and white-noise "salt and pepper".

## Choose a point process by cause
| what | process | ag3nd |
|---|---|---|
| plants, mushrooms, rocks, debris, litter | clustered (seeds fall near parents, rocks gather at slope bottoms) | `scatter(process="cluster", clusters=, spread=)`, `rand.cluster_points` |
| trees in a mature forest, competing plants, crowds | even but not grid (competition) | `process="poisson"`, `min_dist=` (blue noise) |
| moss, grass patches, wet/dry zones | density field from a cause | `process="density", density=rand.noise_density(scale=)` or your own f(x, y) (slope, shade, distance to path/water) |
| planted rows, orchards, tiles, posts | grid + human jitter | `process="grid"` or `rand.jittered_grid(jitter=0.1–0.3)`, `rand.gaps_along(cv=0.1–0.3)` |
Mix them: e.g. trees = poisson, undergrowth = cluster around trees (density = distance-to-tree falloff),
grass = density field that avoids paths and rocks.

## Distributions for everything else
- **Size:** `rand.lognormal(median, spread 0.1–0.3)` for living things; `rand.power_law(xmin, xmax, alpha 2–3)` for
  rocks, debris, chips. Bigger items further apart (use min_dist ∝ size, or place big ones first, then small).
- **Rotation:** yaw is uniform only for rotationally isotropic things; wind, slope, light and use bias it
  (`spin_kappa=2–6, spin_mean=` von Mises). Tilt: small Gaussian (`tilt=3–8°`), lean downhill on slopes (`align=`).
- **Variants:** scatter 3–6 geometry variants (`rand.variants(make, n)`) and per-instance tints
  (`g.add(..., at=mats, tint=rand.tints(n))`) — keeps instancing, kills the clone look. Assign variants BY SPACE
  (a drift, a clump, one tree's leaves share a variant and age), not round-robin: splitting one clustered set into
  random variant families makes each family a random thinning that reads as an even sprinkle.
- **Flat debris lies down:** leaves, bark, paper, planks: `scatter(..., max_tilt=15)`.
- **Ground cover is a mat, not points:** at any sensible count, discrete leaves can't cover a floor. Colour the ground
  as the litter (tint with the same cause field), then add clumps/packs/drifts as geometry where the cause is strongest.
- **Sinking:** objects partly sink into soft ground (`sink=` 2–10% of height), rocks more than plants.
- **Edges & transitions:** density falls off near paths/buildings/water; rocks collect at the foot of slopes and in
  stream beds; vegetation thins on steep slopes (`max_slope=`).

## Verify with numbers
`rand.regularity(points)` → Clark-Evans R: ~1.0 uniform random (bad for natural), 1.2–1.6 even/blue-noise
(managed/hand-placed), > 1.6 grid, < 0.9 clustered (natural). `naturalness(group, organic=True)` checks every
instance family for identical scales/orientations and uniform layouts.
