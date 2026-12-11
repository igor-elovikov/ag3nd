# Guide: damage — chips, cracks, dents, wear (irregular, never uniform)

Geometry only: structural edits to form and silhouette. Colour (grime, rust, fade, moss) is the weathering guide
(vertex paint module).

## Principles
1. **Exposure decides location.** Damage concentrates on convex edges and corners, top surfaces, protruding parts,
   and contact points (where it was hit, dropped, walked on, grabbed). Sheltered concave areas stay intact.
2. **Sizes follow a power law.** Many tiny chips, some medium, very few big bites (`rand.power_law`, alpha 2–2.5).
   Never all the same size.
3. **Events cluster.** An impact makes one bigger chip with collateral small ones around it; long undamaged runs
   between clusters are normal. Uniform "every 10 cm" damage looks procedural.
4. **One story per object.** Decide what happened (age, a fall, a fight, weather) and make all damage agree with it.
5. **Depth varies.** Shallow flakes on edges, deeper bites at corners; cracks start at corners/holes/thin sections
   and taper; dents are smooth and wider than deep.
6. **Fresh vs old.** Fresh breaks may use a lighter variant of the part's own material (`material=`); old damage
   is rounded (wear after chipping).

## Tools
- `chip_edges(obj, density=chips/m, size=(min, max), alpha=2.2, clustering=0.6, corner_bias=3, depth=0.7, material=)`
  — irregular convex bites out of sharp convex edges; corners favoured; clustered impact sites.
  Stone blocks: density 6–15/m, size 0.5–8% of the block size. Wooden furniture: density 2–5/m, small sizes,
  depth 0.4 (splinters). Concrete kerbs: high density on the top edge only (chip the edge region you pass in).
- `wear_edges(obj, amount, refine=edge_len)` — erodes convex edges with patchy noise (run after chipping to age the
  chips). amount 0.2–1% of size.
- `crack(obj, start=, direction=, length=, width=, depth=, branches=)` — jagged tapering crack following the surface;
  start at a corner, hole or stress point; 1–3 per object, not a net.
- `dent(obj, center, radius, depth)` — impacts on metal/wood; refine first.
- `dent(obj, center, radius, depth, normal=)` — pass normal= on thin sheets (fenders, panels).
- Order: base form → bevel → irregular → chip → wear → crack.

## Story audit (do this before calling it done)
List every material and damage element and ask "what age/event does this imply?" — fresh pale breaks next to
moss-covered rubble, crisp blocks on a 130-year-old heap, clean drums in a ruin are contradictions the critic sees
immediately. Pick one story and make every element agree.

## Checks
- Render a close-up (`render(obj, focus=corner, radius=...)`) and a full view: damage must read at game distance
  and must not look evenly sprinkled. If in doubt, fewer but bigger events.
