# Guide: stylized assets (hand-painted, toon, storybook game art)

Stylized is NOT "fewer polygons" or "primitives". It is a real object, understood structurally, then **simplified in
detail and exaggerated in shape** — by deliberate choices. A blockout with bright colours reads as unfinished.

## Keep the structure, change the shapes
- Count and keep what makes the object itself: spokes, windows, ribs, rings, storeys, fingers, rivet rows. A
  stylized windmill still has four sails with lattice; a stylized pistol still has a frizzen, pan and cock.
- Exaggerate what reads: the silhouette features (flared horn, big cap, chunky crank, tall roof, oversized lock),
  contact points (hands, feet, handles), and the "personality" parts. Shrink the boring middles.
- Proportion pushes of 10-40% are typical; pick 2-3 big exaggerations, not everything.
- Work in two passes when there are photos: a camera-matched STRUCTURE blockout (IoU ~0.9), then a deliberate
  stylization pass (outline IoU typically 0.75-0.88). In round 5 every faithful replica scored 4/10 for stylization.

## Shape language
- Big / medium / small forms ~ 60 / 30 / 10 of the visual weight; leave rest areas calm, cluster detail at focal points.
- Round = friendly, square = sturdy, triangle = dangerous/fast — choose per asset and repeat it.
- **No parallel lines, no ruler-straight edges:** taper (top narrower or wider), lean verticals 1-4 deg, bow long
  edges (`irregular(amount=1-3% of size, scale=0.5-1 x size)`, `deform.taper/bend`, Lattice). Low-frequency wobble,
  smooth surfaces — never fine noise.
- **Chunky, varied bevels:** primary forms 5-12% of their size, secondary 2-5%, tiny parts get relatively bigger
  bevels so they still catch light. Same radius everywhere = CAD look. SDF smooth unions with generous k for
  organic joins; `offset_stack`/`extrude(bevel=)`/`rounded_box` for hard props.
- Thick rims and edges: plates, sheets, rims and frames are thicker than real (sheet metal 2-4x).
- **Taut, not inflated.** SDF smooth unions and noise at a game voxel size read as melted clay or crumpled bread
  (cast elbows, thatch caps); hero forms come out better as sweeps/lofts with collars and structured rows. Pressed
  tin, carved wood and thatch have crisp ridges and flat-ish faces between them.
- Exaggerated layering still needs ONE silhouette line: stacking the same motif (identical courses, cushions, rolls)
  reads as a wedding cake or pagoda — vary heights >= 20%, keep steps small, save fat rolls for 1-2 places.
- Repeated elements: exaggerated gaps between planks/tiles/stones, rounded corners, lognormal size variation,
  slight rotation, per-instance tints (`tint=rand.tints(n, value=0.1)`).

## Painted colour (vertex-colour tints, not photo textures)
<!-- module: paint -->
```python
from ag3nd import masks as mk
obj = tint(obj, mk.height(z_bottom, z_top), (1.0, 0.95, 0.85), strength=0.35)       # light tops, warm
obj = tint(obj, mk.occlusion(obj), (0.20, 0.18, 0.35), strength=0.45)                 # cool painted shadows
obj = tint(obj, mk.convex(obj).smoothstep(0.5, 0.85), (1, 1, 1), strength=0.25)      # edge highlights
obj = breakup(obj, amount=0.06, hue=0.02)                                              # hand-painted variation
```
- Curvature masks measure at a radius (default 1.5% of each part): an edge rounded at about that radius reads ~0.8-1,
  flat ~0. Thin parts (spindles, rods, wires) are convex ALL ROUND (0.5-1) — paint turned/swept parts along their own
  profile instead (crowns light, grooves cool: a 1-D mask from the lathe profile), or pass a smaller radius=.
- Under deep overhangs of a SUNNY reference, paint warm bounce light (orange/ochre), not cool near-black occlusion.
- Limited, harmonious palette: 3-5 hues + neutrals; saturated mid-tones, never pure black/white.
- Design colour layouts (patchwork, tiles, liveries) as clusters and big shapes with a rule, not per-cell random
  picks — strict alternation reads as a chessboard.
- Paint at the mesh's resolution: mask features >= ~3x the local edge length or let tint refine (`detail=`);
  finer masks draw the triangles (confetti, starbursts). Check close-ups (`render(..., focus=, radius=)`), not only full views.
- Value structure first: tops lighter, bottoms/undersides darker, separation between neighbouring materials
  (check the tiny greyscale tile of `ag3nd critique`).
- Materials mostly rough/satin (roughness 0.5-0.8); metal as painted metal with gradients and edge highlights,
  glass as a coloured, slightly opaque gradient.

## Matching a style reference
- Sample its palette (pixel colours), its exaggeration (head/body, cap/stem, wheel/body ratios via `edge_profile`),
  bevel size relative to parts, detail density, and how light is painted. Put your render next to it at the same
  size and compare those five things explicitly.
- Concept art / turnarounds: measure proportions from the art (`ref_grid(zoom=)`), match the silhouette with
  `match_view`, keep the shape language of the drawing (where it is round, where it is pointed).

## Characters / creatures from concept art
- Build forms from overlapping volumes (`sdf` ellipsoids/capsules + smooth_union, large k) — no tube limbs, no
  visible seams; hands/feet/face get the most care.
- Appeal: clear gesture line, simple big shapes with contrast (big/small, straight/curved), eyes and nose readable
  at thumbnail size.

## Before calling it done
Run `ag3nd critique <piece> --stylized` and answer its checklist: hero features vs uniform thickening, wobble visible
from the hero view, crisp profiles and bevels, value bands, painted (not vinyl) colour, readable focal details.

## Pitfalls
- "Stylized" used as an excuse for missing structure (a windmill with plank sails, a pistol without a lock).
- Photo-real micro noise, chips and grime on a painted-style asset.
- Uniform bevels and uniform saturation → plastic toy / CAD.
- Everything exaggerated → nothing is; pick the 2-3 hero features.
