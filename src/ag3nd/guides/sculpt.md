# Guide: sculpting by code (remesh, soft transforms, local smoothing)

Primitives, booleans, lofts and SDF unions give the BIG forms. The secondary forms that make an asset read as made,
not generated, need local edits:
- the jaw a little wider at three-quarter height;
- a cap lip flared;
- a beltline bowed 4 cm;
- a bow raised 1 m;
- a lump smoothed away.

Those are soft transforms and brushes. They are code, so they are reproducible, parameterisable and cached like
everything else.

## Workflow
1. **Base forms:** primitives, lofts, SDF smooth unions, booleans. Get proportions and silhouette right first
   (camera match, IoU).
2. **Even topology:** `part = remesh(part, edge=...)`, near-equilateral triangles at the edge length the edits need.
   Use about 1/40–1/80 of the part size for sculpting.
   - Creases, open boundaries and material borders stay crisp.
   - Tint is carried over.
   - Brushes on slivers and fans give dents and streaks, so always remesh first.
3. **Local edits:** `soft()` with a weight field, plus `relax(weight=)` for smoothing. The weight is any mask:
   - `masks.falloff(point | points | curve | solid, radius, profile=)`: straight-line distance; profiles 'smooth',
     'sphere', 'root', 'sharp', 'linear', 'constant'.
   - `masks.geodesic(part, points, radius)`: distance along the surface. Use it when the falloff must not jump across
     a gap: one lip, one finger, the outside of a fold.
   - Products with other masks: `falloff(...) * masks.facing("-y") * masks.height(z0, z1)`.
4. **Check form, not colour:**
   - `ag3nd critique` has a clay tile (form only) and a surface-noise map (red = lumpy shading).
   - Its report lists per-part noise with hotspots classified as "lumps" (smooth surface: remesh + relax there)
     or "detail" (forms a few triangles wide at this density: expected faceting).
   - Compare numbers before/after on the same part at the same triangle count (a reducing remesh raises them even
     when the forms improve); judge in the clay tile.
   - `mesh_quality(part)` gives triangle shape, valence and slivers.
5. **Reduce** (when the brief sets a triangle budget, or the dense mesh is too heavy):
   `remesh(part, tris=N, density=masks.falloff(head_pt, r), ratio=3, adaptive=0.5)` at the end: sculpt dense, ship
   lighter, and put the triangles where the forms are (head, hands, joints), not on the calm tail and back.
   A uniform reduction starves the focal areas, which then facet.
   - Judge the reduction with `surface_fidelity(reduced, dense, region=masks.falloff(face_pt, r))`: normal
     deviation from the dense sculpt, lower = closer. Unlike surface_noise it does not punish intended detail, so it
     compares reduction strategies (uniform vs density, ratio 3 vs 4) directly.
   - Thin parts (gill blades, fins, ears) thinner than the triangles collapse: remesh warns; give them their
     own remesh with more triangles, or keep them as separate meshes.
6. **Paint last:** tint and paint after sculpting. They follow the new surface, and remeshing carries existing
   tint over.

## soft() recipes
```python
from ag3nd import masks as mk
# widen a jaw 15 % at 3/4 height (scale about the weighted centre of the region)
head = soft(head, mk.falloff(jaw_pt, 0.04) * mk.facing("-y"), scale=(1.15, 1, 1))
# raise the bow of a hull 1 m with a long smooth falloff (sheer)
hull = soft(hull, mk.falloff(bow_pt, 8.0), move=(0, 0, 1.0))
# bulge a cheek / dent a cushion along the normal
face = soft(face, mk.geodesic(face, [cheek_pt], 0.02), inflate=0.003)
# lean a building progressively: weight grows with height, rotate about the base edge
house = soft(house, mk.height(0, 9), rotate=((1, 0, 0), 2.5), pivot=(0, 0, 0))
# bow a beltline: a soft strip along a curve
body = soft(body, mk.falloff(Polyline(belt_pts), 0.15), move=(0, 0, 0.04))
# smooth a lumpy patch the critique flagged (remesh first on coarse meshes)
body = relax(remesh(body, edge=0.004), 20, weight=mk.falloff(hotspot_centre, 0.05))
```
- Combine `move`, `scale`, `rotate`, `inflate` and `fn` in one call.
- `pivot` defaults to the weighted centre of the region.
- The mesh is refined where the weight changes (`detail=`, `add_tris=`).
- `soft()` warns when triangles fold over. Use a wider falloff or a smaller transform, or split the edit into
  steps.
- The edit is weight x transform. A falloff centred inside the volume (a joint, a bone point) peaks far below 1 on
  the skin: a builder asked for +14 % jaw width and got +9 %, a 9 % waist pinch gave 1 %. `soft()` warns when the
  surface peak is below 0.5; pass `normalize=True` (surface peak -> 1), centre the falloff on the surface
  (`surface_anchor`, `closest_point`), or use a larger radius. `verbose=True` prints what the edit achieved.

## Addressing the edit (agents can't drag)
- **Anchors:** `part.anchor("top").pos`; `surface_anchor(part, face="front", u=, v=)` gives a point ON the surface.
- **Photos:** back-project clicked pixels through the solved camera (`cam.ray`) onto the model (`rays()`), then
  edit exactly where the photo shows the form ("the jawline in photo 2").
- **Critique hotspots:** `surface_noise()` returns the centres and radii of the lumps.
- **Measurements:** `scan_line` / `edge_profile` widths against the model's own sections give the % to push.

## Pitfalls
- **Editing coarse or sliver meshes:** dents, streaks and folds. Remesh first.
- **Straight-line falloff across a gap:** both lips or neighbouring fingers move together. Use `geodesic()`.
- **One huge edit:** it folds. Do several smaller ones with growing radius.
- **Global smoothing to fix one lump:** it melts every crisp form. Smooth locally with `weight=`.
- **Sculpting a shape that should be modelled:** panel lines, bolts and hard bevels are features and booleans,
  not soft transforms.
- **Cutting into a decimated mesh:** `crack()` / `pocket()` on QEM-decimated faces (a few huge triangles) leave
  sliver fans that shade as starbursts. Remesh before cutting, or `remesh(part, edge=)` after (creases stay crisp).
- **Crisp markings as tint on game-density triangles:** vertex tint smears or steps on 2-3 cm triangles. Use
  `paint()` into a second material (the mesh is refined along its border, so the edge follows the mask) or
  geometry decals.
