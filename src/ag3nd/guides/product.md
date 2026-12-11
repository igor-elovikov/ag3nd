# Guide: products, CAD and machines (clean hard surface)

For clean assets the critic judges precision, construction and surface quality — not wear.

## Before modelling: research the layout
- Named products: find the real part order, proportions and control map (sources; dimensions; which ring/button is
  where) and write it into PLAN.md before blockout. Memory is the most common source of likeness errors.
- Machines: write the FUNCTION trace — load path, lubricant/seal path, airflow/cable runs, assembly and disassembly
  order, tool access to every fastener, how each part is retained and located.

## Construction
- Choose the tool per part. CAD (build123d, `ag3nd api from_brep`) for precise mechanical parts: exact fillets
  between faces, shells with constant wall, drafts, threads, hole patterns, filleted booleans, sheet metal. Direct
  modelling for what CAD fights: organic grips and cushions, SDF blends, deformed or sculpted surfaces, scattered
  details. Mix both in one asset: tessellate the CAD part (`from_brep`) and boolean or assemble it with the rest.
  Tessellate fine enough for the closest view (`angular_tolerance` 0.1 on visible fillets) and check with zebra.
- Blended bodies: build the main body from ONE outline/loft (2D fillets, `offset_stack`, `loft(heights=)`) rather
  than unioning boxes and filleting afterwards (B-rep fillets on unions fail; mesh joins leave creases).
- Every edge broken; concave fillets matter as much as convex; primary forms get bigger radii than details.
- Parting lines and gaps (0.2-0.5 mm), flush inserts with a reveal, draft on moulded/cast parts, fasteners with
  real heads, cosmetic threads only where they show.
- Thin walls and edge distances: material around loaded holes >= ~1x the hole diameter; check sections.

## Surface quality (hero curved surfaces)
- Use structured meshes (lofts/sweeps with explicit rows) on curved hero surfaces; long sliver fans produce
  crumpled highlights under smooth shading — check the wireframe tile of `ag3nd critique`.
- Ribs, knurls and grip textures: crisp (split normals), sized to read; skip geometric micro-texture that only a
  normal map would carry.

## Materials
- Separate materials by value AND roughness (matte body 0.55, rubber 0.9, satin metal 0.35, gloss 0.1); printed
  markings small and crisp (engrave/emboss/paint); glass needs depth behind it (rings, baffles), not a flat disc.

## Mechanisms and robots
- Joints have real axes with actuator housings; mass sits where function needs it (thick thighs/calves on a biped,
  linear actuators at the ankle), cables have short service loops clipped near joints.
- Poses: check balance (centre of mass over the support), clearances between moving parts across the range, and
  contact where hands/feet/tools touch (`expect(touching=...)`).

## Checks that matter (avoid tautologies)
- Dimensions vs spec, named fits at the mean of their tolerance band (both parts measured), running clearances
  between moving and static groups, wall/edge distances, thread engagement, seal squeeze; `ag3nd critique --clean`.
