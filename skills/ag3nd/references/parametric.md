# Parametric models

When a person will adjust the model (sliders in a tool, variants in a game), design for it.

- **Expose the user-facing parameters on the product piece with `P()`** (`ag3nd api P`): give each a range, a step,
  a unit and a label a person understands ("Seat height", not `h2`). Keep tuning constants as plain defaults; they
  stay internal. Five to twelve parameters make a good panel. Group related ones by naming (`leg_*`, `top_*`).
- **Every dependent dimension follows the parameters.** Derive positions, counts and sizes from them, with no
  hard-coded numbers that only fit the defaults. Counts that depend on a length (slats, rungs, bolts) are computed,
  and spacing stays sensible at both ends of the range. Anchors move with the geometry.
- **The whole range must build and hold:** run `ag3nd sweep <product>` (min, max, corners, choices, random samples)
  and fix every failing sample. Keep the same checks as the default build (`expect`, `contacts`). If a combination
  cannot work, narrow the range rather than leave a broken corner.
- **Rebuilds must be fast enough to feel live:** a parameter change rebuilds the product and the sub-pieces whose
  params changed; everything else comes from the cache. Put expensive work (sculpts, remeshes, SDF meshing) in
  sub-pieces whose params rarely change, and pass them only what they need. The sweep prints build times.
- **Variants:** a variant is a set of params. Build one with `ag3nd build <product> width=0.6 shelves=3`, or export it
  with `ag3nd export <product> out.glb width=0.6`.
- **Report:** the parameter table (name, range, unit, what it drives), the sweep result, rebuild times, and any
  combination you excluded.
