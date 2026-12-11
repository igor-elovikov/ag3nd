# Guide: the critique loop (build → look → critique → fix, repeated)

A first build is a draft. Agents reliably produce "schematic" results — correct parts, primitive shapes, perfect
symmetry, even spacing, one flat colour — unless they deliberately critique and revise. Plan for it.

## Protocol (minimum 3 passes for hero/organic assets, 2 for props)
1. **Blockout.** Big shapes only. Check proportions with numbers (bbox, expect) and the silhouette. Fix now —
   proportion errors are the most expensive to fix later.
2. **Build pass.** Medium forms + construction logic (joints, thickness, supports).
3. **Critique pass.** `ag3nd critique <piece> --brief "what it should be" [--organic | --clean]` writes
   `critique.png` (hero/low/back 3/4, top, underside, wireframe, tiny greyscale value render, silhouettes) and
   `critique.md` (automatic flags + checklist; --clean adds the function-trace checklist for CAD/products/machines). Look at the image,
   then answer every checklist item with a concrete observation. Finish with the **top 3 fixes**, most visible first.
   - Prefer an independent critic: if you can spawn a subagent, give it ONLY the critique sheet, the brief and
     reference images (not your code or reasoning) and ask for the checklist + top 3 fixes. Self-critique is biased
     towards what you meant to build; a blind critic sees what you actually built.
   - Be harsh on: generic blobs/boxes, tube limbs, perfect symmetry, even spacing, identical repeats, missing
     wear/story, single flat colours, details that are too small to read or all the same size.
4. **Fix pass.** Address the top 3 (not 10 small things). Rebuild, re-render the same views (`compare(before, after)`
   shows what changed).
5. **Repeat 3–4** until the critique finds no major issue. Then a final detail/polish pass (imperfections, damage,
   colour breakup) — see `ag3nd guide imperfection` and `ag3nd guide damage`.

## Look where the problems hide (the external critic found most issues here)
- **Underside and edge-on:** bellies, chassis, wings and sheets seen edge-on, the back of everything.
- **Layer views:** `render(obj, only=["terrain*"])`, `only=["leaf*"]` — one layer at a time from the top exposes
  confetti colours, stamps and gaps that the composite hides.
- **Close-ups at hero detail:** `render(obj, focus=(x,y,z), radius=0.2, views=[...])` on joints, hands, feet,
  wheels/contact patches, broken ends, corners.
- **Straight-on against the background:** see-through joints and slots show only like this.
- **Wireframe tile:** slivers and fans that shade as creases; wasted density on hidden faces.
- **Value tile:** do neighbouring materials separate in greyscale at thumbnail size?
- Critics are right about READS; check their claims about proportions against measurements before following them.

## How to judge (cheap tricks that work)
- **Squint test:** the silhouette sheet must read as the object with no shading. If it doesn't, no detail will save it.
- **Detail hierarchy:** roughly 60% large forms / 30% medium / 10% small. Uniform detail everywhere is noise;
  no small detail is "CAD".
- **Rule of irregularity:** anything that grew, weathered or was made by hand is never exactly straight,
  symmetric, evenly spaced or identical. Check every repeated element.
- **Story:** what happened to this object? Where is it touched, hit, rained on, walked on? Put wear there.
- **Compare with reference:** if you have images, `match_view` + side-by-side beat memory.

## Numbers that flag naive results (`naturalness(obj, organic=True)`)
- axis-aligned surface > 35% on an organic asset → boxy; > 85% on a prop → schematic.
- mirror IoU > 0.995 on organic → too perfect (aim 0.93–0.99).
- instance scale cv < 0.03 → copy-paste; yaw spread < 2° → copy-paste.
- scatter Clark-Evans R 0.9–1.2 → uniform-random look; natural clumping is R < 0.9 (see `ag3nd guide scatter`).
