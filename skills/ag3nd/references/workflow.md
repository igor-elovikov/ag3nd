# Workflow for bigger assets

A staged way of working that held up across six evaluation rounds. Use it unless the task is small.

## Stages
1. **Plan** (a `PLAN.md` beside the project is a good place):
   - what the object is and its story (age, use, damage, or clean and new);
   - the structure inventory: counts of every repeated element, and what passes in front of what;
   - scale cues; visible vs inferred parts;
   - the piece list with contracts, the build order, and the tool for each part;
   - the scene hierarchy and what moves.
2. **Contracts first:** shared dimensions, curves and points, so that pieces built separately fit.
3. **Blockout:** big forms only. Get proportions and silhouette right with numbers (bbox, `expect`, a camera match
   for images). Proportion errors are the most expensive to fix later.
4. **Build pieces:** medium forms, then construction logic (joints, thickness, supports, fasteners), then the small
   details that read.
5. **Review and assemble:** check every piece's card, renders and checks; then the assembly: `contacts()`,
   hierarchy, silhouette.
6. **Verify:** numbers and close-ups, the critique sheet (`ag3nd critique <scene> --brief "..."`), the hidden sides.
7. **Polish:** imperfection, wear and colour where the brief wants them (`ag3nd guide imperfection`, `damage`,
   `stylized`).

## Orchestration (when you can spawn subagents)
- **When to delegate:** the asset has several complex pieces (a creature's body and wings; a vehicle's chassis, cab
  and wheels; a robot's limbs). Write the plan and contracts, give each complex piece (or piece family) to a
  subagent, then review and assemble.
- **Brief each subagent with:**
  - the piece's contract: frame and origin, anchors, interfaces, bounding size, materials;
  - the shared lib/contract it must use;
  - the references that apply;
  - what "done" means: checks to pass, images to return.

  Subagents do not edit other pieces or the contract; they report problems with it.
- **Order** by dependency: contracts → base forms other pieces hang on → dependent pieces → assembly. Independent
  pieces can be built in parallel.
- **Review each returned piece as a gate:** its card, renders from the sides that matter, and a test assembly with
  its neighbours (`contacts`). Send it back with concrete fixes, and accept it only when it fits the contract.

## Where problems hide (a blind critic found most issues here)
- the underside and the back; sheets edge-on; both faces of every thin sheet;
- joints, hands, feet and contact patches in close-up (`render(focus=, radius=)`, `only=[...]`);
- straight-on against the background (see-through gaps); the wireframe (slivers, fans);
- moving parts at their limits (`group.pose(clip, t)` + `contacts`).
- Check every removal against the brief: a critic's "delete X" once removed a part the brief required.

## Quality lessons
- **First builds are schematic:** primitive shapes, perfect symmetry, even spacing, identical repeats. Plan at
  least two build → look → fix passes; fix the top 3 issues per pass, most visible first.
- **Reads beat accuracy:** "a helmet, not a bell" or "sausage fingers" sink a model with good numbers. Check the read
  at thumbnail size and in close-up.
- **Hidden-side construction must be real:** no parts passing through each other, no cores poking through shells,
  no parts floating 2 mm off.
- **Clean products:** precise geometry, every edge broken (bevel 1–3 % of size), tight constant-width panel gaps,
  parting lines and fastener logic, smooth continuous shells blended before seams are cut, no random wear.
- **Props match the hero's style;** accessories are judged as hard as the hero.
- **Detail goes where it shows** (faces, hands, joints, rims), not evenly.
