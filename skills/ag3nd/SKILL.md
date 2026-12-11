---
name: ag3nd
description: Build 3D models as Python code with ag3nd (https://github.com/igor-elovikov/ag3nd), a functional geometry framework for code-writing agents. You write pieces as small scripts and get cached builds, cards (size, anchors, checks), renders and numeric probes, then export GLB/OBJ/STL or hand the pieces to a client that stores them (USD, game-engine prefabs). Use it to model, generate or edit 3D geometry such as props, products, parametric parts, furniture, vehicles, buildings, procedural meshes and kitbash parts.
---

# ag3nd: 3D modelling as code

ag3nd is a Python package (https://github.com/igor-elovikov/ag3nd). Geometry goes in and geometry comes out: there
is no scene state, selection or modes. Robust booleans (manifold3d), 2D profiles, sweeps, lofts, SDFs, deformers and
build123d CAD are composed in small scripts called **pieces**. The core only builds: it caches each piece and writes
its card and previews. Storing the result is the job of an export or a client (see "Deliver" below).

## Install and run
- Check first: `ag3nd --help`.
- Install the CLI as a uv tool: `uv tool install git+https://github.com/igor-elovikov/ag3nd`.
  Update it with `uv tool upgrade ag3nd`.
- Without installing: `uvx --from git+https://github.com/igor-elovikov/ag3nd ag3nd <command>`.
- Inside a Python project that imports ag3nd: `uv add git+https://github.com/igor-elovikov/ag3nd`.
- Never pip-install into an environment.
- Needs Python 3.12+. Renders are offscreen OpenGL through EGL, on a GPU or Mesa's llvmpipe, so they work headless.

## Docs come from the CLI (they match the installed version)
- `ag3nd api`: the agent API reference. Read it before writing a piece.
- `ag3nd api <name>`: the full docs of a function, class or method, e.g. `ag3nd api sweep` or `ag3nd api Solid.place_on`.
- `ag3nd api --full`: every public signature.
- `ag3nd guide` lists the craft guides (product, critique, image, scatter, organic, sculpt, damage, stylized, …);
  `ag3nd guide <topic>` prints one. Read the relevant guides before modelling.
- Conventions: meters, degrees, **Z up**, front faces **−Y**. Exports convert the axes; never convert them yourself.

## Project layout
`ag3nd init <dir>` creates `ag3nd.toml`, `pieces/` (one `@piece` per file) and `lib/` (shared helpers), plus an
example piece. In a host project (a game, an app), keep the ag3nd project in its own folder beside the host's assets
(e.g. `Ag3nd/` next to Unity's `Assets/`), not inside them. `.ag3nd/` (cache) and `build/` (cards, previews) are
generated: keep them out of version control.

```python
# pieces/crate.py
from ag3nd import *

@piece(notes="Beveled crate. Origin at floor center.")
def crate(size=P(0.6, 0.3, 1.2, unit="m", label="Size"), bevel=0.02):
    body = extrude(rect(size, size), height=size, bevel=bevel).material("wood")
    body = body - box(size * 0.7, size * 1.2, size * 0.08).move(0, 0, size / 2).material("dark_wood")
    expect(body, size=(size, size, size))      # recorded on the card as a check
    return body                                # Solid | Mesh | Group | build123d shape | dict (contract data)
```

## Pieces, contracts, hierarchy
- **One semantic part per piece.** Assemblies are pieces that `use()` other pieces. The cache rebuilds only what
  changed, every piece gets its own card and renders, and the hierarchy (named nodes, instances, pivots) follows
  from the pieces.
- **Contracts:** when pieces must agree, derive them from one source: a contract piece that returns a dict of curves,
  points and dimensions, or a small `lib/` module. Never copy numbers between pieces. Interfaces are named anchors;
  place parts with `mate` / `snap` / `span` on anchors.
- **Read cards, not sources,** of pieces you only assemble: `ag3nd card <name>`, `ag3nd catalog`.
- **Hierarchy:** name nodes for what they are (`wheel_FL`, `door_L/handle`). Repeated parts are instances (repeated
  `use()` shares one mesh). Every part that can move is its own node, with its origin on its joint axis.
- **CAD and direct modelling mix:** build123d ships with ag3nd (`import build123d as bd`; `from_brep`, `use_brep`, or a
  piece that returns a build123d shape). Use exact B-rep for fillets, shells and threads, and direct modelling where
  it is faster. Set the tessellation for how closely the part will be seen.
- **Parameters:** `P(default, min, max, ...)` marks user-facing parameters; `ag3nd sweep <piece>` builds the whole range.
- **Motion** is data: `Clip` keyframes on node paths, `group.animate(clip)`. Check poses with `group.pose(clip, t)`.
- **Build code** (`pieces/`, `lib/`) imports only ag3nd and what it ships with (numpy, scipy, PIL, trimesh,
  build123d), so the project rebuilds anywhere.

## The loop: build, measure, look, fix
1. `ag3nd build <piece> [name=value ...]` writes `build/<piece>/card.yaml` (bbox, anchors, params, checks,
   warnings) and `preview.png` (front/right/top/iso; groups also get `parts.png`). Exit code 1 means a check failed.
2. Read the card: failed checks, warnings (disconnected components, hierarchy lint, parameter specs) and sizes.
3. Look at the renders: `ag3nd render <piece> --views iso right --color-by part --only "wheel*" --cut y=0
   --focus x,y,z --radius 0.3`. Look where problems hide: undersides, backs, thin parts edge-on, joints, contact
   patches.
4. Measure: `ag3nd probe <piece> --section z=0.3 --contacts`, plus `describe`, `section_report`, `contacts` and
   `expect`/`check` in code. A claim is a measurement, not an intention.
5. `ag3nd critique <piece> --brief "..."` gives a critique sheet and checklist. First builds are schematic; plan at
   least two build → look → fix passes, fixing the most visible problems first.
- **Real objects** (products, vehicles, machines, buildings): work from real data, not memory. Turn known dimensions
  into checks and match orthographic views against drawings.
- **Helper scripts** (silhouette extraction, overlays, plots) go in `agent-work/` and run with uv:
  `uv run --with opencv-python agent-work/x.py`, or `ag3nd run agent-work/x.py` to have the project importable.
- Do not use Blender or other 3D apps for review; every image comes from ag3nd.

## Deliver to the host
- **Files:** `ag3nd export <piece> <out> [name=value ...] [--meta]`. The output suffix picks the format:
  - `.glb`: Y-up, with hierarchy, materials, vertex colours, anchors as node extras, clips as animations and skins;
  - `.obj`, `.stl`, `.ply`: one mesh, Z-up.

  `--meta` also writes `<out>.json` with the card, the params, the param specs and the Python source of the piece
  and the project modules it imports, so the asset can be rebuilt or tweaked later.
  In Python: `export_glb(obj, path)`, `export(obj, path)`.
- **Clients:** a client receives every build and stores it however the host wants. Examples are USD layers with the
  source embedded (ag3nd-studio), or engine prefabs with the scripts as metadata. To write one or to wire ag3nd into
  a host such as Unity, read `references/clients.md`.

## References (read when the task needs them)
- `references/workflow.md`: stages for bigger assets, orchestrating subagents, where problems hide, quality lessons.
- `references/images.md`: modelling from photos, drawings and concept art (camera solving, masks, IoU matching).
- `references/parametric.md`: models whose parameters a user will adjust (P() ranges, sweeps, presets).
- `references/clients.md`: the client interface, a project-local client example, and Unity integration.
