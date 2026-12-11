# Changelog

## 0.8.0a1 — core package, clients, skill
**ag3nd is now only the geometry core**, installable with uv from GitHub
(`uv tool install git+https://github.com/igor-elovikov/ag3nd`), with an agent skill (`npx skills add igor-elovikov/ag3nd`).
- **Clients** (`ag3nd.clients`): the core builds pieces and keeps its cache, cards and previews; every build goes to the
  active clients as a `Build` (geometry, card, params, key, previews, and the Python source of the piece and the
  project modules it imports). Clients come from the `ag3nd.clients` entry point group, or are a `module:Class` in the
  project (`[clients] use = [...]` in ag3nd.toml; default every installed one; `AG3ND_CLIENTS` overrides). They can add
  file formats to `export`/`load`/`ag3nd render`, `use_asset()` reuse (`asset_key`, `asset_project`), `ag3nd` subcommands
  (`ag3nd.commands` entry points) and a section of `ag3nd api`. `Project.cached(key)` returns any cached build.
- **`ag3nd export <piece> <file> [--meta]`:** a piece to .glb/.obj/.stl/.ply (or a client's format); `--meta` adds the
  card, params, param specs and sources as JSON.
- **USD, packages, the job server and the web UI moved to ag3nd-studio** (a separate project: `ag3nd_studio.client` is
  the `usd` client; `ag3nd pack | unpack | library | asset | recap | serve` come from it). The core no longer depends on
  `usd-core`; `export_usd`/`load_usd` are `ag3nd_studio.usd`.
- **Skill** (`skills/ag3nd`): install and docs via the CLI, pieces and contracts, the build → measure → look loop,
  delivery (export, clients), with references for bigger assets, reference images, parametric models and clients
  (a worked host client, Unity notes).
- `manifold3d` is capped below 4 (4.0 removed `FillRule`), so fresh installs resolve a working version.
- The evaluation rounds (`evals/`, `report/`) were removed.

## 0.7.0a1 — USD packages, reuse, React web UI
- **Agent models:** defaults are the frontier models: Claude `claude-opus-5-5` xhigh, Codex `gpt-6.2-astra` xhigh,
  Antigravity `gemini-4-carbon` high (Carbon has no xhigh). The new-job form picks the
  model from a dropdown of named models per agent (`Agent.models`: id, label, and the efforts a model takes when fewer
  than the agent's, e.g. `gemini-4-hydrogen` up to xhigh, `gpt-oss-120b` medium only); `submit` checks the effort
  against the model. Claude adds `claude-fable-5-2`.
- **Generated job titles:** the new-job form has no title field; the server names the job from the prompt with
  Claude Haiku (`auto_title`: `claude -p`, no tools, settings or MCP servers, about 2 s), falling back to the prompt's
  first line. A `title` sent to the API is still used as given.
- **Model lists from the CLIs:** the server reads Codex's (`codex debug models`: listed models, their efforts) and
  agy's (`agy models`, one line per model and effort) at start and every 10 minutes in the background
  (`Agent.discover`, `list_models`), so new models appear without a code change; the built-in lists are the fallback
  (now with GPT-6.2 Sol and GPT-6.2 Astra). Claude Code has no listing command and keeps its built-in list.

**USD replaces the GLB crate** (`usd-core`). A piece is a USD file and a model is an assembly of references to them.
- `assets/asset.usda` is the entry (variant set `scene`, one variant per product or preset); `assets/pieces/<name>.usd`
  is one layer per piece (`<name>.<key8>.usd` for parameter builds). Z-up, meters; `[package]` in ag3nd.toml (`[crate]`
  is still read).
- Parts placed from `use()` are references with local transforms; repeats are instanceable; tints are local overrides of
  the referenced materials; edited pieces are written in place. Materials are UsdPreviewSurface, clips are one timeline per
  owner group (time samples plus a clip table), skins are UsdSkel.
- Each layer's `customData.ag3nd` holds the Python source (piece file + lib imports), params, card, geometry hash, anchors,
  tooling and dependencies. `assetInfo` has name, identifier, version and thumbnails: the rendered 3D view as the default
  thumbnail, the four-view composite and the parts sheet as named ones.
- **`.usdz` or folder:** `ag3nd pack --usdz` (stored, aligned); everything that reads an asset takes either.
- **Reuse:** `use_asset(path, **params)`, `ag3nd library`, `ag3nd asset`; `$AG3ND_LIBRARY` and `[library] paths`. Jobs see
  the other jobs as a library. No params: exact reference to a copy kept in `assets/external/<hash>/`. Params: rebuild from
  the embedded source.
- `load_usd` composes any stage, foreign ones too (Y-up/cm conversion, n-gons, faceVarying data, time samples).
- `ag3nd unpack` takes a package, a `.usdz` or a single piece and verifies by rebuilding.
- The viewer gets a GLB converted from the composed USD on demand (`usd.display_glb`), so it shows what the USD holds.
  New endpoints: `/package`, `/display/<layer>`, `/usdz`.

**Web UI** rewritten in React + TypeScript + Vite with Tailwind CSS v4 and shadcn-style components on Radix
(`frontend/src/components/ui`). Light and dark themes (follows the system, switch in the top bar; the 3D viewer follows
too). The job page is a resizable workspace: viewer with a floating animation bar, side panel (hierarchy, pieces,
params, feedback) and a details panel (card, source, recap, plan, report, critiques, agent log, prompt). Confirm dialogs
replace browser prompts. The build goes into `src/ag3nd/web/`, so running the server needs no node.

**Archive:** older jobs moved to `archive/glb-jobs/`, shown read-only in the UI from their GLB crates (`ag3nd serve --archive`).

## Unreleased — edge-loop sweeps
- **`sweep` takes polycurve profiles with exact vertices** — `Path2D`, `polyline`, `spline`, `arc` or (N,2) points —
  as one profile, keys `[(t, polycurve), ...]` or `f(t) -> polycurve` evaluated at every station.
  - Sections are matched by structure: segment k (a straight edge, or one Path2D command) gets the same number of
    edges in every section, so vertex i always connects to vertex i (edge loops). `samples=None` keeps straight
    edges single and splits curves by radius; an int sets the vertex count; a list sets the edges per segment.
    `match="length"` resamples differently drawn sections by length.
  - `interp="spline"` (default for curve keys: smooth through every key), `"linear"` or `"ease"` (the Shape-key
    default, unchanged). Keys are always stations; closed paths wrap from the last key to the first.
  - Adaptive stations follow the changing section (~7.5° per segment along each vertex track); `count=`/`spacing=`
    set the edge rings exactly (plus one per key).
  - `sweep_surface` takes the same profiles (open sections: body panels, half sections; a closed one gives a tube).
  - `match_profiles(sections, samples)` returns the matched point arrays.
  - Shape profiles and Shape keys build exactly as before (same geometry hashes).

## 0.6.0a3 — agy headless fixes, build123d
- **Antigravity jobs that built but showed `failed`:** every agy run ends with an `ERROR` status when its service
  cuts it off — quota exhausted mid-run, "The stream was interrupted", "stream idle timeout (5m0s)" while waiting on a
  subagent or background task, or `INVALID_ARGUMENT (code 400)` after reading a large image (the rejected image stays
  in the conversation, so every resume fails the same way).
  - New status `interrupted` (service cut-off, work kept; Resume or Restart continues) instead of `failed`, with the
    reason ("quota reached …", "service error …"); a filter tab in the jobs list.
  - Recovery recognises these stream errors and resumes; a rejected conversation (agy `INVALID_ARGUMENT`)
    continues in a fresh session from the files (`Agent.fresh_start`, run kind `recover-fresh`); quota is left to
    the user.
  - A restarted or fresh session is told the folder already holds earlier work and to continue from it.
  - `prompts/agents/agy.md`: the ~5-minute idle timeout (foreground builds, short subagent tasks) and downscaled
    images.
  - The celtic cross, Land Rover Series 2, stylized helmet and lego toy jobs were relabelled `interrupted`.
- **build123d is a dependency** (was the optional `brep` extra): CAD and direct modelling mix in one model.
  - `from_brep(shape, tolerance=, angular_tolerance=, units=, material=, mesh=, anchors=)`: build123d shape or
    BuildPart → Solid (booleans with ag3nd solids) or a Mesh with exact per-face shading. Assemblies (Compound with
    labelled children) become Groups, and build123d colours become materials.
  - A piece may return a build123d shape: it is tessellated and its exact B-rep cached (`brep:` on the card), and
    `use_brep(name)` returns it in other pieces (dependency tracked).
  - `brep_anchor(face | edge | Location | Plane)` → Anchor.
  - API section "CAD with build123d", the product guide and the base prompt describe the mixed workflow;
    tessellation tolerance is part of the model.

## 0.6.0a2 — job reports round (8 jobs: turret, parametric chair, M16, AK-47, kitbash, bicycle, mecha, AirPods)
- **Prompts:**
  - `base.md` is lean: the piece/assembly structure, the environment, references, and the report as the main
    deliverable.
  - The staged plan/blockout/build/verify flow, orchestration and quality lessons moved to `modules/workflow.md`
    (option "guided workflow", ON by default; turn it off to let the agent plan its own way).
  - Real objects must be checked against real data: specs, dimensioned drawings and blueprints in `refs/` (with
    sources), every dimension a check, per-view overlays with IoU.
  - Helper scripts go in `agent-work/` and run with `uv run --with <pkg>` or PEP 723 metadata (any package for
    silhouettes, PDFs, overlays); build code stays on ag3nd's own dependencies. The runner activates the job venv
    (`VIRTUAL_ENV`, `PATH`), so `uv run --with` helpers can import ag3nd.
  - No Blender in jobs: the base prompt forbids running Blender or installing/importing `bpy`; `beauty()` (which
    runs Blender) raises inside jobs and its API section is hidden there; Claude's job settings deny
    `blender` commands. A Codex Ray-Ban job had written its own Blender studio script.
  - No default triangle budgets anywhere (plan, subagent briefs, critique checklist, report, guides): a budget
    applies only when the brief gives one. Remeshing and reduction docs are phrased as optional.
  - `prompts/agents/claude.md`: a headless run ends with the turn, so finish background shells and subagents
    first. This replaces any tool-specific environment tweaks.
- **Antigravity agent** (`agy`, `AgyAgent`): `agy -p --output-format stream-json --dangerously-skip-permissions
  --print-timeout 0 --model gemini-4-argon --effort high` by default; resumes with `--conversation <id>`. agy has no
  system-prompt flag, so the composed prompt is written as always-on workspace rules (`.agents/rules/ag3nd-*.md`,
  one per part, under its 24 kB per-file limit). The classifier uses `--json-schema`. Usage is per conversation, so
  runs store their own share.
- **Classifiers see images and links:** all three run with full access (Claude: Read, Bash, WebFetch, WebSearch;
  Codex `--yolo` with the images attached; agy `--dangerously-skip-permissions`). Linked images are downloaded
  into `agent-work/classify/` to look at. A headless agy without the skip flag that tried to download a link was
  denied and produced no output ("classifier returned no decision"). Web off becomes a prompt line, as agy cannot block it. The new-job form offers each
  agent's models (pick or type): Claude `claude-opus-5-5` / sonnet / haiku / fable at effort xhigh by default, Codex
  `gpt-6.1-sol`, agy Gemini 4 Argon / 3.8 Flash / Claude / GPT-OSS at low–high.
- **Codex runs:** Codex's `error` events ("Reconnecting... 2/5") are warnings, not failures; only `turn.failed`
  fails a run (the Steyr AUG job completed but was marked failed). Recoverable failures — a response cut off by
  the output limit (`max_output_tokens`, which no Codex setting raises) or a dropped stream — resume the same
  session automatically with a "continue" message, up to twice, in the same slot (`Agent.recover`, run kind
  `recover`). `prompts/agents/codex.md` asks for moderate responses and big files written in parts. Codex efforts
  follow the model catalog: low, medium, high, xhigh, max, ultra.
- **References are always on:** links in the prompt count as references (the images module is added), and the
  reference API section and image guide are no longer gated. Agents had concluded camera matching was disabled
  when they downloaded refs themselves.
- **Export:** `use(x).rotate(...).shade_flat()` exported smooth normals. The instance copy's shade was ignored, and
  meshes are now shared per (base, angle). The turret's flat 8-gon barrels went from 154/522 smoothed triangles to 0.
- **Group pivots:** `group.move()`/`mate()`/`snap()` remember the untouched base; `add()` places it with a node
  matrix, so a moved joint turns about its own origin instead of orbiting (mecha, AirPods). Editing the moved copy
  falls back to the baked children.
- **Visual feedback:**
  - `render(color_by="zebra")` (reflected stripes: dents, facets, highlight breaks).
  - `render`, `render_camera` and the critique sheet hide nodes a clip hides at rest, as the export does.
  - `beauty()` (framework development only) accepts render's view names (front, iso, ...), and scales
    the camera clip range with the object (earbud-sized parts rendered as floor only).
  - Critique: the clay tile keeps flat-shaded parts faceted and skips them in surface noise. Flags suggest only
    enabled tools (no remesh/relax/irregular/jitter_transforms/paint when those are off). Clean products get no
    "boxy" flag.
- **Builds:** `ag3nd build X` refreshes the `build/` outputs of every dependency it rebuilt (stale cards and
  previews). Caches, cards and exports are written atomically with per-process temp names (parallel subagents
  raced).
- **API:**
  - `check(label, number)` records the value as a note.
  - `Clip` rejects unknown `interp`.
  - `irregular()` works with damage or stylized.
  - `measure(shape, shape)` is their gap; `ray(dict, ...)` works.
  - `loft(..., resample=False)` keeps vertex correspondence (point-array sections).
  - `Shape.fillet`/`chamfer` drop µm micro-edges.
  - The offset_stack collapse error names the edge.

## 0.6.0a1 — crate, jobs, web UI (docs/PLAN.md)
- `src/ag3nd/prompts/`: the builder system prompt, assembled by the job runner as base + modules:
  - images, stylized, damage (geometry only), sculpt (layered pieces), remesh, rig, paint (off by default),
    critique loop (off by default), feedback, and an auto-classifier prompt;
  - the base covers planning and orchestration with subagents, contracts and piece dependencies, glTF hierarchy,
    pivots and animation, and a recap.jsonl written at every step.

  The lessons of rounds 1–6 are folded in.
- **Crate** (`ag3nd pack`, `ag3nd unpack`, `ag3nd.crate`): one GLB per asset. Scenes are products, variants
  (`[crate] products` / `[crate.variants.<p>]` in ag3nd.toml, plus presets.json from the viewer) and `_pieces`.
  A piece is a root node and its subtree tagged `extras.piece = <cache key>` at any depth; root `extras.ag3nd`
  holds the piece registry (cards, params, P() specs, hashes, deps, thumbnails as glTF images), every source file,
  the prompt, full-resolution references, notes, critiques, feedback, job options and the tooling version. Unpack
  writes the project back and rebuilds every entry; each must reproduce its geometry_hash.
- **Provenance:** `use()` stamps cached geometry with its piece key; rigid copies keep it (Solid/Mesh through
  `_inst`, Group through `_meta_from`), the npz cache keeps it, and the export writes it into node extras.
- **Multi-scene writer** (`export.GltfWriter`): content-deduplicated meshes across separately loaded caches,
  embedded images, animations, skins; `export_glb(..., lint=[])` collects hierarchy warnings (unnamed nodes,
  rotating parts whose pivot is far from their geometry or off their pivot anchor), also written to cards as
  `hierarchy: ...`. `read_glb()` for tools.
- **Animation** (`ag3nd.anim`): `Clip(name).rotate/move/scale/visible(path, keys)` with deltas in the node's own
  frame; `group.animate(clip)`, `group.pose(clip, t)` (static posed copy for renders/probes, clips on sub-groups
  merge by name), `render(..., clip=, t=)`, `render_camera(..., clip=, t=)`, `ag3nd render --clip --t`. Exported
  as glTF animations (TRS channels; rotations subdivided so slerp follows). `flipbook(frames, fps)` for poses that
  need re-meshing.
- **Skins** (rig module): `group.skin(mesh, joints, weights=)` with empty Groups as bones; `auto_weights()` by
  distance to bone segments; `pose()` deforms by linear blend skinning; exported as glTF skins with the skinned
  mesh at the scene root in world space (the layout every viewer agrees on; validator-clean).
- **User-facing params:** `P(default, min, max, step=, choices=, unit=, label=, help=)` as a keyword default; specs
  on the card (`param_specs`), values coerced to the default's type, out-of-range builds warn.
  `param_sweep()` / `ag3nd sweep <piece>` builds min/max/corners/choices plus random samples.
- **Contract (data) pieces:** a piece may return a dict of numbers, strings, lists, numpy arrays, curves and
  anchors, cached as JSON (`data.json`); `use()` returns a copy; cards summarise it.
- **Finer invalidation:** a piece's key hashes only the project modules it imports, transitively (AST; a dynamic
  import falls back to all of lib/). Cards list them under `imports:`. A lib/ edit no longer rebuilds everything;
  underscore helpers in pieces/ are now tracked too (they were not hashed at all).
- **Module gating** (`AG3ND_MODULES`, set by the job runner; unset = everything): `ag3nd api` drops API.md sections
  tagged `<!-- module: x -->`, `ag3nd guide` lists only enabled guides, and the public functions of disabled
  modules raise "disabled for this job". The damage guide is split: `damage` (geometry) and `weathering` (paint).
- **Jobs** (`ag3nd.jobs`): a prompt + refs + options make `jobs/<id>/` (PROMPT.md, refs/, an ag3nd project,
  job.json, logs). Agent interface (start/resume/stop/classify); `ClaudeAgent` runs `claude -p --output-format
  stream-json` with the composed system prompt, a pre-assigned session id, a per-job settings file (allowed tools,
  framework source denied, web search/fetch on unless the job's `web` option is off) and no MCP servers. Queue with at most 3 running,
  statuses queued → classifying → running → packing → ready | failed | stopped, auto classifier (Read-only, refs
  only), feedback by resuming the session (the feedback module travels in the message) or as a new job that carries
  the project, the crate packed after every run, recovery after a server restart.
- **Runs outlive the server:** the agent runs in its own session; its stream goes to `logs/stream.jsonl` and its
  exit code to `logs/exit-<n>.txt`, and the server follows the file. Stopping or restarting `ag3nd serve` leaves
  running agents alone. On start it re-attaches to them, finishes and packs runs that ended meanwhile, queues an
  interrupted classification again and finishes an interrupted pack. Delete a job from its page (`DELETE
  /api/jobs/<id>`; not while it is queued or running).
- **Agents, models, effort:** every job has an agent, a model and a reasoning effort, chosen on the new-job form.
  Claude Code defaults to `claude-opus-5-5` at `--effort xhigh`. `CodexAgent` runs `codex exec --json --yolo` with
  `-m gpt-6.1-sol` and `-c model_reasoning_effort="xhigh"` by default. Codex gets the composed system prompt as
  `developer_instructions`, the references as attached images, and web search set by the job's web option. It
  resumes with `codex exec resume <thread>`, classifies in a read-only sandbox, and reports tokens instead of cost.
  Codex has no permission file, so the framework source is not hidden from it.
- **Job server** (`ag3nd serve`, 0.0.0.0:8765): jobs list, new job with attachments and options, job page with a
  three.js viewer (vendored r170): scene switcher, shadows / environment light / plain grey toggles, hierarchy
  browser, animation playback with skeleton and pivot overlays, parameter panel with async rebuilds (live OFF by
  default, newest request wins), presets as variants, feedback with screenshots and Z-up camera metadata, details
  in folds, pieces browser, live agent log.
- `ag3nd recap add|show`: validated recap.jsonl entries (singular or plural flags).
- `check(label, "text")` records the text as a note instead of a passed boolean.
- Prompts: `modules/parametric.md`; the classifier also decides `parametric`; base/rig/damage/paint updated for
  data pieces, per-import invalidation, clips, skins, flipbooks, named-pose params and the split guides.

## 0.5.0a3 — end of round 6
- `soft(..., normalize=False, verbose=False)`: the edit is weight x transform, and a falloff centred INSIDE the
  volume (a joint) peaks far below 1 on the skin. Round-6 wyvern asked for +14 % jaw width and got +9 %; a 9 % waist
  pinch gave 1 %, and +4 cm at the shoulder gave 0.5 cm, all silently. It now warns when the surface peak is below
  0.5. `normalize=True` scales the peak to 1, and `verbose=True` prints the peak weight and the displacement
  achieved. A weight that is 0 on the whole surface warns instead of silently doing nothing.
- `remesh(tris=, density=|adaptive=)` on dense inputs (marching cubes -> budget) overshot the target 2-3x
  (426k -> 7.0k for 3.4k asked): the numpy passes cannot reduce > ~10x. A fast even pre-pass at the finest target
  size now runs first: 3.1k, 3x faster. `remesh(Group, density=...)` passed density/ratio/adaptive to the leaves
  (they were dropped).
- `surface_fidelity(budget, dense, region=)`: how well a budget / remeshed / decimated version keeps the dense
  sculpt's form. It reports the shading-normal deviation (deg rms, p95), the flipped share and distances both ways.
  Unlike surface_noise it is budget-independent and does not punish intended detail. Both round-6 character
  builders found the noise numbers rising while the critic saw the forms improve. Use it to compare a uniform and
  a `density=` remesh on the face.
- `remesh` warns when part of its output faces away from the source. Thin blades, fins and ears thinner than the
  triangles fold or collapse; round-6 sprite gill blades came out as "garbage" silently.
- `surface_noise` is exported (`ag3nd api surface_noise`). The docs say numbers compare at the same triangle budget.
- `Mesh(tint=(N,4))` per-vertex colour layer documented.
- Sculpt guide: under-delivery of interior falloffs; cut after remeshing (crack on decimated faces -> sliver fans);
  crisp markings via paint() materials, not tint, on game-density meshes.

## 0.5.0a2 — during round 6
- `remesh(..., density=mask, ratio=3, adaptive=0..1)`: spend the triangle budget where it shows — up to `ratio` times
  smaller triangles where the mask is high (a head, hands) and/or where the surface curves more; `tris=` keeps the
  total. (Round-6 wyvern: a uniform remesh gave the tail the same density as the head, which then faceted.)
- Critique: surface-noise hotspots are classified 'lumps' (smooth surface: flagged) vs 'detail' (forms a few
  triangles wide at the budget: reported, not flagged); numbers are for before/after comparisons, not targets.

## 0.5.0a1 — sculpting by code (after round 5: organic and product shells were the weakest classes)
- `remesh(obj, edge=|tris=, backend=)`: isotropic remeshing of the same surface (creases, open boundaries and
  material borders kept; tint and materials carried over). Backends: gpytoolbox's C++ Botsch-Kobbelt (new dependency,
  MIT; default), a pure-numpy implementation (`builtin`, fallback), pymeshlab if installed, and `pyacvd` (optional
  extra `acvd`, VTK ~560 MB): ACVD clustering + 2 regularising passes, 4-12x faster for dense featureless meshes ->
  budget; `auto` uses it for those when installed. `mesh_quality()`.
- `soft(obj, weight, move=|scale=|rotate=|inflate=|fn=)`: soft (proportional) transforms weighted by any mask.
- `masks.falloff(target, radius, profile=)` (points, curves as strips, solids) and `masks.geodesic(obj, points,
  radius)` (along the surface: no leaking across gaps).
- `relax(obj, n, weight=)`: local smoothing brush; Groups supported.
- Critique: clay tile (form only) + surface-noise map on the sheet; `critique.surface_noise()` per-part shading
  noise with hotspots, flagged in the report.
- `ag3nd guide sculpt`.
- Dependencies: numpy >= 2.4, scipy >= 1.17 (gpytoolbox pins numpy <= 2.4.6, scipy <= 1.17.1).

## 0.4.10 — end of round 5
- `closest_point()`: long/large triangles (spars, ropes, big flat faces) are always tested exactly — the centroid
  kd-tree missed them and reported points INSIDE a spar as 0.13 m away (false "detached rope" checks); assets with
  very many large triangles index points sampled across them. Same speed on ordinary meshes.
- `Mesh(mats=["name", ...])` accepts material names.

## 0.4.9 — during round 5
- `load(glb)` keeps the glTF materials (base colour, metallic, roughness, emissive, alpha) and vertex colours (as a
  tint layer) instead of merging everything into one default material — critics' path-traced renders of loaded GLBs
  came out grey.
- `pocket()` overshoots the surface by 15% of the footprint diagonal, so facet ridges of curved shells above the
  anchor's tangent plane no longer leave wedges inside openings.

## 0.4.8 — during round 5
- The tint() "mask changes inside triangles" warning is aggregated to ONE warning per call (it printed per part:
  119 lines on one asset) and only fires on strong in-triangle variation (> 0.35 of the strength on > 8% of a part).

## 0.4.7 — during round 5
- `contacts()` reports `weak` pairs: parts touching at a point or edge only (a shell or plate meant to sit on another
  part, like a floating epaulette that `contacts` counted as connected) — `WEAK CONTACT` lines in the summary.
- `paint(add_tris=)` / `tint(add_tris=)`: the refinement budget as ADDED triangles per part (max_tris stays the total).

## 0.4.6 — during round 5
- `triangulate(shape, spacing=)`: drops the flat zero-area slivers Delaunay leaves on collinear hull points (they
  made overlapping edges, so `thicken()` failed with "non-manifold edges" at some spacings).

## 0.4.5 — during round 5
- `sdf.mesh(voxel=fine, target_tris=N)`: decimate to N triangles, relax, and project every vertex back onto the field
  (`project=`) — smooth game meshes of organic SDF forms without the lumps/facets of coarse-voxel marching cubes (the
  sprite builder's lib/meshing.py, generalised).
- `Solid.decimate(target_tris=)`: quadric decimation that welds first and stays a closed manifold.
- `tint()` warns when the mask changes INSIDE triangles on >3% of the painted area (sawtooth rings, shards,
  starbursts): smoother mask, detail=, or make sharp bands geometry / paint() regions.

## 0.4.4 — during round 5
- `masks.curvature/convex/cavity`: cotangent mean curvature instead of the umbrella operator, which read ~0 on
  anisotropic meshes (rounded/hull edges, revolves, extrusions: a 9 mm rounded plank edge 0.07-0.2, now 0.87; a 1 cm
  spindle side measured at 5 mm 0.06, now 0.49 = theory). On a Group each part is measured at its own default radius
  (1.5% of the part, not of the whole assembly). Re-check thresholds with `masks.show`.

## 0.4.3 — during round 5 (the most repeated friction: camera solves, 6 builders; 3 wrote their own)
- `solve_camera`: several starts (DLT + two view grids, best kept), `curves=[(edge_px, polyline)]` point-to-curve
  residuals for round parts, `level="roll"|True`, `fov_range=` guard against runaway focal lengths, robust `loss=`,
  `cam.info` with focal/distance uncertainty and warnings (ambiguous depth, fov at its limit, camera below the model,
  points behind the camera). `solve_cameras(views, params0=)`: several photos with shared unknown dimensions.
- `beauty(camera=cam, photo=img)`: path-traced render through a solved photo camera, next to the photo;
  `beauty(focus=, radius=)` close-ups; lighting controls `sky=, sun=, sun_dir=, exposure=, ground_color=`; the sun
  now follows the first view (key light 45 deg left of the camera) so the hero side is lit.
- `ag3nd critique --stylized` / `critique_report(stylized=True)`: painted-colour (tint) coverage, mirror-perfect
  flags and a stylized checklist (hero features, visible wobble, crisp profiles, value bands, painted look, focal
  details) — the six misses every first stylized pass of round 5 had.
- Reference masks: `ref_mask=` accepts hand-traced polygons/rects (or `dict(include=, exclude=)`);
  `imageref.polygon_mask`, `imageref.mask_preview` and `silhouette_mask(preview=)` draw the mask edge on the photo.
  `exclude=`/`include=` now also apply to your own `ref_mask=` (they were silently ignored); `match_view(ignore=)`
  leaves occluders (trees, people) out of BOTH masks.
- Warnings: `max_tris` at or below the current triangle count (it is the TOTAL cap), tint/paint calls that grow a
  mesh by >20k and 3x, and a material name redefined with a different look in one piece (materials are identified by
  name; export and booleans keep one).

## 0.4.2 — during round 5
- Tint layers survive `Mesh.weld()`, single-material `Mesh.to_solid()` and `thicken()` (they were silently dropped);
  `thicken()` keeps per-triangle materials instead of using the first one everywhere.
- `beauty(ground=)`: the ground plane is left out automatically when a view looks up from below.

## 0.4.1 — during round 5
- `masks.curvature/convex/cavity` are physically normalised (2·H·radius): smooth surfaces read ~0 instead of
  percentile-stretched triangulation noise (which painted streaks/"tyre tread" on smooth parts via convex tints).
- `beauty()`: vertex colours are wired on per-object material copies (unpainted parts sharing a material stayed black).
- Cache keys ignore presentation-only modules (render, beauty, critique, cli, imageref, camera, probe).

## 0.4 — after evaluation rounds 3 (image to mesh) and 4 (complex assets with an external critic loop)

Surface colour (the most repeated finding of round 4: "decal"/"camouflage"/"bathtub ring" weathering, paint tri blow-ups)
- `masks`: scalar fields over surface points — `exposure(scene, "sky"|"all"|sun)` and `occlusion(scene)` (GPU depth
  maps, PCF), `curvature/convex/cavity(obj)`, `facing`, `height`, `ground(wobble=)`, `noise`, `cells`, `spots`, `near`,
  `region`, `drips(sources)`, `sample_where`; algebra (+ - * / ~, min/max) and shaping (smoothstep, remap, pow, warp);
  `masks.show(obj, mask)`.
- `paint(obj, mask, material, threshold=, on=, detail=)` rewritten: longest-edge refinement along the border + exact
  iso-contour splitting (no voxels, no boolean slivers); per-call triangle budget; works on Solid, Mesh and Group
  (world-space masks, per_instance=False keeps instancing); empty masks warn instead of raising.
- `tint(obj, mask, rgb, strength=)` vertex-colour layers (stored as Manifold vertex properties: survive booleans;
  rendered; exported as glTF COLOR_0) and `breakup(obj, amount=)`.
- Per-instance colour multipliers that keep instancing: `Group.add(..., at=mats, tint=rand.tints(n))` (glTF meshes
  share accessors, materials differ).
- Preview renderer: vertex colours, roughness/metallic-driven specular, emissive glow; transparency no longer lets the
  background through glass over opaque parts. `beauty(obj)` / `ag3nd beauty <piece>`: path-traced Blender Cycles renders.

Images (round 3: match_view unfair to see-through objects, look-at-only camera, clutter in masks)
- `Camera`, `solve_camera(px, pts | fn(params), size, f=, fit_principal=)` (DLT + least squares; joint dimension solve),
  `render_camera(model, cam, photo=)` pixel-exact compare sheets, `rectify_plane(img, quad=, size_m=)` metric front-on
  views, `fit_view(model, img)` camera search.
- `match_view(camera=|view=, ref_mask=, exclude=, include=, close_gaps=, align=)`: outline IoU (holes filled on both
  sides) + holes IoU (gaps kept on both), reference-mask panel, sane width bands, notes for strokes/gaps.
- `silhouette_mask(exclude=, include=, close_gaps=, key=)` with stroke/cut-off warnings; images may be arrays/PIL;
  `ref_grid(crop=, zoom=)` with full-image labels; `scan_line`, `edge_profile` (subpixel); `image_profile(smooth=,
  trim_ends=)`; `render(title="")` gives label-free images; `trace_image` origin doc fixed.

Critique & checks
- Critique sheet adds underside, wireframe and a tiny greyscale value tile; `ag3nd critique --clean` for CAD/products/
  machines (no imperfection flags + function-trace checklist); families < 15 instances and linear layouts are not
  judged on regularity; NaN matrices rejected in `Group.add`.
- New guides: `stylized`, `image`, `product`; damage (mask recipes, story audit), imperfection (story types: "wear =
  sheen first" for clean/museum pieces), scatter (variants by space, max_tilt, ground-cover mats), critique (where
  problems hide).

Fixes
- `Group.allow_overlap` survives `use()` and `Group.remove`; `contacts()` drops fully-ignored parts before converting
  meshes and thickens single-skin sheets (no crash); `Mesh.to_solid` keeps every material; `dent(normal=)` for sheets;
  `material("name")` reuses a material defined earlier in the piece (unknown names warn); piece errors show the call
  chain through lib/ and the params; `ag3nd run script.py --flags` passes flags; `warp` warns when it turns a solid
  inside-out; `Mesh.decimate` keeps smooth shading, `Mesh.shade_flat()`; `scatter(max_tilt=)`; `height_at` warns
  outside the surface; `rand` accepts negative seeds; cache keys include the framework source hash.

## 0.3 — after evaluation round 2 (6 agents incl. two cross-project card-only tests) + user feedback on naive organic results

Craft guidance and the critique loop
- `ag3nd guide critique|organic|imperfection|damage|scatter`: modelling craft guides (loop protocol, anatomy/plant/rock
  recipes, where and how much imperfection, damage that follows a story, natural point processes instead of uniform RNG).
- `ag3nd critique <piece> --brief ... [--organic]` → `critique.png` (hero, low, back, top + flat silhouettes) and `critique.md`
  (`naturalness()` metrics: axis-aligned area, mirror IoU, copy-paste instance families, Clark–Evans layout, single material).
- `rand`: `poisson_disk`, `cluster_points` (Thomas), `density_points`, `noise_density`, `jittered_grid`, `gaps_along`,
  `lognormal`, `power_law`, `von_mises`, `vary_material`, `variants`, `regularity`.
  `scatter(process="cluster"|"poisson"|"density"|"grid")` (default cluster; "uniform" warns), lognormal scales, tilt, von Mises yaw.
- Damage toolkit: `sharp_edges`, `chip_edges` (power-law chips at clustered impact sites), `wear_edges`, `irregular`, `dent`,
  `crack`, `paint` regions, `jitter_transforms`.
- Image reference: `ref_grid`, `silhouette_mask`, `trace_image`, `image_profile`, `match_view` (camera-matched IoU + compare image).

Round-2 silent failures fixed
- `simplify()` no longer a no-op after a cache round-trip; arc `segments=` survive `to3d()`/transforms; `pocket`/`emboss`
  warn when they change nothing and `conform=` follows curved faces; shading flags survive every op; unions keep real materials;
  emissive > 1 exports `KHR_materials_emissive_strength`; flush-cutter warning on booleans.
- Surface queries: batched `rays`, `closest_point`, `surface_sample`, `surface_anchor` (face names snap to the real surface).
- `sweep(at=)` + adaptive scale-ramp sampling, `sdf.extrude(round=)`, `sdf.from_shape`, `expect(touching=)`, inherited
  `allow_overlap`, `mate(slide=)`, `local_face`, `drop(pivot=)` + tipping warning, `Group.child(local=)`, `ag3nd run`,
  `build --deps`, method-aware `ag3nd api`.
- Performance: contacts with per-leaf owners and a broad phase; SDF unions bbox-culled with chunk-coherent ordering.
- Rendering: second-difference depth edges (no dashes on smooth meshes), two-pass transparency, family colouring and
  top-30 labels on big scenes, `cut="front"` aliases, `az30el20fov35` view strings.
- Cache key includes a hash of the framework sources; `cluster_points` seeds new clumps when `min_dist` saturates them
  (a 0.3 regression that placed 2/5 trees in the round-2 diorama).

Regression rebuild: all 139 round-1/2 pieces build on 0.3. Three tri budgets are now exceeded by 5–26% (pickup truck, cactus pot,
coral reef) because arcs keep their requested segment counts; the diorama re-rolls its scatter (one 2.7 cm rock/mushroom overlap).

## 0.2 — after evaluation round 1 (6 test agents: CAD, hard-surface, tech, organic, fantasy, architecture)

Silent-failure fixes
- Polyline sweeps/pipes keep every vertex (mitered joints); smooth/filleted polylines no longer collapse to chords;
  closed polyline paths no longer return empty solids. Builders raise on empty/degenerate results.
- `Shape.fillet` rounds concave corners again; `fillet(r, where=fn)` rounds only selected vertices.
- Cutters without a material, trim/split caps and hulls take the target's material (no more stray grey `default`).
- `material()` validates keywords; `emissive=True|strength|colour`, `alpha=`.
- Geometry is float64 end to end (construction, cache); fresh and cached builds return identical geometry.
- Group bbox is exact for rotated children.
- `Path2D`: straight segments keep exact vertices, curves are flattened adaptively; `arc_to(segments=)`.
- Default circle segments: min 12, grows with radius (16 @ 2 mm … 56 @ 0.5 m).
- SDF: smooth-union bounds no longer grow per blend; `sdf.blobs` vectorized; narrow-band meshing (cost ~ surface);
  `mesh(relax=2, reduce=0.25, clean=True, smooth_angle=70)` defaults; bounds auto-expand.
- `card(w, h)` (foliage) no longer shadowed; the piece card function is `piece_card(name)`.

New features
- Face-space authoring: `obj.face("front")` frames (right/up/normal), `Anchor.at(u, v, w)`, `obj.place_on(anchor, u=, v=, spin=)`,
  `extrude(..., plane="xz"|"yz"|anchor, flip=)`, `offset_stack(..., plane=)`, `obj.orient(z="x", x="y")`, `obj.span(a, b, p1, p2)`.
- Hard-surface features: `pocket`, `engrave`, `emboss`, `boss`, `hole(counterbore=, countersink=)`, `panel_line`, `bolt_pattern`.
- `Solid.offset(d)`, `.shell(t)`, `.clean()`, `.keep_largest()`, `.shade_smooth(angle)` / `.shade_flat()`.
- `text()` 2D primitive (bundled DejaVu fonts), `gear(backlash=)`, `gear_mesh()` placement helper.
- Placement: `height_at`, `drop`, `scatter` (instance matrices), `xf` matrix helpers (`xf.frame(p, z=normal)`, ...).
- Contacts rewritten: verdict = connectivity (`.ok` = nothing floating, `.ok_strict` = also no interference), interference by
  penetration depth (facet noise of exact fits ignored), `ignore=` globs, `ground=z`, `level="child"`, terrain Meshes count,
  floating parts get a nearest-part hint. `expect(connected=, no_interference=, contact_opts=)`, `check(label, value, ...)`.
  Failed checks print their details on the card.
- Rendering: transparency, `cut="y=0"` cutaways, `only=`/`hide=` part filters, `layout="row"`, labels on visible pixels
  (dict keys used as labels), double-sided lighting, brighter ambient; group builds also write `parts.png`.
  `plot_section(x=|y=|z=|plane=)` with per-part colours.
- Pieces: repeated `use()` → instanced meshes in the GLB (also after move/mate, also through the cache);
  parameter variants build to `build/<name>@<key>/`; `lib/` importable as `from lib.x import *` or `from x import *`;
  dependency warnings are prefixed with the piece name; cards show anchor `up` and top-level children + unique meshes.
- Linked projects: `[projects] arch = "../architecture"` in ag3nd.toml → `use("@arch/house")`; `ag3nd catalog [@alias]`.
- CLI: `--views iso right` (space or comma), negative `--focus`, `render --cut/--only/--hide`, `probe --level/--ground/--verbose`,
  `ag3nd api <name>` / `--full` auto-generated signatures.
- Optional extras: `ag3nd.brep.from_brep` (build123d fillets → Solid), `ag3nd.uvtools.uv_unwrap` (xatlas).
- `along_path(refine=)` and a warning when the input is too coarse to bend.
