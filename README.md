# ag3nd — agentic 3D modelling

A small, functional Python geometry layer designed for code-writing agents: geometry in → geometry out,
no scene state, no selection, no modes. Python composes; heavy lifting runs in compiled kernels and numpy.

- **Kernel**: [manifold3d](https://github.com/elalish/manifold) for watertight solids and robust booleans
  (UVs and per-region materials survive booleans).
- **2D**: Manifold `CrossSection` (Clipper2) for profiles, offsets, fillets.
- **CAD**: build123d (OpenCascade B-rep) for exact fillets, shells, threads and lofts, mixed with direct modelling:
  `from_brep` tessellates into ag3nd solids, pieces may return build123d shapes, `use_brep` reuses the exact shape.
- **Curves**: own implementation — exact arc length (Gauss–Legendre), uniform-by-length resampling with
  corners kept, rotation-minimizing frames (double reflection) with closed-loop twist correction, mitered corners.
- **Ops**: extrude with profile-level bevels, offset stacks (mouldings), revolve (partial with caps),
  sweep (morphing profiles, twist/scale ramps, self-intersection warning), loft, pipe, arrays,
  lattice/bend/twist/taper/path deform, noise displacement, SDF (IQ-style, vectorized, marching cubes),
  open surfaces (Delaunay / conforming triangulation, heightfields, ribbons, cards, thicken).
- **Feedback**: GPU offscreen renders (moderngl/EGL) — multi-view sheets with metric grid, part colours,
  labels, zoom crops, before/after diffs, section plots — plus numeric probes (sections as coordinates, rays,
  gaps/overlaps, contact lint for floating parts) and `expect()` checks recorded on cards.
- **Pieces**: semantic parts as small scripts (`@piece`), content-hashed cache with dependency tracking,
  YAML cards (bbox, anchors, params, checks, warnings, preview) — agents assemble from cards, not sources.
- **Clients**: the core only builds; a client stores each build (geometry, card, params and the Python source) in
  whatever the host wants, e.g. USD layers with the source embedded, or engine prefabs with the scripts as metadata.
  The core itself writes GLB, OBJ and STL (`ag3nd export`).
- **Animation**: clips of keyframes on node paths (`Clip`, `group.animate`, `group.pose(clip, t)`), skins with
  automatic weights, flipbooks for poses that need re-meshing.

Conventions: meters, degrees, Z up, front faces −Y.

## Install

```bash
uv tool install git+https://github.com/igor-elovikov/ag3nd        # the ag3nd CLI
uvx --from git+https://github.com/igor-elovikov/ag3nd ag3nd api     # or run it without installing
uv add git+https://github.com/igor-elovikov/ag3nd                  # or as a dependency of a Python project
```

For agents there is a skill (`skills/ag3nd`) that teaches the workflow and points at the CLI docs:

```bash
npx skills add igor-elovikov/ag3nd
```

## Use

```bash
ag3nd init myproj && cd myproj
ag3nd build crate               # -> build/crate/{card.yaml, preview.png}, then the clients
ag3nd export crate crate.glb --meta   # a file for another tool, plus card, params and source as JSON
ag3nd api                       # the agent-facing API reference (src/ag3nd/API.md); ag3nd guide for craft guides
```

```python
from ag3nd import *

@piece(notes="Beveled crate. Origin at floor center.")
def crate(size=0.6, bevel=0.02):
    body = extrude(rect(size, size), height=size, bevel=bevel).material("wood")
    body = body - box(size * 0.7, size * 1.2, size * 0.08).move(0, 0, size / 2).material("dark_wood")
    expect(body, size=(size, size, size))
    return body
```

User-facing parameters (`P()`) carry a range, unit and label for tools that show controls; contract pieces return
data (curves, points, dimensions) other pieces `use()`.

## Clients

A client receives every build as an `ag3nd.clients.Build`: geometry, card, params, the build key, previews, and the
Python source of the piece and of the project modules it imports. It writes whatever its host needs, or skips the
build. Clients come from installed packages (the `ag3nd.clients` entry point group) or from a class in the project:

```toml
# ag3nd.toml
[clients]
use = ["host_client:HostClient"]      # lib/host_client.py; default: every installed client; [] for none
```

A client can also add file formats to `export`/`load`/`ag3nd render`, `use_asset()` reuse of stored assets, `ag3nd`
subcommands (the `ag3nd.commands` entry point group) and a section of `ag3nd api`. `skills/ag3nd/references/clients.md`
has a worked example (GLB plus a JSON sidecar into a host's asset folder) and notes on Unity.

## Development

```bash
uv sync
uv run pytest                   # framework tests
```
