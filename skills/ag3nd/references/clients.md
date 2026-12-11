# Clients: storing builds in a host

The ag3nd core builds pieces and keeps only its cache (`.ag3nd/`) and the cards and previews in `build/`. A **client**
receives each build and decides how to store it: files in a game's asset folder, USD layers, a database. Without a
client, `ag3nd export <piece> <file> [--meta]` is the manual route.

## What a client receives
`publish(build)` is called for every piece that `ag3nd build` builds (with `--deps`, for its dependencies too).
`build` is an `ag3nd.clients.Build`:

| field | meaning |
|---|---|
| `name` | piece name: `chair`, `parts/leg`, `hardware:bolt` |
| `key` | build key, a hash of the source, the project modules it imports, the framework version and the params |
| `params`, `default_params` | resolved params; whether they are the piece's defaults |
| `geometry`, `kind` | `Solid`, `Mesh` or `Group` (`kind == "geometry"`), or a dict for a contract piece (`"data"`) |
| `card` | bbox, anchors, params, `param_specs` (the `P()` ranges), checks, warnings, deps, notes, geometry_hash |
| `sources` | `{project-relative path: text}`: the piece file and every project module it imports (empty if they changed since) |
| `deps` | `[{name, params, key}]` of the pieces it used; `build.project.cached(key)` returns their builds |
| `previews` | `{"views": png, "parts": png}` when previews were rendered |

The return value is recorded in the card's `outputs`: a path, `{output name: path}`, or `None`.

Optional methods:
- `load(path)` and `export(obj, path)`, with `suffixes = (".x",)`: add a file format to `ag3nd.load`, `ag3nd.export`
  and `ag3nd render`.
- `doc = "..."`: markdown appended to `ag3nd api`.
- `owns`, `use_asset`, `asset_key` and `asset_project`: let `use_asset(path, **params)` reuse stored assets.

## Choosing clients
- **Installed packages** register clients with an entry point: `[project.entry-points."ag3nd.clients"] usd =
  "ag3nd_studio.client:UsdClient"`. They can add `ag3nd` subcommands through `"ag3nd.commands"`.
- **A class in the project** (lib/ and the project root are importable) is named in `ag3nd.toml`:

  ```toml
  [clients]
  use = ["host_client:HostClient"]      # default: every installed client; [] for none
  ```
- `AG3ND_CLIENTS=host_client:HostClient` or `AG3ND_CLIENTS=none` overrides both for one run.

## Example: publish into a host's asset folder

```python
# lib/host_client.py
"""Publish every geometry build into the host's asset folder: a GLB plus a JSON sidecar with the source."""
import json
from pathlib import Path

from ag3nd import export_glb
from ag3nd.clients import Client

OUT = Path(__file__).resolve().parents[2] / "Assets" / "Generated"   # Host/Ag3nd/lib -> Host/Assets/Generated


class HostClient(Client):
    name = "host"

    def publish(self, build):
        if build.kind == "data":                      # contract pieces return data, not geometry
            return None
        stem = build.name.replace("/", "_").replace(":", "_")
        if not build.default_params:
            stem += f"_{build.key[:8]}"
        glb = OUT / f"{stem}.glb"
        glb.parent.mkdir(parents=True, exist_ok=True)
        export_glb(build.geometry, glb, name=build.name)
        meta = {"piece": build.name, "key": build.key, "params": build.params,
                "param_specs": build.card.get("param_specs"), "anchors": build.card.get("anchors"),
                "bbox": build.card.get("bbox"), "sources": build.sources}
        glb.with_suffix(".ag3nd.json").write_text(json.dumps(meta, indent=1, default=str))
        return glb
```

`ag3nd build crate` now writes `Assets/Generated/crate.glb` and `crate.ag3nd.json`. A parameter build
(`ag3nd build crate size=0.8`) writes `crate_<key8>.glb`.

## Unity
- Keep the ag3nd project beside `Assets/` (for example `Ag3nd/`), so Unity never imports `.ag3nd/` or `build/`.
- **GLB:**
  - It is Y-up. The root node `zup_to_yup` carries the axis change; glTF importers (glTFast, UnityGLTF) also handle
    handedness.
  - Node names follow the piece hierarchy. Anchors and the piece key are node `extras`.
  - Materials use the metallic-roughness model, plus `KHR_materials_emissive_strength`. Vertex colours are
    `COLOR_0`.
- **One prefab per piece:** an editor script or ScriptedImporter turns each GLB into a prefab. It can attach the
  sidecar JSON as metadata, so a later agent can rebuild the asset or change its params: params, param specs,
  anchors, and the Python sources it came from.
- **Instancing:** repeated `use()` of a piece shares one mesh in the GLB, so the importer can share one Unity `Mesh`.
- **A custom format:** if a faster importer is wanted (for example a Burst job filling `Mesh.MeshData`), write it as a
  client with its own suffix. Its `publish` writes the binary layout the importer reads, and its `export` makes the
  format available to `ag3nd export`.
