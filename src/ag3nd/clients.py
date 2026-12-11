"""Clients: where built pieces go.

The core builds geometry: pieces, the build cache (.ag3nd/cache), cards and previews (build/<name>/). It keeps nothing
else. A client receives every built piece (a `Build`: geometry, card, params, the Python source that made it) and
decides how to store it: a USD layer with the source embedded (ag3nd-studio), a prefab in a game engine with the scripts
as metadata, files for another tool. Or it skips what it does not need.

A client subclasses `Client`. A package registers its clients with an entry point:

    [project.entry-points."ag3nd.clients"]
    usd = "ag3nd_usd:UsdClient"

`register()` adds one in-process. ag3nd.toml picks the clients a build publishes to (default: every installed client):

    [clients]
    use = ["usd"]                       # [] for none; "lib.unity:UnityClient" is a class in the project

AG3ND_CLIENTS (comma separated; "none" for none) overrides both. Packages also add `ag3nd` subcommands through the
"ag3nd.commands" entry point group: a function that receives the argparse subparsers and adds parsers whose
`func` default runs the command (see ag3nd_usd.cli).
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from dataclasses import dataclass, field
from functools import cached_property
from importlib.metadata import entry_points
from pathlib import Path

from ._util import GeomError

GROUP = "ag3nd.clients"
COMMANDS = "ag3nd.commands"


@dataclass
class Build:
    """A built piece, as handed to clients."""
    project: object          # the Project that owns the piece
    name: str                # piece name: "chair", "parts/leg", "hardware:bolt"
    key: str                 # build key: hash of the source, the project modules it imports, the framework and params
    geometry: object         # Solid | Mesh | Group, or a dict for a data (contract) piece
    card: dict               # bbox, anchors, params, param_specs, checks, warnings, deps, notes, geometry_hash
    default_params: bool     # built with the piece's default params
    previews: dict = field(default_factory=dict)   # "views", "parts": PNGs written to build/<name>/ (may be empty)

    @property
    def params(self) -> dict:
        return dict(self.card.get("params") or {})

    @property
    def kind(self) -> str:
        return "data" if isinstance(self.geometry, dict) else "geometry"

    @property
    def deps(self) -> list[dict]:
        """Pieces this build used: [{name, params, key}]. `Project.cached(key)` returns any of them."""
        return list(self.card.get("deps") or [])

    @cached_property
    def current(self) -> bool:
        """True when the files on disk are the ones this build came from (False for an older cached build)."""
        try:
            return self.project.key(self.name, self.params) == self.key
        except GeomError:
            return False

    @cached_property
    def sources(self) -> dict[str, str]:
        """{project-relative path: text} of the piece file and every project module it imports. Empty when the files
        on disk changed since this build (they would not reproduce it)."""
        if not self.current:
            return {}
        root = self.project.root
        out = {}
        for rel in [self.card.get("source"), *(self.card.get("imports") or [])]:
            if rel and (root / rel).exists():
                out[str(rel)] = (root / rel).read_text(errors="replace")
        return out


class Client:
    """Base class: override what the client supports. Every method is optional."""
    name = ""                                   # output key in cards, and the scheme of reused assets ("usd:<path>")
    suffixes: tuple[str, ...] = ()              # files load() and export() handle: ag3nd.load/export, `ag3nd render`
    doc = ""                                    # markdown appended to `ag3nd api`: what the client adds for agents

    def publish(self, build: Build) -> Path | dict | None:
        """Store a built piece. Return the file written, {output name: file} (recorded in the card's outputs), or None."""
        return None

    def load(self, path: Path):
        """Read a file in this client's format as a Solid, Mesh or Group (Z-up meters)."""
        raise GeomError(f"{self.name}: cannot load {path}")

    def export(self, obj, path: Path, **kw) -> Path:
        """Write Solid | Mesh | Group to a file in this client's format."""
        raise GeomError(f"{self.name}: cannot export {path}")

    # Reuse of stored assets: use_asset(path, **params). A dependency on one is recorded as "<name>:<ref>" and a rebuild
    # from embedded source as a linked project "@<name>-<ident>/<piece>".
    def owns(self, path: str) -> bool:
        """Does use_asset(path) mean an asset of this client?"""
        return bool(self.suffixes) and Path(path.split("[", 1)[0]).suffix.lower() in self.suffixes

    def use_asset(self, project, path: str, params: dict):
        raise GeomError(f"the {self.name} client cannot reuse assets")

    def asset_key(self, project, ref: str) -> str:
        """The build key of a reused asset (it changes when the asset's content does)."""
        raise GeomError(f"the {self.name} client cannot reuse assets")

    def asset_project(self, project, ident: str) -> Path:
        """The project folder rebuilt from an asset's embedded source."""
        raise GeomError(f"the {self.name} client cannot rebuild assets from source")


_REGISTERED: dict[str, Client] = {}
_INSTALLED: dict[str, Client] | None = None


def register(client: Client) -> Client:
    """Add a client in-process (an instance, or a class to instantiate). It is installed from then on."""
    if isinstance(client, type):
        client = client()
    if not client.name:
        raise GeomError("a client needs a name")
    _REGISTERED[client.name] = client
    return client


def unregister(name: str) -> None:
    _REGISTERED.pop(name, None)


def installed() -> dict[str, Client]:
    """Every client: entry points of installed packages, then register() ones."""
    global _INSTALLED
    if _INSTALLED is None:
        found = {}
        for ep in entry_points(group=GROUP):
            try:
                cls = ep.load()
            except Exception as e:  # a broken client must not break the core
                print(f"ag3nd: client {ep.name!r} failed to load: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            c = cls() if isinstance(cls, type) else cls
            found[c.name or ep.name] = c
        _INSTALLED = found
    return {**_INSTALLED, **_REGISTERED}


def get(name: str) -> Client | None:
    return installed().get(name)


def _from_project(project, spec: str) -> Client:
    """A client class named "module:Class" in the project (lib/ and the root are importable)."""
    mod, _, attr = spec.partition(":")
    for pth in (str(project.lib_dir), str(project.root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    try:
        cls = getattr(importlib.import_module(mod), attr)
    except (ImportError, AttributeError) as e:
        raise GeomError(f"client {spec!r} not found: {e}", "use 'module:Class' with the module in lib/ or the project root")
    c = cls() if isinstance(cls, type) else cls
    _REGISTERED.setdefault(c.name or spec, c)
    return c


def active(project) -> list[Client]:
    """The clients a build of this project publishes to."""
    env = os.environ.get("AG3ND_CLIENTS")
    if env is not None:
        names = [] if env.strip().lower() in ("", "none") else [x.strip() for x in env.split(",") if x.strip()]
    else:
        names = None
        toml = project.root / "ag3nd.toml"
        if toml.exists():
            import tomllib
            try:
                cfg = tomllib.loads(toml.read_text()).get("clients") or {}
            except tomllib.TOMLDecodeError as e:
                raise GeomError(f"ag3nd.toml is not valid TOML: {e}")
            if "use" in cfg:
                names = list(cfg["use"])
    have = installed()
    if names is None:
        return list(have.values())
    out = []
    for n in names:
        if ":" in n:
            out.append(_from_project(project, n))
        elif n in have:
            out.append(have[n])
        else:
            raise GeomError(f"no ag3nd client named {n!r}", f"installed: {sorted(have) or 'none'}; a client is a package "
                            "with an 'ag3nd.clients' entry point (ag3nd-studio for USD), or 'module:Class' in the project")
    return out


def publish(project, build: Build, clients: list[Client] | None = None) -> dict[str, Path]:
    """Hand a build to the clients; returns {output name: file} of what they wrote."""
    outs: dict[str, Path] = {}
    for c in active(project) if clients is None else clients:
        r = c.publish(build)
        if isinstance(r, dict):
            outs.update({k: Path(v) for k, v in r.items() if v})
        elif r:
            outs[c.name] = Path(r)
    return outs


def for_file(path) -> Client | None:
    """The installed client that loads/exports files with this suffix."""
    suf = Path(str(path).split("[", 1)[0]).suffix.lower()
    return next((c for c in installed().values() if suf in c.suffixes), None)


def for_asset(path: str) -> Client:
    c = next((c for c in installed().values() if c.owns(path)), None)
    if c is None:
        raise GeomError(f"no installed client reuses {path}",
                        "use_asset() goes through a client that stores assets (ag3nd-studio for .usd/.usdz); "
                        f"installed: {sorted(installed()) or 'none'}")
    return c


def scheme(name: str) -> tuple[Client, str] | None:
    """(client, ref) for a dependency recorded as "<client>:<ref>" (a reused asset), else None."""
    head, sep, rest = name.partition(":")
    if sep and head and "/" not in head:
        c = installed().get(head)
        if c is not None and type(c).asset_key is not Client.asset_key:
            return c, rest
    return None


def add_commands(sub) -> None:
    """Subcommands added by installed packages (entry point group "ag3nd.commands")."""
    for ep in entry_points(group=COMMANDS):
        try:
            ep.load()(sub)
        except Exception as e:  # noqa
            print(f"ag3nd: commands from {ep.name!r} failed to load: {type(e).__name__}: {e}", file=sys.stderr)


# ---------------------------------------------------------------- helpers for clients that reuse assets

def record_dep(name: str, params: dict, key: str) -> None:
    """Inside a build: record that the piece being built used `name` (key = its build key)."""
    from .workspace import _record_dep
    _record_dep(name, params, key)


def stamp(geom, key: str):
    """Mark geometry as the canonical result of build `key` (copies keep the mark: exports can instance them)."""
    from .workspace import _stamp
    return _stamp(geom, key)


def instance(geom):
    """A cheap copy of canonical geometry that shares its meshes (one per use)."""
    from .workspace import _instance
    return _instance(geom)


def card_json(card: dict) -> str:
    return json.dumps({k: v for k, v in card.items() if k != "outputs"}, ensure_ascii=False, default=str)
