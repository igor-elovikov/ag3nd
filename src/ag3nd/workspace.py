"""Pieces: semantic, cached, parametric parts defined as small Python scripts.

    # pieces/chair_leg.py
    from ag3nd import *

    @piece(notes="Tapered leg. Origin at floor contact, +Z up.")
    def chair_leg(height=0.45, top=0.04, bottom=0.03):
        leg = loft([rect(bottom, bottom), rect(top, top)], heights=[0, height])
        leg.add_anchor("seat", (0, 0, height), "+z")
        expect(leg, size=(None, None, height))
        return leg

    # elsewhere (another piece, a script, another agent)
    leg = use("chair_leg", height=0.5)        # built once, then loaded from cache

Cache key = hash(piece source, shared lib/ sources, params, framework version + sources). Pieces that `use()`
other pieces record them as dependencies; a cached entry is reused only if every dependency is
still fresh. The card (card.yaml) is what other agents read instead of the source.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import __version__, diag
from ._util import FRAME_DOC, GeomError, atomic_write, fmt, fmt_vec
from .group import Group
from .mesh import Mesh
from .solid import Solid

MARKER = "ag3nd.toml"


# ====================================================================== definitions

class P:
    """A user-facing piece parameter with its UI spec (the job viewer draws a control for it):

    @piece
    def chair(height=P(0.45, 0.30, 0.60, unit="m", label="Seat height"), legs=P(4, choices=[3, 4, 5]),
              arms=P(False), wobble=0.002):      # plain defaults stay internal
        ...

    The build function receives the plain value; cache keys are the same as for a plain default."""

    __slots__ = ("default", "min", "max", "step", "choices", "unit", "label", "help")

    def __init__(self, default, min=None, max=None, *, step=None, choices=None, unit: str | None = None,
                 label: str | None = None, help: str | None = None):
        self.default, self.min, self.max, self.step = default, min, max, step
        self.choices = list(choices) if choices is not None else None
        self.unit, self.label, self.help = unit, label, help
        if isinstance(default, bool) and (min is not None or max is not None):
            raise GeomError("P(): a bool parameter has no range")
        if self.choices is not None and default not in self.choices:
            raise GeomError(f"P(): default {default!r} is not one of the choices {self.choices}")
        if min is not None and max is not None and min > max:
            raise GeomError(f"P(): min {min} > max {max}")
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            if (min is not None and default < min) or (max is not None and default > max):
                raise GeomError(f"P(): default {default} is outside [{min}, {max}]")

    @property
    def kind(self) -> str:
        if self.choices is not None:
            return "choice"
        if isinstance(self.default, bool):
            return "bool"
        if isinstance(self.default, int):
            return "int"
        if isinstance(self.default, float):
            return "float"
        if isinstance(self.default, str):
            return "str"
        return "json"

    def spec(self) -> dict:
        d = {"type": self.kind, "default": self.default}
        for k in ("min", "max", "step", "choices", "unit", "label", "help"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d

    def __repr__(self):
        return f"P({self.default!r})"


def _coerce(name: str, k: str, spec: dict, v):
    t = spec["type"]
    if t == "choice":
        for c in spec["choices"]:
            if v == c:
                return c
        raise GeomError(f"piece {name!r}: {k}={v!r} is not one of {spec['choices']}")
    if t == "bool":
        if isinstance(v, bool):
            return v
        raise GeomError(f"piece {name!r}: {k} must be true/false, got {v!r}")
    if t in ("int", "float"):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise GeomError(f"piece {name!r}: {k} must be a number, got {v!r}")
        if t == "int":
            if float(v) != int(v):
                raise GeomError(f"piece {name!r}: {k} must be an integer, got {v!r}")
            return int(v)
        return float(v)
    return v


def _spec_warnings(d: "PieceDef", p: dict) -> list[str]:
    out = []
    for k, sp in d.specs.items():
        v = p.get(k)
        if sp["type"] in ("int", "float") and v is not None:
            if ("min" in sp and v < sp["min"]) or ("max" in sp and v > sp["max"]):
                out.append(f"param {k}={v} is outside its range [{sp.get('min')}, {sp.get('max')}]")
    return out


@dataclass
class PieceDef:
    name: str
    fn: object
    params: dict
    notes: str
    file: Path
    tags: list = field(default_factory=list)
    specs: dict = field(default_factory=dict)   # user-facing params declared with P(): name -> spec

    def __call__(self, **params):
        return use(self.name, _def=self, **params)

    def __repr__(self):
        return f"<piece {self.name}({', '.join(f'{k}={v!r}' for k, v in self.params.items())})>"


_REGISTRY: dict[str, list[PieceDef]] = {}  # file path -> defs


def piece(fn=None, *, name: str | None = None, notes: str = "", tags=None):
    """Decorator turning a build function into a cached piece. Params = keyword defaults (JSON-able)."""

    def deco(f):
        sig = inspect.signature(f)
        params, specs = {}, {}
        for k, p in sig.parameters.items():
            if p.default is inspect.Parameter.empty:
                raise GeomError(f"piece {f.__name__}: parameter {k!r} needs a default value",
                                "pieces are called with keyword overrides only")
            if isinstance(p.default, P):
                specs[k] = p.default.spec()
                params[k] = p.default.default
            else:
                params[k] = p.default
        file = Path(inspect.getfile(f)).resolve()
        d = PieceDef(name or f.__name__, f, params, inspect.cleandoc(notes or (f.__doc__ or "")), file, list(tags or []),
                     specs)
        _REGISTRY.setdefault(str(file), [])
        _REGISTRY[str(file)] = [x for x in _REGISTRY[str(file)] if x.name != d.name] + [d]
        return d

    return deco(fn) if fn is not None else deco


# ====================================================================== project

def find_root(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q / MARKER).exists():
            return q
    for q in [p, *p.parents]:
        if (q / "pieces").is_dir():
            return q
    raise GeomError(f"no ag3nd project found from {p}", "run `ag3nd init` (creates ag3nd.toml and pieces/)")


def _sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for b in parts:
        h.update(b)
        h.update(b"\0")
    return h.hexdigest()


def _canon(params: dict) -> str:
    def norm(v):
        if isinstance(v, (np.floating, float)):
            return float(f"{float(v):.12g}")
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in v.items()}
        if isinstance(v, np.ndarray):
            return norm(v.tolist())
        return v
    return json.dumps({k: norm(v) for k, v in sorted(params.items())}, sort_keys=True)


_FW_HASH: str | None = None


def _framework_hash() -> str:
    """Hash of the framework's own sources: a framework fix invalidates caches even without a version bump."""
    global _FW_HASH
    if _FW_HASH is None:
        root = Path(__file__).parent
        # presentation-only modules do not change geometry: editing them must not invalidate every cache
        skip = {"render.py", "beauty.py", "critique.py", "cli.py", "imageref.py", "camera.py", "probe.py",
                "clients.py"}                                                    # output and the client interface
        _FW_HASH = _sha(*[f.read_bytes() for f in sorted(root.glob("*.py")) if f.name not in skip])
    return _FW_HASH


class Project:
    def __init__(self, root: Path | str | None = None):
        self.root = find_root(Path(root) if root else None) if not (root and (Path(root) / MARKER).exists()) \
            else Path(root).resolve()
        self.pieces_dir = self.root / "pieces"
        self.lib_dir = self.root / "lib"
        self.cache_dir = self.root / ".ag3nd" / "cache"
        self.build_dir = self.root / "build"
        self.assets_dir = self.root / "assets"
        self._lib_hash = None
        self._mods: dict[str, tuple[str, object]] = {}
        self._loaded: dict[str, object] = {}  # key -> canonical geometry (shared => instancing on export)
        self.rebuilt: list[tuple[str, dict]] = []  # (name, params) actually rebuilt (not cached) in this process

    # ------------------------------------------------------------ linked projects
    def linked(self, alias: str) -> "Project":
        """Another project listed in ag3nd.toml:  [projects]\n arch = "../architecture"  ->  use("@arch/house")."""
        cache = self.__dict__.setdefault("_linked", {})
        if alias not in cache and "-" in alias:     # "<client>-<ident>": the embedded source of a reused asset
            from . import clients
            c = clients.get(alias.split("-", 1)[0])
            if c is not None and type(c).asset_project is not clients.Client.asset_project:
                cache[alias] = Project(c.asset_project(self, alias.split("-", 1)[1]))
        if alias not in cache:
            import tomllib
            cfg = {}
            if (self.root / MARKER).exists():
                cfg = tomllib.loads((self.root / MARKER).read_text())
            projs = cfg.get("projects", {})
            if alias not in projs:
                raise GeomError(f"unknown project alias @{alias}",
                                f"add it to {MARKER}: [projects] {alias} = \"../path/to/project\"; known: {sorted(projs)}")
            root = (self.root / projs[alias]).resolve()
            if not (root / MARKER).exists() and not (root / "pieces").is_dir():
                raise GeomError(f"@{alias} -> {root} is not an ag3nd project")
            cache[alias] = Project(root)
        return cache[alias]

    def _route(self, name: str):
        if name.startswith("@"):
            alias, _, rest = name[1:].partition("/")
            if not rest:
                raise GeomError(f"bad piece reference {name!r}", "use '@alias/piece_name'")
            return self.linked(alias), rest
        return None, name

    # ------------------------------------------------------------ discovery
    def piece_file(self, name: str) -> Path:
        base = name.split(":")[0]
        f = self.pieces_dir / f"{base}.py"
        if not f.exists():
            # maybe the @piece lives in another file (several pieces per file)
            import re as _re
            for g in sorted(self.pieces_dir.rglob("*.py")) if self.pieces_dir.exists() else []:
                if _re.search(rf"^def {_re.escape(Path(base).name)}\(", g.read_text(errors="ignore"), _re.M):
                    alt = str(g.relative_to(self.pieces_dir).with_suffix(""))
                    raise GeomError(f"no piece file pieces/{base}.py",
                                    f"@piece {Path(base).name} is defined in pieces/{alt}.py: use('{alt}:{Path(base).name}')"
                                    " (or move it to its own file — one piece per file is the convention)")
            avail = ", ".join(self.list_names()) or "(none)"
            raise GeomError(f"no piece file pieces/{base}.py", f"available pieces: {avail}")
        return f

    def list_names(self) -> list[str]:
        if not self.pieces_dir.exists():
            return []
        out = []
        for f in sorted(self.pieces_dir.rglob("*.py")):
            if f.name.startswith("_"):
                continue
            out.append(str(f.relative_to(self.pieces_dir).with_suffix("")))
        return out

    def local_imports(self, f: Path) -> list[Path]:
        """Project-local modules (lib/, pieces/_helpers, ...) that file `f` imports, transitively. A dynamic import
        (importlib, __import__) anywhere in the chain makes it depend on every lib/ file."""
        import ast
        memo = self.__dict__.setdefault("_imp_memo", {})
        root = self.root.resolve()
        out: list[Path] = []
        todo = [Path(f).resolve()]
        seen = set(todo)
        dynamic = False
        while todo:
            cur = todo.pop()
            src = cur.read_bytes()
            mk = (str(cur), _sha(src))
            if mk not in memo:
                names, dyn = [], b"importlib" in src or b"__import__" in src
                try:
                    tree = ast.parse(src)
                except SyntaxError:
                    tree = None
                pkg = None
                if cur.is_relative_to(root):
                    pkg = ".".join(cur.relative_to(root).with_suffix("").parts[:-1])
                for node in ast.walk(tree) if tree is not None else []:
                    if isinstance(node, ast.Import):
                        names += [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        if node.level:
                            base = (pkg or "").split(".") if pkg else []
                            base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                            mod = ".".join([*base, mod] if mod else base)
                        names.append(mod)
                        names += [f"{mod}.{a.name}" if mod else a.name for a in node.names if a.name != "*"]
                memo[mk] = (names, dyn)
            names, dyn = memo[mk]
            dynamic |= dyn
            for name in names:
                if not name:
                    continue
                parts = name.split(".")
                for base in (root, self.lib_dir.resolve()):
                    for i in range(1, len(parts) + 1):
                        stem = base.joinpath(*parts[:i])
                        for cand in (stem.with_suffix(".py"), stem / "__init__.py"):
                            if cand.exists() and cand.is_relative_to(root) and cand not in seen:
                                seen.add(cand)
                                out.append(cand)
                                todo.append(cand)
        if dynamic and self.lib_dir.exists():
            for g in self.lib_dir.rglob("*.py"):
                g = g.resolve()
                if g not in seen:
                    seen.add(g)
                    out.append(g)
        return sorted(out)

    def lib_hash(self) -> str:
        if self._lib_hash is None:
            parts = [__version__.encode(), _framework_hash().encode()]
            if self.lib_dir.exists():
                for f in sorted(self.lib_dir.rglob("*.py")):
                    parts.append(str(f.relative_to(self.root)).encode())
                    parts.append(f.read_bytes())
            self._lib_hash = _sha(*parts)
        return self._lib_hash

    def load_def(self, name: str) -> PieceDef:
        f = self.piece_file(name)
        src = f.read_bytes()
        h = _sha(src)[:16]
        key = str(f.resolve())
        cached = self._mods.get(key)
        if cached is None or cached[0] != h:
            for pth in (str(self.lib_dir), str(self.root)):
                if pth not in sys.path:
                    sys.path.insert(0, pth)
            modname = f"ag3nd_pieces.{name.replace('/', '.').replace(':', '_')}_{h}"
            spec = importlib.util.spec_from_file_location(modname, f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[modname] = mod
            _REGISTRY.pop(key, None)
            try:
                # compile from the exact bytes we hashed (bypasses mtime-based .pyc caching)
                exec(compile(src, str(f), "exec"), mod.__dict__)
            except GeomError:
                raise
            except ModuleNotFoundError as e:
                raise GeomError(f"error importing pieces/{f.relative_to(self.pieces_dir)}: {e}",
                                "shared helpers live in lib/: `from lib.helpers import *` (or `from helpers import *`);"
                                " other pieces are loaded with use('name'), not imported") from e
            except Exception as e:
                raise GeomError(f"error importing pieces/{f.relative_to(self.pieces_dir)}: {type(e).__name__}: {e}",
                                "fix the piece source") from e
            self._mods[key] = (h, mod)
        defs = _REGISTRY.get(key, [])
        want = name.split(":")[1] if ":" in name else Path(name).name
        for d in defs:
            if d.name == want:
                return d
        if len(defs) == 1:
            return defs[0]
        raise GeomError(f"pieces/{f.relative_to(self.pieces_dir)} defines no @piece named {want!r}",
                        f"found: {[d.name for d in defs]}; decorate the build function with @piece")

    def key(self, name: str, params: dict) -> str:
        from . import clients
        reused = clients.scheme(name)
        if reused is not None:                         # a reused asset ("usd:<path>"): its client keys it by content
            return reused[0].asset_key(self, reused[1])
        other, local = self._route(name)
        if other is not None:
            return other.key(local, params)
        f = self.piece_file(name)
        parts = [name.encode(), f.read_bytes(), __version__.encode(), _framework_hash().encode()]
        for g in self.local_imports(f):   # only the project modules this piece imports (not every lib/ file)
            parts += [str(g.relative_to(self.root.resolve())).encode(), g.read_bytes()]
        return _sha(*parts, _canon(params).encode())[:20]

    def entry_dir(self, name: str, key: str) -> Path:
        return self.cache_dir / name.replace(":", "_") / key

    def resolve_params(self, d: PieceDef, params: dict) -> dict:
        unknown = set(params) - set(d.params)
        if unknown:
            raise GeomError(f"piece {d.name!r} has no parameter(s) {sorted(unknown)}",
                            f"valid params: {d.params}")
        p = dict(d.params)
        for k, v in params.items():
            p[k] = _coerce(d.name, k, d.specs[k], v) if k in d.specs else v
        return p

    # ------------------------------------------------------------ freshness
    def is_fresh(self, name: str, params: dict, key: str | None = None, _memo: dict | None = None) -> bool:
        """True if a cached entry exists and all recorded dependencies are still fresh (recursive)."""
        from . import clients
        if clients.scheme(name) is not None:
            return True                                # key() already compared the asset's content
        other, local = self._route(name)
        if other is not None:
            return other.is_fresh(local, params, key)
        memo = {} if _memo is None else _memo
        key = key or self.key(name, params)
        mk = f"{name}|{key}"
        if mk in memo:
            return memo[mk]
        ed = self.entry_dir(name, key)
        ok = ((ed / "geom.npz").exists() or (ed / "data.json").exists()) and (ed / "card.yaml").exists()
        if ok:
            card = yaml.safe_load((ed / "card.yaml").read_text())
            for dep in card.get("deps", []) or []:
                try:
                    dk = self.key(dep["name"], dep["params"])
                except GeomError:
                    ok = False
                    break
                if dk != dep["key"] or not self.is_fresh(dep["name"], dep["params"], dk, memo):
                    ok = False
                    break
        memo[mk] = ok
        return ok

    # ------------------------------------------------------------ build
    def build(self, name: str, params: dict | None = None, *, force: bool = False, outputs: bool = False,
              preview: bool = True, views=None, clients=None, _def: PieceDef | None = None):
        """Build (or load from cache) a piece. Returns (geometry, card dict).
        outputs=True writes build/<name>/ (card, previews) and publishes to the clients (default: the active ones, see
        ag3nd.clients). '@alias/name' builds a piece of a linked project (see linked())."""
        from . import serialize
        other, local = self._route(name)
        if other is not None:
            global _PROJECT
            prev = _PROJECT
            _PROJECT = other  # nested use() inside that piece resolves in its own project
            try:
                geom, card = other.build(local, params, force=force, outputs=outputs, preview=preview, views=views,
                                         clients=clients)
            finally:
                _PROJECT = prev
            d0 = other.load_def(local)
            p0 = other.resolve_params(d0, params or {})
            k0 = other.key(local, p0)
            # the linked build recorded `local`; re-record it under the alias name in the caller's frame
            if _STACK:
                fr = _STACK[-1]
                fr.deps = [x for x in fr.deps if not (x["key"] == k0 and x["name"] == local)]
            _record_dep(name, p0, k0)
            return geom, card
        d = _def or self.load_def(name)
        p = self.resolve_params(d, params or {})
        key = self.key(name, p)
        _KEYS[key] = (self, name, dict(p))
        ed = self.entry_dir(name, key)
        if not force and self.is_fresh(name, p, key):
            geom = self._loaded.get(key)
            if geom is None:
                geom = self._loaded[key] = self._load_entry(ed, key)
            card = yaml.safe_load((ed / "card.yaml").read_text())
            _record_dep(name, p, key)
            if outputs:
                self._write_outputs(name, geom, card, ed, preview, views, p == d.params, key, clients)
            return _instance(geom), card
        # build
        from .probe import capture_checks
        if any(fr.name == name for fr in _STACK):
            raise GeomError(f"piece {name!r} uses itself (use('{name}') inside its own build)",
                            "for pose sweeps, factor the geometry into a lib/ function and call it for each pose, "
                            "or check() inside a single build")
        frame = _BuildFrame(name, key)
        _STACK.append(frame)
        t0 = time.time()
        from .material import _REGISTRY as _matreg
        saved_reg = dict(_matreg)
        _matreg.clear()
        try:
            brep_src = None
            with diag.capture(prefix=Path(name).name) as warns, capture_checks() as checks:
                try:
                    geom = d.fn(**p)
                    from .brep import from_brep, is_brep
                    if is_brep(geom):     # a build123d shape: keep the exact B-rep, tessellate for ag3nd
                        from .brep import _shape
                        brep_src = _shape(geom)
                        geom = from_brep(brep_src)
                except GeomError:
                    raise
                except Exception as e:
                    tb = traceback.extract_tb(e.__traceback__)
                    root = self.root.resolve()
                    chain = []
                    for fr in tb:   # frames in the project (pieces/ and lib/): the path that led to the error
                        fp = Path(fr.filename).resolve()
                        if fp == d.file or root in fp.parents:
                            rel = fp.relative_to(root) if root in fp.parents else Path(fp.name)
                            chain.append(f"{rel}:{fr.lineno} ({fr.name})")
                    loc = " -> ".join(chain[-4:]) or "?"
                    raise GeomError(f"piece {name!r} {dict(p) if p else ''} failed at {loc}: {type(e).__name__}: {e}") from e
        finally:
            _STACK.pop()
            _matreg.clear()
            _matreg.update(saved_reg)
        dt = time.time() - t0
        warns.extend(_spec_warnings(d, p))
        if not isinstance(geom, (Solid, Mesh, Group, dict)):
            raise GeomError(f"piece {name!r} returned {type(geom).__name__}",
                            "return a Solid, Mesh or Group, a build123d shape (CAD), or a dict of data (curves, "
                            "points, dimensions) for a contract piece")
        if isinstance(geom, Solid) and geom.is_empty():
            warns.append("result is empty")
        elif isinstance(geom, Solid):
            try:
                nc = geom.num_components
            except Exception:
                nc = 1
            if nc > 1:
                warns.append(f"result has {nc} disconnected components (floating sub-parts? parts that only touch along "
                             "an edge stay separate) — overlap joins by ~0.5 mm, or return a Group if they are separate parts")
        if not isinstance(geom, dict) and getattr(geom, "name", None) in (None, "group"):
            try:
                geom.name = Path(name).name
            except Exception:
                pass
        ed.mkdir(parents=True, exist_ok=True)
        for stale in ("geom.npz", "data.json", "shape.brep"):
            (ed / stale).unlink(missing_ok=True)
        if brep_src is not None:
            import build123d as bd
            bd.export_brep(brep_src, str(ed / "shape.brep"))
        if isinstance(geom, dict):
            serialize.save_data(geom, ed / "data.json")
        else:
            serialize.save(geom, ed / "geom.npz")
        # canonical result: always return what the cache would return, so fresh and cached builds agree
        geom = self._loaded[key] = self._load_entry(ed, key)
        card = make_card(self, name, d, p, key, geom, checks=checks, warnings=warns, deps=frame.deps,
                         build_time=dt)
        if brep_src is not None:
            card["brep"] = f"build123d B-rep cached: use_brep('{name}') returns the exact shape"
        self.rebuilt.append((name, dict(p)))
        atomic_write(ed / "card.yaml", card_yaml(card))
        _record_dep(name, p, key)
        if outputs:
            self._write_outputs(name, geom, card, ed, preview, views, p == d.params, key, clients)
        return _instance(geom), card

    def _load_entry(self, ed: Path, key: str):
        from . import serialize
        if (ed / "data.json").exists():
            return serialize.load_data(ed / "data.json")
        return _stamp(serialize.load(ed / "geom.npz"), key)

    def output_dir(self, name: str, default_params: bool = True, key: str = "") -> Path:
        """build/<name>/ for default params, build/<name>@<key8>/ for parameter variants."""
        return self.build_dir / (name if default_params else f"{name}@{key[:8]}")

    def _write_outputs(self, name, geom, card, ed, preview, views, default_params=True, key="", clients=None):
        from . import clients as C
        from .export import hierarchy_lint
        from .render import render
        out = self.output_dir(name, default_params, key)
        out.mkdir(parents=True, exist_ok=True)
        card = dict(card)
        outs: dict = {}
        previews: dict = {}
        if isinstance(geom, dict):
            import shutil
            shutil.copyfile(ed / "data.json", out / "data.json")
            outs["data"] = str((out / "data.json").relative_to(self.root))
        else:
            lint = hierarchy_lint(geom, Path(name).name)
            if lint:
                card["warnings"] = list(card.get("warnings", [])) + [f"hierarchy: {x}" for x in lint
                                                                      if f"hierarchy: {x}" not in card.get("warnings", [])]
            if preview:
                try:
                    vv = views or ("front", "right", "top", "iso")
                    ttl = Path(name).name if default_params else card["piece"]
                    render(geom, out / "preview.png", views=vv, color_by="material", title=ttl)
                    outs["preview"] = str((out / "preview.png").relative_to(self.root))
                    previews["views"] = out / "preview.png"
                    if isinstance(geom, Group):
                        render(geom, out / "parts.png", views=("front", "iso"), color_by="part",
                               title=ttl + " — parts")
                        outs["parts"] = str((out / "parts.png").relative_to(self.root))
                        previews["parts"] = out / "parts.png"
                except Exception as e:  # rendering is optional
                    card.setdefault("warnings", []).append(f"preview failed: {e}")
        build = C.Build(self, name, key, geom, card, default_params, previews)
        root = self.root.resolve()
        for k, f in C.publish(self, build, clients).items():
            f = Path(f).resolve()
            outs[k] = str(f.relative_to(root)) if f.is_relative_to(root) else str(f)
        card["outputs"] = outs
        atomic_write(out / "card.yaml", card_yaml(card))
        atomic_write(ed / "card.yaml", card_yaml(card))

    # ------------------------------------------------------------ builds for clients
    def locate(self, key: str):
        """(owning project, piece name, params) of a build key, or None."""
        if key in _KEYS:
            return _KEYS[key]
        if self.cache_dir.exists():
            for ed in self.cache_dir.rglob(key):
                if (ed / "card.yaml").exists():
                    c = yaml.safe_load((ed / "card.yaml").read_text())
                    _KEYS[key] = (self, c["piece"].rsplit("@", 1)[0], c["params"])
                    return _KEYS[key]
        return None

    def remember(self, deps) -> None:
        """Make the build keys of a card's deps locatable (pieces of linked projects included)."""
        from . import clients
        for dep in deps or []:
            if dep["key"] in _KEYS or clients.scheme(dep["name"]) is not None:
                continue
            try:
                other, local = self._route(dep["name"])
                _KEYS[dep["key"]] = (other or self, local if other else dep["name"], dep["params"])
            except GeomError:
                pass

    def cached(self, key: str):
        """The cached build `key` as a clients.Build (its owner project, name, geometry and card), or None."""
        from .clients import Build
        loc = self.locate(key)
        if loc is None:
            return None
        owner, name, params = loc
        ed = owner.entry_dir(name, key)
        if not (ed / "card.yaml").exists():
            return None
        geom = owner._loaded.get(key)
        if geom is None:
            geom = owner._loaded[key] = owner._load_entry(ed, key)
        card = yaml.safe_load((ed / "card.yaml").read_text())
        try:
            default = owner.key(name, owner.load_def(name).params) == key
        except GeomError:
            default = False
        return Build(owner, name, key, geom, card, default)


# ====================================================================== build-context tracking

@dataclass
class _BuildFrame:
    name: str
    key: str
    deps: list = field(default_factory=list)


_STACK: list[_BuildFrame] = []
_PROJECT: Project | None = None
_KEYS: dict[str, tuple] = {}   # build key -> (owning project, piece name, params)


def _record_dep(name, params, key):
    if _STACK and _STACK[-1].key != key:
        fr = _STACK[-1]
        if not any(d["key"] == key and d["name"] == name for d in fr.deps):
            fr.deps.append({"name": name, "params": json.loads(_canon(params)), "key": key})


def project(root=None) -> Project:
    """The active project (found by walking up from cwd for ag3nd.toml or pieces/)."""
    global _PROJECT
    if root is not None:
        _PROJECT = Project(root)
    elif _PROJECT is None:
        _PROJECT = Project()
    return _PROJECT


def use(name: str, _def: PieceDef | None = None, **params):
    """Get a piece's geometry (cached). Inside another piece's build this records a dependency."""
    if _def is not None:
        try:
            inside = _def.file.is_relative_to(project().pieces_dir)
        except GeomError:
            inside = False
        if not inside:  # piece defined outside a project (plain script): just build it, no cache
            p = dict(_def.params)
            p.update(params)
            return _def.fn(**p)
        name = _piece_name(_def)
    geom, _ = project().build(name, params, _def=_def)
    return geom


def use_asset(path: str, **params):
    """Reuse an asset stored by a client (ag3nd-studio: a piece .usd, a package folder or a .usdz). The path is absolute,
    relative to the project, or relative to a library folder (`ag3nd library` lists what is available).

    Without params you get its exact geometry (Mesh or Group, anchors and hierarchy included). With params it is rebuilt
    from the Python source embedded in the asset (`ag3nd asset <path>` shows its params):

        bolt = use_asset("20261109-103000-hardware/assets/pieces/bolt.usd")
        long = use_asset("20261109-103000-hardware/assets/pieces/bolt.usd", length=0.08)
        lamp = use_asset("/shared/lamp.usdz")
    """
    from . import clients
    return clients.for_asset(path).use_asset(project(), path, params)


def _piece_name(d: PieceDef) -> str:
    rel = d.file.relative_to(project().pieces_dir).with_suffix("")
    base = str(rel)
    return base if Path(base).name == d.name else f"{base}:{d.name}"


def piece_card(name: str, **params) -> dict:
    """The card of a piece (builds it if needed)."""
    return project().build(name, params)[1]


def _stamp(geom, key: str):
    """Mark canonical cached geometry with its piece key. Rigid copies keep it (Solid/Mesh through `_inst`, Group
    through _meta_from), so the export can tag every occurrence of a piece; edits (booleans, deforms) drop it."""
    try:
        geom._piece = key
    except AttributeError:
        pass
    return geom


def piece_of(o) -> str | None:
    """The piece key of an object placed from use(), or None (own geometry of the current piece)."""
    k = getattr(o, "_piece", None)
    if k is None and getattr(o, "_inst", None) is not None:
        k = getattr(o._inst[0], "_piece", None)
    return k


def _instance(geom):
    """A cheap per-call copy of cached geometry that shares the underlying mesh (so repeated use() calls
    export as instances) but has its own anchors dict (safe to add_anchor)."""
    from .solid import Solid as _S
    from .mesh import Mesh as _M
    if isinstance(geom, dict):   # data piece: every use() gets its own copy
        import copy
        return copy.deepcopy(geom)
    if isinstance(geom, _S):
        out = _S(geom.m, geom.tags, dict(geom.anchors), geom.name)
        out._inst = (geom, np.eye(4))
        out.shade = geom.shade
        return out
    if isinstance(geom, _M):
        out = geom.copy(anchors=dict(geom.anchors))
        out._inst = (geom, np.eye(4))
        return out
    g = Group(geom.name, list(geom.children), dict(geom.anchors))
    return g._meta_from(geom)   # intended overlaps, clips, skins and provenance travel with the assembly


# ====================================================================== cards

def _geom_summary(geom) -> dict:
    st = geom.stats()
    out = {"type": st["type"], "bbox": st["bbox"]}
    if isinstance(geom, Solid):
        out["stats"] = {k: st[k] for k in ("tris", "volume", "area", "components", "genus", "manifold")}
    elif isinstance(geom, Mesh):
        out["stats"] = {k: st[k] for k in ("tris", "area", "boundary_edges", "closed")}
    else:
        leaves = geom.flatten()
        bases = {id(_base_of(o)) for _, o, _ in leaves}
        out["stats"] = {"tris": st["tris"], "parts": st["parts"], "unique_meshes": len(bases)}
        import re as _re
        fam: dict = {}
        order = []
        for c in geom.children:
            mm = _re.match(r"^(.*?)_?(\d+)$", c.name)
            base = mm.group(1) if mm and mm.group(1) else c.name
            key = (base, id(_base_of(c.obj)))
            if key not in fam:
                fam[key] = []
                order.append(key)
            fam[key].append(c)
        kids = {}
        for key in order[:40]:
            cs = fam[key]
            c = cs[0]
            o = c.obj.transform(c.matrix) if not np.allclose(c.matrix, np.eye(4)) else c.obj
            bb = o.bbox
            e = {"size": fmt_vec(bb.size)}
            if len(cs) == 1:
                e["center"] = fmt_vec(bb.center)
                label = c.name
            else:
                label = f"{key[0]} x{len(cs)}"
                e["count"] = len(cs)
            if isinstance(c.obj, Group):
                e["parts"] = len(c.obj.flatten())
            else:
                e["tris"] = c.obj.num_tris
            kids[label] = e
        if len(order) > 40:
            kids["..."] = f"{len(order) - 40} more child families"
        out["children"] = kids
    out["materials"] = [m.describe() for m in geom.materials]
    return out


def _data_summary(data: dict) -> dict:
    from .base import Anchor
    from .curves import Curve

    def desc(v):
        if isinstance(v, np.ndarray):
            return f"array{list(v.shape)}"
        if isinstance(v, Curve):
            return f"{type(v).__name__}(length={fmt(v.length)}{', closed' if v.closed else ''})"
        if isinstance(v, Anchor):
            return f"anchor at {fmt_vec(v.pos)}"
        if isinstance(v, dict):
            return {k: desc(x) for k, x in list(v.items())[:30]}
        if isinstance(v, (list, tuple)):
            if len(v) <= 6 and all(isinstance(x, (int, float)) for x in v):
                return [fmt(x) if isinstance(x, float) else x for x in v]
            return f"list[{len(v)}]"
        if isinstance(v, float):
            return fmt(v)
        return v
    return {"type": "data", "data": desc(data)}


def _base_of(o):
    inst = getattr(o, "_inst", None)
    return inst[0] if inst else o


def make_card(proj: Project, name: str, d: PieceDef, params: dict, key: str, geom, *, checks=None, warnings=None,
              deps=None, build_time: float = 0.0) -> dict:
    from .serialize import geometry_hash
    c: dict = {"piece": f"{name}@{key[:8]}", "source": str(d.file.relative_to(proj.root))}
    if d.notes:
        c["notes"] = d.notes
    c["frame"] = FRAME_DOC
    c["params"] = json.loads(_canon(params))
    if d.specs:
        c["param_specs"] = d.specs
    c.update(_data_summary(geom) if isinstance(geom, dict) else _geom_summary(geom))
    anchors = getattr(geom, "anchors", {})
    if anchors:
        c["anchors"] = {k: {"pos": fmt_vec(a.pos), "normal": fmt_vec(a.normal, 3), "up": fmt_vec(a.up, 3)}
                        for k, a in anchors.items()}
    if checks:
        fails = [x for x in checks if not x["ok"]]
        items = []
        for x in checks:
            items.append(f"{'ok  ' if x['ok'] else 'FAIL'} {x['what']} = {x['got']} (expected {x['expected']})")
            if not x["ok"] and x.get("detail"):
                items += [f"     {ln}" for ln in str(x["detail"]).splitlines()[:25]]
        c["checks"] = {"passed": len(checks) - len(fails), "failed": len(fails), "items": items}
    if warnings:
        c["warnings"] = list(warnings)
    if deps:
        c["deps"] = deps
    if isinstance(geom, dict):
        from .serialize import data_hash
        c["geometry_hash"] = data_hash(geom)
    else:
        c["geometry_hash"] = geometry_hash(geom)
    c["build_time_s"] = fmt(build_time, 3)
    if d.tags:
        c["tags"] = d.tags
    try:
        imports = [str(g.relative_to(proj.root.resolve())) for g in proj.local_imports(d.file)]
    except Exception:
        imports = []
    if imports:
        c["imports"] = imports
    return c


def param_sweep(name: str, samples: int = 4, *, seed: int = 0, params: dict | None = None) -> list[dict]:
    """Build a piece across its P() ranges and report each build: defaults; every ranged param at its min and max
    (every corner when 3 or fewer are ranged, else all-min and all-max); each value of choices and bools; plus
    `samples` random points. params= fixes some values. Rows: {params, ok, failed, warnings, time, error}."""
    import random
    proj = project()
    d = proj.load_def(name)
    fixed = dict(params or {})
    specs = {k: v for k, v in d.specs.items() if k not in fixed}
    ranged = {k: v for k, v in specs.items() if v["type"] in ("int", "float") and "min" in v and "max" in v}
    discrete = {k: (v["choices"] if v["type"] == "choice" else [False, True])
                for k, v in specs.items() if v["type"] in ("choice", "bool")}
    combos: list[dict] = [{}]
    if ranged:
        ks = list(ranged)
        if len(ks) <= 3:
            import itertools
            for corner in itertools.product(*[(ranged[k]["min"], ranged[k]["max"]) for k in ks]):
                combos.append(dict(zip(ks, corner)))
        else:
            for k in ks:
                combos += [{k: ranged[k]["min"]}, {k: ranged[k]["max"]}]
            combos += [{k: ranged[k]["min"] for k in ks}, {k: ranged[k]["max"] for k in ks}]
    for k, vals in discrete.items():
        combos += [{k: v} for v in vals if v != d.params[k]]
    rng = random.Random(seed)
    for _ in range(samples):
        c = {}
        for k, sp in ranged.items():
            v = rng.uniform(sp["min"], sp["max"])
            if sp["type"] == "int":
                v = int(round(v))
            elif sp.get("step"):
                v = round(round((v - sp["min"]) / sp["step"]) * sp["step"] + sp["min"], 10)
            c[k] = v
        for k, vals in discrete.items():
            c[k] = rng.choice(vals)
        combos.append(c)
    rows, seen = [], set()
    for c in combos:
        prm = proj.resolve_params(d, {**fixed, **c})
        key = _canon(prm)
        if key in seen:
            continue
        seen.add(key)
        row = {"params": {k: prm[k] for k in d.params if k in c or k in fixed}, "ok": True, "failed": 0,
               "warnings": 0, "time": 0.0, "error": None}
        t0 = time.time()
        try:
            _, card = proj.build(name, prm)
            row["failed"] = card.get("checks", {}).get("failed", 0)
            row["warnings"] = len(card.get("warnings", []))
            row["time"] = float(card.get("build_time_s", time.time() - t0))
            row["ok"] = row["failed"] == 0
        except GeomError as e:
            row.update(ok=False, error=str(e).splitlines()[0][:300], time=time.time() - t0)
        rows.append(row)
    return rows


def card_yaml(card: dict) -> str:
    return yaml.safe_dump(card, sort_keys=False, default_flow_style=None, width=120, allow_unicode=True)


def run_script(path: str, argv=None) -> None:
    """Run a scratch script with the project root and lib/ importable (ag3nd run script.py)."""
    import runpy
    pr = project()
    for pth in (str(pr.lib_dir), str(pr.root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    sys.argv = [path] + list(argv or [])
    runpy.run_path(path, run_name="__main__")
