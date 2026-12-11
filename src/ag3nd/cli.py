"""ag3nd command line: init / build / card / list / render / probe / api."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_EXAMPLE = '''from ag3nd import *


@piece(notes="Example: a beveled crate. Origin at floor center, +Z up.")
def crate(size=0.6, bevel=0.02):
    body = extrude(rect(size, size), height=size, bevel=bevel).material("wood")
    slot = box(size * 0.7, size * 1.2, size * 0.08).move(0, 0, size * 0.5)
    body = body - slot.material("dark_wood")
    body.add_anchor("top", (0, 0, size), "+z")
    expect(body, size=(size, size, size))
    return body
'''


def _parse_params(items: list[str]) -> dict:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"bad param {it!r}: use name=value")
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _api_index():
    import inspect
    import ag3nd
    mods = [("", ag3nd)]
    for nm in ("sdf", "xf", "noise", "rand", "masks"):
        mods.append((nm + ".", getattr(ag3nd, nm)))
    for opt in ("brep", "uvtools"):
        try:
            mods.append((opt + ".", __import__(f"ag3nd.{opt}", fromlist=["x"])))
        except Exception:
            pass
    idx = {}
    for prefix, mod in mods:
        for name in dir(mod):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name)
            if inspect.ismodule(obj) or not callable(obj):
                continue
            if prefix and getattr(obj, "__module__", "") != mod.__name__:
                continue
            idx.setdefault(prefix + name, obj)
            if inspect.isclass(obj) and getattr(obj, "__module__", "").startswith("ag3nd"):
                for mn, mo in inspect.getmembers(obj):
                    if mn.startswith("_") or not callable(mo):
                        continue
                    idx.setdefault(f"{prefix}{name}.{mn}", mo)
    return idx


def _sig_line(full, obj, full_doc=False):
    import inspect
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = "(...)"
    doc = inspect.getdoc(obj) or ""
    if not full_doc:
        doc = doc.split("\n\n")[0].replace("\n", " ")
        return f"- `{full}{sig}` — {doc[:400]}"
    return f"### {full}{sig}\n\n{doc}\n"


GUIDE_MODULES = {"damage": "damage", "imperfection": "damage", "weathering": "paint", "sculpt": "sculpt",
                 "organic": "sculpt", "stylized": "stylized"}


def _sig_note(obj) -> str:
    from ._modules import is_enabled, module_of
    m = module_of(obj)
    if m == "blender":
        return " (runs Blender: not available in jobs)" if not is_enabled(m) else ""
    names = m if isinstance(m, str) else " or ".join(m or ())
    return f" (disabled for this job: enable the {names} module)" if m and not is_enabled(m) else ""


def signatures(filter_: str | None = None) -> str:
    """Signatures of public functions/classes/methods. Exact names (incl. 'Class.method' or a bare method name)
    print the full docstring; otherwise substring matches are listed; nothing found -> suggestions."""
    import difflib
    idx = _api_index()
    from ._modules import is_enabled, module_of
    idx = {k: v for k, v in idx.items() if is_enabled(module_of(v))} if filter_ is None else idx
    if filter_ is None:
        return "\n".join(["", "## Signatures (auto-generated)"] +
                         [_sig_line(k, v) for k, v in sorted(idx.items()) if "." not in k or k.count(".") == 1
                          and k.split(".")[0] in ("sdf", "xf", "noise", "rand", "masks", "brep", "uvtools")])
    q = filter_.strip()
    exact = [k for k in idx if k == q or k.endswith("." + q)]
    if exact:
        return "\n".join(_sig_line(k, idx[k], full_doc=True) + _sig_note(idx[k]) for k in sorted(exact, key=len)[:6])
    subs = [k for k in idx if q.lower() in k.lower()]
    if subs:
        return "\n".join(_sig_line(k, idx[k]) + _sig_note(idx[k]) for k in sorted(subs, key=len)[:40])
    close = difflib.get_close_matches(q, list(idx), n=8, cutoff=0.5)
    return f"no API entry matches {q!r}" + (f"; did you mean: {', '.join(close)}" if close else "")


def _views(items) -> tuple:
    out = []
    for it in items:
        out += [v.strip() for v in it.split(",") if v.strip()]
    return tuple(out)


def tri_table(geom) -> str:
    """Triangles per part family (instance index stripped), with instance counts — where the triangles go."""
    import re
    from .group import Group
    if not isinstance(geom, Group):
        return f"{getattr(geom, 'name', None) or 'part'}: {geom.num_tris} tris (single part)"
    fam: dict = {}
    for path, o, _ in geom.flatten():
        key = re.sub(r"_\d+(?=/|$)", "_*", path)
        f = fam.setdefault(key, [0, 0, o.num_tris])
        f[0] += o.num_tris
        f[1] += 1
    total = sum(v[0] for v in fam.values()) or 1
    rows = sorted(fam.items(), key=lambda kv: -kv[1][0])
    out = [f"{'family':44s} {'tris':>9s} {'share':>6s} {'count':>6s} {'each':>7s}"]
    for k, (t, n, each) in rows:
        out.append(f"{k[:44]:44s} {t:9d} {t / total * 100:5.1f}% {n:6d} {each:7d}")
    out.append(f"{'TOTAL':44s} {total:9d}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ag3nd", description="agentic 3D modelling toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init", help="create a project (ag3nd.toml, pieces/, lib/)")
    s.add_argument("dir", nargs="?", default=".")
    s = sub.add_parser("build", help="build a piece -> build/<name>/{card.yaml,preview.png}, published to the clients "
                       "(ag3nd.toml [clients])")
    s.add_argument("piece")
    s.add_argument("params", nargs="*", help="name=value overrides (JSON values)")
    s.add_argument("--force", action="store_true", help="ignore the cache")
    s.add_argument("--deps", action="store_true", help="also refresh build/ outputs of every dependency")
    s.add_argument("--no-preview", action="store_true")
    s.add_argument("--views", nargs="+", default=["front,right,top,iso"],
                   help="views, comma or space separated: front back left right top bottom iso iso_back persp")
    s = sub.add_parser("card", help="print a piece card (builds if needed)")
    s.add_argument("piece")
    s.add_argument("params", nargs="*")
    s.add_argument("--tris", action="store_true", help="triangle count table by part family (instances counted)")
    sub.add_parser("list", help="list pieces with notes and cache state")
    s = sub.add_parser("run", help="run a scratch script with the project root and lib/ importable")
    s.add_argument("script")
    s.add_argument("args", nargs=argparse.REMAINDER, help="passed to the script (flags too)")
    s = sub.add_parser("catalog", help="compact cards of all pieces (size, anchors, params) — for assembly agents")
    s.add_argument("alias", nargs="?", default=None, help="@alias of a linked project (default: this project)")
    s = sub.add_parser("export", help="export a piece to a file: .glb (Y-up, hierarchy, materials, anchors, clips), "
                       ".obj/.stl/.ply (one mesh, Z-up), or a client's format")
    s.add_argument("piece")
    s.add_argument("out", help="file to write; the suffix picks the format")
    s.add_argument("params", nargs="*", help="name=value overrides (JSON values)")
    s.add_argument("--meta", action="store_true", help="also write <out>.json: card, params, param specs and the Python "
                   "source of the piece and the project modules it imports")
    s = sub.add_parser("render", help="render a piece or a model file (.glb/.obj/.stl, or a client's format)")
    s.add_argument("target")
    s.add_argument("params", nargs="*")
    s.add_argument("-o", "--out", default=None)
    s.add_argument("--views", nargs="+", default=["front,right,top,iso"],
                   help="views, comma or space separated: front back left right top bottom iso iso_back persp")
    s.add_argument("--color-by", default="material", choices=["material", "part", "normal", "zebra"])
    s.add_argument("--wire", action="store_true")
    s.add_argument("--labels", action="store_true")
    s.add_argument("--focus", default=None, help="x,y,z zoom center (negative values ok: --focus -1,0,2)")
    s.add_argument("--radius", type=float, default=None)
    s.add_argument("--cut", default=None, help="cutaway plane, e.g. y=0 or -x=0.1")
    s.add_argument("--only", nargs="+", default=None, help="part name globs to show")
    s.add_argument("--hide", nargs="+", default=None, help="part name globs to hide")
    s.add_argument("--size", type=int, default=512)
    s.add_argument("--clip", default=None, help="animation clip to pose (with --t)")
    s.add_argument("--t", type=float, default=0.0, help="time in the clip, seconds")
    s = sub.add_parser("probe", help="numeric probes on a piece")
    s.add_argument("piece")
    s.add_argument("params", nargs="*")
    s.add_argument("--section", action="append", default=[], help="z=0.3 | x=0 | y=0.1")
    s.add_argument("--contacts", action="store_true")
    s.add_argument("--level", default="leaf", choices=["leaf", "child"], help="contacts granularity")
    s.add_argument("--ground", type=float, default=None, help="floor height for contacts")
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--ray", action="append", default=[], help="ox,oy,oz:dx,dy,dz")
    s = sub.add_parser("guide", help="craft guides: critique, organic, sculpt, imperfection, damage, scatter, stylized, image, product")
    s.add_argument("topic", nargs="?", default=None)
    s = sub.add_parser("critique", help="critique sheet + naivety metrics + checklist for a piece")
    s.add_argument("piece")
    s.add_argument("params", nargs="*")
    s.add_argument("--brief", default=None, help="what the asset should be (for the critic)")
    s.add_argument("--organic", action="store_true", help="stricter natural-form expectations")
    s.add_argument("--clean", action="store_true", help="CAD/product/machine: no imperfection flags, adds the "
                   "function-trace checklist")
    s.add_argument("--stylized", action="store_true", help="stylized assets: painted-colour coverage, mirror-perfect "
                   "flags and the stylized checklist")
    s = sub.add_parser("beauty", help="path-traced Blender render of a piece (gloss, metal, glass, vertex colours)")
    s.add_argument("piece")
    s.add_argument("params", nargs="*")
    s.add_argument("--views", nargs="+", default=["az35el18", "az-140el25"])
    s.add_argument("--size", type=int, default=640)
    s.add_argument("--samples", type=int, default=48)
    s.add_argument("-o", "--out", default=None)
    s = sub.add_parser("sweep", help="build a piece across its P() parameter ranges and report each sample")
    s.add_argument("piece")
    s.add_argument("params", nargs="*", help="name=value values to keep fixed")
    s.add_argument("--samples", type=int, default=4, help="random samples on top of min/max/corners")
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("api", help="print the agent API reference (--full adds every public signature)")
    s.add_argument("--full", action="store_true")
    s.add_argument("topic", nargs="?", default=None, help="only signatures whose name contains this")
    from .clients import add_commands
    add_commands(sub)                                   # subcommands of installed packages (entry points)
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, t in enumerate(argv[:-1]):  # allow negative coordinates: --focus -1,0,2
        if t in ("--focus", "--cut") and argv[i + 1].startswith("-"):
            argv[i] = f"{t}={argv[i + 1]}"
            argv[i + 1] = None
    argv = [t for t in argv if t is not None]
    a = ap.parse_args(argv)

    from . import GeomError
    try:
        return _run(a)
    except GeomError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def _run(a):
    from .workspace import Project, card_yaml, project
    if a.cmd == "init":
        root = Path(a.dir).resolve()
        (root / "pieces").mkdir(parents=True, exist_ok=True)
        (root / "lib").mkdir(exist_ok=True)
        if not (root / "ag3nd.toml").exists():
            (root / "ag3nd.toml").write_text('# ag3nd project\nunits = "m"\nup = "+z"\n')
        ex = root / "pieces" / "crate.py"
        if not any((root / "pieces").glob("*.py")):
            ex.write_text(_EXAMPLE)
        gi = root / ".gitignore"
        if not gi.exists():
            gi.write_text(".ag3nd/\nbuild/\nassets/\n")
        print(f"initialized ag3nd project at {root}")
        return 0
    if a.cmd == "guide":
        from importlib.resources import files
        from ._modules import filter_markdown, is_enabled
        gd = files("ag3nd") / "guides"
        every = sorted(p.name[:-3] for p in gd.iterdir() if p.name.endswith(".md"))
        topics = [t for t in every if is_enabled(GUIDE_MODULES.get(t))]
        if not a.topic:
            print("guides: " + ", ".join(topics) + "\nusage: ag3nd guide <topic>")
            return 0
        if a.topic in every and a.topic not in topics:
            print(f"guide {a.topic!r} belongs to the {GUIDE_MODULES[a.topic]} module, which is disabled for this job")
            return 2
        if a.topic not in topics:
            print(f"no guide {a.topic!r}; available: {', '.join(topics)}")
            return 2
        text, hidden = filter_markdown((gd / f"{a.topic}.md").read_text())
        print(text)
        if hidden:
            print(f"(sections for disabled modules not shown: {', '.join(hidden)})")
        return 0
    if a.cmd == "api":
        from importlib.resources import files
        from ._modules import enabled, filter_markdown
        if a.topic:
            print(signatures(a.topic))
        else:
            text, hidden = filter_markdown((files("ag3nd") / "API.md").read_text())
            print(text)
            from . import clients
            for c in clients.installed().values():   # installed clients document what they add
                if c.doc:
                    print(filter_markdown(c.doc)[0])
            mods = enabled()
            if mods is not None:
                print(f"Enabled modules for this job: {', '.join(sorted(mods)) or 'none (base only)'}"
                      + (f"; sections not shown: {', '.join(hidden)}" if hidden else ""))
            if a.full:
                print(signatures())
        return 0
    if getattr(a, "func", None) is not None:        # a command added by an installed package
        return a.func(a) or 0
    proj = project()
    if a.cmd == "export":
        return _export(proj, a)
    if a.cmd == "build":
        views = _views(a.views)
        params = _parse_params(a.params)
        n0 = len(proj.rebuilt)
        geom, card = proj.build(a.piece, params, force=a.force, outputs=True,
                                preview=not a.no_preview, views=views)
        d = proj.load_def(a.piece)
        p = proj.resolve_params(d, params)
        # dependencies rebuilt by this build: refresh their build/ outputs too, so no card or preview is stale
        stale = [(n, prm) for n, prm in proj.rebuilt[n0:] if (n, prm) != (a.piece, p)]
        for n, prm in dict.fromkeys((n, json.dumps(prm, sort_keys=True)) for n, prm in stale):
            proj.build(n, json.loads(prm), outputs=True, preview=not a.no_preview)
        if stale:
            print(f"refreshed build/ outputs of {len(set(n for n, _ in stale))} rebuilt dependenc"
                  f"{'y' if len(set(n for n, _ in stale)) == 1 else 'ies'}", file=sys.stderr)
        out = proj.output_dir(a.piece, p == d.params, proj.key(a.piece, p))
        if a.deps:
            done = set()

            def refresh(c):
                for dep in c.get("deps", []) or []:
                    k = (dep["name"], dep["key"])
                    if k in done or dep["name"].startswith("@"):
                        continue
                    done.add(k)
                    dd = proj.load_def(dep["name"])
                    _, dc = proj.build(dep["name"], dep["params"], outputs=True, preview=not a.no_preview)
                    print(f"refreshed build outputs of {dep['name']}")
                    refresh(dc)
            refresh(card)
        print((out / "card.yaml").read_text())
        return 0 if not card.get("checks", {}).get("failed") else 1
    if a.cmd == "sweep":
        from .workspace import param_sweep
        rows = param_sweep(a.piece, a.samples, seed=a.seed, params=_parse_params(a.params))
        bad = 0
        for r in rows:
            prm = " ".join(f"{k}={json.dumps(v)}" for k, v in r["params"].items()) or "(defaults)"
            state = "ok  " if r["ok"] else "FAIL"
            bad += not r["ok"]
            extra = r["error"] or (f"{r['failed']} failed checks" if r["failed"] else "")
            print(f"{state} {r['time']:7.2f}s  warn={r['warnings']:<3d} {prm}  {extra}")
        print(f"{len(rows) - bad}/{len(rows)} samples ok")
        return 1 if bad else 0
    if a.cmd == "card":
        geom, card = proj.build(a.piece, _parse_params(a.params))
        if a.tris:
            print(tri_table(geom))
            return 0
        print(card_yaml(card))
        return 0
    if a.cmd == "list":
        for n in proj.list_names():
            try:
                d = proj.load_def(n)
                fresh = proj.is_fresh(n, d.params)
                note = (d.notes or "").splitlines()[0] if d.notes else ""
                print(f"{n:30s} {'cached' if fresh else 'stale ':6s}  {note}")
            except Exception as e:  # noqa
                print(f"{n:30s} ERROR   {e}")
        return 0
    if a.cmd == "critique":
        from .critique import critique_report, critique_sheet
        geom, card = proj.build(a.piece, _parse_params(a.params))
        d = proj.load_def(a.piece)
        p = proj.resolve_params(d, _parse_params(a.params))
        out = proj.output_dir(a.piece, p == d.params, proj.key(a.piece, p))
        out.mkdir(parents=True, exist_ok=True)
        critique_sheet(geom, out / "critique.png", title=f"{a.piece} — {a.brief or ''}")
        rep = critique_report(geom, brief=a.brief or card.get("notes"), organic=a.organic, clean=a.clean,
                              stylized=a.stylized)
        (out / "critique.md").write_text(rep)
        print(rep)
        print(f"\nsheet: {out / 'critique.png'}")
        return 0
    if a.cmd == "beauty":
        from .beauty import beauty
        geom, card = proj.build(a.piece, _parse_params(a.params))
        d = proj.load_def(a.piece)
        p = proj.resolve_params(d, _parse_params(a.params))
        out = Path(a.out) if a.out else proj.output_dir(a.piece, p == d.params, proj.key(a.piece, p)) / "beauty.png"
        print(beauty(geom, out, views=a.views, size=a.size, samples=a.samples))
        return 0
    if a.cmd == "run":
        from .workspace import run_script
        run_script(a.script, a.args)
        return 0
    if a.cmd == "catalog":
        target = proj
        prefix = ""
        if a.alias:
            target = proj.linked(a.alias.lstrip("@"))
            prefix = "@" + a.alias.lstrip("@") + "/"
        for n in target.list_names():
            try:
                _, c = target.build(n)
                size = c.get("bbox", {}).get("size")
                anchors = ", ".join(c.get("anchors", {}).keys()) or "-"
                note = (c.get("notes") or "").splitlines()[0][:90] if c.get("notes") else ""
                print(f"{prefix}{n}: size={size} tris={c.get('stats', {}).get('tris', '-')} anchors=[{anchors}] params={c.get('params')}")
                if note:
                    print(f"    {note}")
                if c.get("outputs", {}).get("preview"):
                    print(f"    preview: {target.root / c['outputs']['preview']}")
            except Exception as e:  # noqa
                print(f"{prefix}{n}: ERROR {e}")
        return 0
    if a.cmd == "render":
        from .render import render
        t = Path(a.target)
        from . import clients
        if t.suffix.lower() in (".glb", ".gltf", ".stl", ".obj", ".ply") or clients.for_file(t) is not None:
            from .export import load
            geom = load(t)
            out = a.out or str(t.with_suffix(".png"))
        else:
            geom, _ = proj.build(a.target, _parse_params(a.params))
            out = a.out or str(proj.build_dir / a.target / "render.png")
        focus = tuple(float(x) for x in a.focus.split(",")) if a.focus else None
        render(geom, out, views=_views(a.views), color_by=a.color_by, wire=a.wire,
               labels=a.labels or None, focus=focus, radius=a.radius, size=a.size, cut=a.cut, only=a.only,
               hide=a.hide, clip=a.clip, t=a.t)
        print(out)
        return 0
    if a.cmd == "probe":
        from .probe import contacts, describe, ray, section_report
        geom, _ = proj.build(a.piece, _parse_params(a.params))
        print(describe(geom))
        for s in a.section:
            k, v = s.split("=")
            print(section_report(geom, **{k.strip(): float(v)}))
        if a.contacts:
            print(contacts(geom, level=a.level, ground=a.ground).summary(verbose=a.verbose))
        for r in a.ray:
            o, d = r.split(":")
            hs = ray(geom, [float(x) for x in o.split(",")], [float(x) for x in d.split(",")])
            print(f"ray {r}: " + ("; ".join(repr(h) for h in hs) if hs else "no hits"))
        return 0
    return 1


def _export(proj, a) -> int:
    from ._util import GeomError
    from .clients import Build
    from .export import export
    params = _parse_params(a.params)
    geom, card = proj.build(a.piece, params)
    if isinstance(geom, dict):
        raise GeomError(f"{a.piece} is a data piece (it returns a dict), there is no geometry to export",
                        f"its data is in {proj.output_dir(a.piece)}/data.json after `ag3nd build {a.piece}`")
    out = export(geom, a.out)
    print(out)
    if a.meta:
        d = proj.load_def(a.piece)
        p = proj.resolve_params(d, params)
        key = proj.key(a.piece, p)
        b = Build(proj, a.piece, key, geom, card, p == d.params)
        meta = {"piece": a.piece, "key": key, "params": b.params, "param_specs": card.get("param_specs"),
                "card": {k: v for k, v in card.items() if k != "outputs"}, "sources": b.sources}
        f = Path(f"{out}.json")
        f.write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
        print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
