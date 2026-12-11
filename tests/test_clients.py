"""Clients: the core builds geometry and hands each build to the clients, which decide how (and whether) to store it."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import ag3nd.workspace as ws
from ag3nd import *
from ag3nd import clients
from ag3nd.export import read_glb

LEG = "from ag3nd import *\nfrom lib.client_dims import H\n@piece\ndef leg(h=H):\n    return cylinder(0.02, h).material('wood')\n"
CHAIR = ("from ag3nd import *\n@piece\ndef chair():\n    g = Group('chair')\n"
         "    g.add('seat', box(0.4, 0.4, 0.03).move(0, 0, 0.45))\n"
         "    g.add('leg', use('leg'), at=[xf.move(x, 0, 0) for x in (-0.15, 0.15)])\n    return g\n")


class Recorder(clients.Client):
    name = "rec"
    suffixes = (".rec",)

    def __init__(self):
        self.builds = []

    def publish(self, build):
        self.builds.append(build)
        f = build.project.assets_dir / "rec" / f"{build.name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"key": build.key, "sources": build.sources, "deps": build.deps}))
        return f

    def export(self, obj, path, **kw):
        Path(path).write_text(obj.name)
        return Path(path)

    def load(self, path):
        return box(0.1, 0.1, 0.1)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AG3ND_CLIENTS", raising=False)
    (tmp_path / "ag3nd.toml").write_text('units = "m"\n')
    (tmp_path / "pieces").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "client_dims.py").write_text("H = 0.45\n")
    (tmp_path / "pieces" / "leg.py").write_text(LEG)
    (tmp_path / "pieces" / "chair.py").write_text(CHAIR)
    ws._PROJECT = None
    rec = clients.register(Recorder())
    yield ws.project(tmp_path), rec
    clients.unregister("rec")
    ws._PROJECT = None
    for m in [m for m in sys.modules if m in ("lib", "lib.client_dims", "client_mine")]:
        del sys.modules[m]
    for pth in (str(tmp_path / "lib"), str(tmp_path)):
        while pth in sys.path:
            sys.path.remove(pth)


def test_core_needs_no_usd():
    r = subprocess.run([sys.executable, "-c", "import sys, ag3nd, ag3nd.workspace, ag3nd.export, ag3nd.cli; "
                        "print('pxr' in sys.modules)"], capture_output=True, text=True)
    assert r.stdout.strip() == "False", r.stderr


def test_a_build_is_published_to_the_clients(proj):
    pr, rec = proj
    _, card = pr.build("chair", outputs=True, preview=False)
    b = rec.builds[-1]
    assert b.name == "chair" and b.kind == "geometry" and b.default_params and b.current
    assert set(b.sources) == {"pieces/chair.py"}                       # the piece; leg is a dep with its own build
    assert [d["name"] for d in b.deps] == ["leg"]
    leg = pr.cached(b.deps[0]["key"])                                   # a client can reach every dep's build
    assert leg.name == "leg" and set(leg.sources) == {"pieces/leg.py", "lib/client_dims.py"} and leg.geometry.name == "leg"
    import yaml
    outs = yaml.safe_load((pr.output_dir("chair") / "card.yaml").read_text())["outputs"]   # build/<name>/card.yaml
    assert outs["rec"] == "assets/rec/chair.json"
    assert json.loads((pr.root / "assets/rec/chair.json").read_text())["key"] == b.key


def test_projects_pick_their_clients(proj, monkeypatch):
    pr, rec = proj
    with open(pr.root / "ag3nd.toml", "a") as f:
        f.write("[clients]\nuse = []\n")
    pr.build("leg", outputs=True, preview=False)
    assert not rec.builds and "rec" not in (pr.output_dir("leg") / "card.yaml").read_text()
    monkeypatch.setenv("AG3ND_CLIENTS", "rec")                          # the environment wins
    pr.build("leg", outputs=True, preview=False)
    assert rec.builds
    monkeypatch.setenv("AG3ND_CLIENTS", "nope")
    with pytest.raises(GeomError, match="no ag3nd client named 'nope'"):
        pr.build("leg", outputs=True, preview=False)


def test_a_client_class_in_the_project(proj, monkeypatch):
    pr, rec = proj
    (pr.root / "lib" / "client_mine.py").write_text(
        "from ag3nd.clients import Client\nSEEN = []\nclass Mine(Client):\n    name = 'mine'\n"
        "    def publish(self, build):\n        SEEN.append(build.name)\n")
    monkeypatch.setenv("AG3ND_CLIENTS", "client_mine:Mine")
    pr.build("leg", outputs=True, preview=False)
    import client_mine
    assert client_mine.SEEN == ["leg"]
    clients.unregister("mine")


def test_export_and_load_go_through_clients_by_suffix(proj, tmp_path):
    g = Group("thing").add("a", box(0.1, 0.1, 0.1))
    assert export(g, tmp_path / "x.rec").read_text() == "thing"
    assert isinstance(load(tmp_path / "x.rec"), Solid)
    with pytest.raises(GeomError, match="other formats need a client"):
        export(g, tmp_path / "x.fbx")


def test_use_asset_needs_a_client_that_reuses(proj):
    pr, _ = proj
    with pytest.raises(GeomError, match="no installed client reuses"):
        use_asset("lamp.usdz")


def test_cli_export_with_meta(proj, capsys):
    pr, _ = proj
    from ag3nd.cli import main
    assert main(["export", "chair", "out/chair.glb", "--meta"]) == 0
    js, _ = read_glb(pr.root / "out" / "chair.glb")
    assert {n["name"] for n in js["nodes"]} >= {"chair", "seat", "leg_0", "leg_1"}
    meta = json.loads((pr.root / "out" / "chair.glb.json").read_text())
    assert meta["piece"] == "chair" and set(meta["sources"]) == {"pieces/chair.py"} and meta["card"]["bbox"]


def test_cli_commands_from_entry_points(monkeypatch, capsys):
    from importlib.metadata import EntryPoint
    import ag3nd.cli as cli

    def eps(group):
        if group == clients.COMMANDS:
            return [EntryPoint("demo", "tests_cli_demo:add", clients.COMMANDS)]
        return []
    sys.modules["tests_cli_demo"] = type(sys)("tests_cli_demo")

    def add(sub):
        s = sub.add_parser("hello")
        s.add_argument("who")
        s.set_defaults(func=lambda a: print(f"hi {a.who}"))
    sys.modules["tests_cli_demo"].add = add
    monkeypatch.setattr(clients, "entry_points", eps)
    assert cli.main(["hello", "there"]) == 0
    assert capsys.readouterr().out.strip() == "hi there"
