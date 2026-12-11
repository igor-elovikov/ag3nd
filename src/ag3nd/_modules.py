"""Optional modules enabled for a job (`AG3ND_MODULES`, set by the job runner; comma separated).

Unset means everything is enabled (framework development, evaluations). Set (even empty) means only the listed
optional modules: their API sections and guides are shown, and their functions run; the rest raise.
"""
from __future__ import annotations

import functools
import os

from ._util import GeomError

# module -> the job option that enables it (for the error message)
MODULES = {
    "workflow": "guided workflow",
    "images": "references in the job",
    "stylized": "stylized",
    "damage": "wear & damage (geometry)",
    "sculpt": "sculpting tools",
    "remesh": "remeshing tools",
    "rig": "rigging tools",
    "paint": "vertex paint & material damage",
    "critique_loop": "looping with critique",
    "parametric": "parametric",
    "feedback": "feedback on an earlier build",
}
IMPLIES = {"sculpt": {"remesh"}}
ENV = "AG3ND_MODULES"


def enabled() -> set[str] | None:
    """The enabled optional modules, or None when unrestricted (AG3ND_MODULES unset)."""
    raw = os.environ.get(ENV)
    if raw is None:
        return None
    mods = {m.strip() for m in raw.split(",") if m.strip()}
    for m in list(mods):
        mods |= IMPLIES.get(m, set())
    return mods


def is_enabled(module) -> bool:
    if not module or module == "base":
        return True
    if not isinstance(module, str):
        return any(is_enabled(m) for m in module)
    mods = enabled()
    return mods is None or module in mods


def require(module, what: str) -> None:
    """Raise unless `module` (or any of a tuple of modules) is enabled."""
    mods = (module,) if isinstance(module, str) else tuple(module)
    if not any(is_enabled(m) for m in mods):
        names = " or ".join(mods)
        opts = " / ".join(f"'{MODULES.get(m, m)}'" for m in mods)
        raise GeomError(f"{what} is disabled for this job: enable the {names} module (job option {opts})",
                        "build without it, and say in the report that the task needs it")


def gated(module, what: str | None = None):
    """Decorator: the wrapped function raises unless `module` (or one of a tuple) is enabled. Marks it for
    `ag3nd api`."""
    def deco(fn):
        name = what or getattr(fn, "__qualname__", getattr(fn, "__name__", "function"))

        @functools.wraps(fn)
        def wrapper(*a, **kw):
            require(module, name)
            return fn(*a, **kw)
        wrapper.__ag3nd_module__ = module
        return wrapper
    return deco


def module_of(obj) -> str | None:
    return getattr(obj, "__ag3nd_module__", None)


def filter_markdown(text: str) -> tuple[str, list[str]]:
    """Drop sections tagged `<!-- module: name -->` (on the line after a heading) whose module is disabled.
    A section ends at the next heading of the same or higher level. Returns (text, hidden module names)."""
    lines = text.splitlines()
    out, hidden = [], []
    skip_level = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        level = len(ln) - len(ln.lstrip("#")) if ln.startswith("#") else 0
        if level and skip_level is not None and level <= skip_level:
            skip_level = None
        if skip_level is not None:
            i += 1
            continue
        if level and i + 1 < len(lines) and lines[i + 1].strip().startswith("<!-- module:"):
            mod = lines[i + 1].strip()[len("<!-- module:"):].rstrip("->").strip()
            if not is_enabled(mod):
                skip_level = level
                if mod not in hidden:
                    hidden.append(mod)
                i += 2
                continue
            out.append(ln)
            i += 2
            continue
        if ln.strip().startswith("<!-- module:"):
            i += 1
            continue
        out.append(ln)
        i += 1
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), hidden


def no_blender(fn):
    """beauty() runs Blender. Jobs (AG3ND_MODULES set) do not use Blender: the call raises there."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if enabled() is not None:
            raise GeomError(f"{fn.__name__}() runs Blender, which jobs do not use",
                            "review with render() (color_by='zebra' for surfaces, focus=/radius= for close-ups), "
                            "render_camera() and ag3nd critique")
        return fn(*a, **kw)
    wrapper.__ag3nd_module__ = "blender"
    return wrapper
