"""UV utilities: box projection (built in) and automatic atlas unwrap via xatlas (optional extra `uv`)."""
from __future__ import annotations

import numpy as np

from ._util import GeomError
from .group import Group
from .mesh import Mesh
from .solid import Solid, Tag


def uv_unwrap(obj, *, padding: int = 2, resolution: int = 1024):
    """Automatic UV atlas (charts packed in 0..1) — for baking/texturing. Solid stays a Solid (seams split
    internally), Mesh stays a Mesh. Requires `uv sync --extra uv` (xatlas)."""
    try:
        import xatlas
    except ImportError as e:  # pragma: no cover
        raise GeomError("xatlas is not installed", "install the optional extra: uv sync --extra uv") from e
    if isinstance(obj, Group):
        g = Group(obj.name, anchors=obj.anchors)
        for c in obj.children:
            g.add(c.name, uv_unwrap(c.obj, padding=padding, resolution=resolution), at=c.matrix)
        return g
    m = obj.to_mesh() if isinstance(obj, Solid) else obj
    atlas = xatlas.Atlas()
    atlas.add_mesh(m.verts.astype(np.float32), m.tris.astype(np.uint32))
    po = xatlas.PackOptions()
    po.padding = padding
    po.resolution = resolution
    atlas.generate(pack_options=po)
    vmap, idx, uvs = atlas[0]
    if isinstance(obj, Solid):
        from .solid import solid_from_arrays
        # corner uvs on the original (welded) topology keep the solid manifold
        tri_orig = vmap[idx]
        s = solid_from_arrays(m.verts, tri_orig, corner_uv=uvs[idx], weld_tol=1e-9)
        # carry the material(s): single-material solids keep theirs
        mat = obj.materials[0] if obj.materials else None
        return s.material(mat) if mat else s
    return Mesh(m.verts[vmap], idx, uv=uvs, normals=None if m.normals is None else m.normals[vmap],
                tri_mat=m.tri_mat, mats=m.mats, anchors=m.anchors, name=m.name)
