"""ag3nd — agentic 3D modelling: a small functional geometry API for code-writing agents."""
__version__ = "0.8.0a1"

from ._util import X, Y, Z, ORIGIN, FRAME_DOC, GeomError
from .curves import (Curve, Polyline, CatmullRom, Bezier, BSpline, Composite, Frames, Path2D, polyline, spline,
                     bezier, line, arc, circle_curve, helix, join, svg_path)
from .shape2d import (Shape, rect, rounded_rect, circle, ellipse, polygon, ngon, star, slot, ring, sector, stroke,
                      gear)
from .material import Material, material, PRESETS
from .base import Anchor, BBox
from .solid import Solid, union, difference, intersection, hull, solid_from_arrays
from .mesh import Mesh
from .group import Group
from .primitives import (box, cylinder, cone, sphere, ellipsoid, torus, capsule, tube, prism, wedge, pyramid,
                         rounded_box, chamfer_box, rounded_cylinder, polyhedron, icosphere)
from .ops import (extrude, offset_stack, revolve, sweep, pipe, loft, linear_array, radial_array, path_array,
                  mirror_union, match_profiles)
from .export import export_glb, export, load
from .render import render, compare, plot_section
from .probe import (stats, describe, section, section_report, ray, thickness, gap, overlap, overlap_depth,
                    contacts, expect, check,
                    measure)
from ._util import config
from . import sdf, noise
from .deform import warp, bend, twist, taper, along_path, Lattice, displace, relax, soft
from .remesh import remesh, mesh_quality
from .surface import (grid, plane, heightfield, delaunay, triangulate, revolve_surface, sweep_surface, loft_surface,
                      card, thicken, thicken_down)
from .workspace import piece, use, use_asset, project, piece_card, Project
from .serialize import geometry_hash
from .shape2d import text, gear_mesh
from . import xf
from .features import pocket, engrave, emboss, boss, hole, panel_line, bolt_pattern
from .ops import plane_matrix
from .place import height_at, drop, scatter
from . import rand
from .damage import chip_edges, wear_edges, irregular, dent, crack, jitter_transforms, sharp_edges
from .surfpaint import paint, tint, breakup
from . import masks
from .surfq import rays, closest_point, surface_sample, surface_anchor
from .imageref import (ref_grid, trace_image, image_profile, silhouette_mask, match_view, view_dir, fit_view,
                       scan_line, edge_profile, MatchResult)
from .camera import Camera, solve_camera, solve_cameras, render_camera, rectify_plane
from .beauty import beauty
from .critique import naturalness, critique_sheet, critique_report, surface_noise, surface_fidelity
from .anim import Clip, flipbook, auto_weights
from .brep import from_brep, brep_anchor, use_brep
from .workspace import P, param_sweep

# Optional modules (AG3ND_MODULES, set by the job runner): the public names of a disabled module raise.
from ._modules import gated as _gated
chip_edges, wear_edges, dent, crack, jitter_transforms = (
    _gated("damage")(f) for f in (chip_edges, wear_edges, dent, crack, jitter_transforms))
irregular = _gated(("damage", "stylized"))(irregular)        # hand-made wobble is part of the stylized look too
soft, relax = (_gated("sculpt")(f) for f in (soft, relax))
remesh, mesh_quality, surface_fidelity, surface_noise = (
    _gated("remesh")(f) for f in (remesh, mesh_quality, surface_fidelity, surface_noise))
paint, tint, breakup = (_gated("paint")(f) for f in (paint, tint, breakup))
rand.tints = _gated("paint", "rand.tints")(rand.tints)
auto_weights = _gated("rig")(auto_weights)
from ._modules import no_blender as _no_blender
beauty = _no_blender(beauty)                                 # runs Blender: framework development only, not in jobs
del _no_blender
del _gated
