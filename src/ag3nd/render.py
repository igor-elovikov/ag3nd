"""Fast offscreen renders for agent feedback (moderngl / EGL, GPU or llvmpipe).

render(obj, "out.png")                       -> 2x2 sheet: front, right, top, iso (ortho, shared scale)
render(obj, views=["iso"], color_by="part")  -> categorical part colors + legend + labels on visible parts
render(obj, focus=(x,y,z), radius=0.05)      -> zoomed crop around a point (joints, contacts)
render(obj, cut="y=0")                       -> cutaway: geometry beyond the plane removed, cut faces shaded
render(scene, only=["snail*"])               -> isolate parts (glob on part names); hide=[...] to drop parts
render([a, b, c], layout="row")              -> objects side by side for comparison
compare(a, b, "diff.png")                    -> same cameras, A | B | difference
Views: front (looks +Y at the -Y face), back, left, right, top, bottom, iso, iso_back, iso_left, persp, persp_back.
"""
from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ._util import GeomError, config, fmt, nice_step, normalize_rows
from .group import Group
from .material import id_color
from .mesh import Mesh
from .solid import Solid

_CTX = None
_PROG = None

_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 mv;
in vec3 in_pos;
in vec3 in_nrm;
in vec4 in_tint;
out vec3 v_nrm;
out vec3 v_vpos;
out vec3 v_wpos;
out vec4 v_tint;
void main(){
  gl_Position = mvp * vec4(in_pos, 1.0);
  v_tint = in_tint;
  v_nrm = mat3(mv) * in_nrm;
  v_vpos = (mv * vec4(in_pos, 1.0)).xyz;
  v_wpos = in_pos;
}
"""

_GS = """
#version 330
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
in vec3 v_nrm[];
in vec3 v_vpos[];
in vec3 v_wpos[];
in vec4 v_tint[];
out vec3 g_nrm;
out vec3 g_vpos;
out vec3 g_wpos;
out vec4 g_tint;
out vec3 g_bary;
flat out int g_prim;
void main(){
  for(int i=0;i<3;i++){
    gl_Position = gl_in[i].gl_Position;
    g_nrm = v_nrm[i];
    g_vpos = v_vpos[i];
    g_wpos = v_wpos[i];
    g_tint = v_tint[i];
    g_bary = vec3(i==0, i==1, i==2);
    g_prim = gl_PrimitiveIDIn;
    EmitVertex();
  }
  EndPrimitive();
}
"""

_FS = """
#version 330
uniform sampler2D tri_tex;   // rgb color, a = part index
uniform sampler2D tri_tex2;  // r = alpha, g = double sided, b = roughness, a = metallic
uniform sampler2D tri_tex3;  // rgb = emissive
uniform int tex_w;
uniform int wire;
uniform int flat_shade;
uniform int color_mode; // 0 material, 1 part id, 2 normal, 3 zebra
uniform float ortho;
uniform int pass_mode;  // 0 opaque, 1 transparent
uniform vec4 cut_plane; // xyz normal, w offset; geometry with dot(n,p) > w is removed
uniform int use_cut;
in vec3 g_nrm;
in vec3 g_vpos;
in vec3 g_wpos;
in vec4 g_tint;
in vec3 g_bary;
flat in int g_prim;
layout(location=0) out vec4 out_col;
layout(location=1) out vec4 out_nd;
layout(location=2) out vec4 out_id;
void main(){
  if (use_cut == 1 && dot(cut_plane.xyz, g_wpos) > cut_plane.w) discard;
  ivec2 tc = ivec2(g_prim % tex_w, g_prim / tex_w);
  vec4 td = texelFetch(tri_tex, tc, 0);
  vec4 t2 = texelFetch(tri_tex2, tc, 0);
  float alpha = t2.r;
  bool dsided = t2.g > 0.5;
  bool transparent = alpha < 0.99 && color_mode == 0;
  if (pass_mode == 0 && transparent) discard;
  if (pass_mode == 1 && !transparent) discard;
  vec3 n = normalize(g_nrm);
  vec3 fn = normalize(cross(dFdx(g_vpos), dFdy(g_vpos)));
  if (flat_shade == 1 || length(g_nrm) < 0.1) n = fn;
  vec3 vdir = ortho > 0.5 ? vec3(0,0,1) : normalize(-g_vpos);
  bool back = dot(fn, vdir) < 0.0;
  if (dot(n, vdir) < 0.0) n = -n;
  vec3 base = td.rgb;
  if (color_mode == 0) base = mix(base, g_tint.rgb, clamp(g_tint.a, 0.0, 1.0));
  if (color_mode == 2) base = 0.5 + 0.5 * n;
  float rough = color_mode == 0 ? clamp(t2.b, 0.02, 1.0) : 0.5;
  float metal = color_mode == 0 ? clamp(t2.a, 0.0, 1.0) : 0.0;
  vec3 L1 = normalize(vec3(-0.45, 0.65, 0.75));
  vec3 L2 = normalize(vec3(0.6, -0.2, 0.5));
  float hemi = 0.5 + 0.5 * n.y;
  float d1 = max(dot(n, L1), 0.0);
  float d2 = max(dot(n, L2), 0.0);
  vec3 h = normalize(L1 + vdir);
  float spec = pow(max(dot(n, h), 0.0), mix(110.0, 6.0, rough)) * mix(0.55, 0.04, rough);
  vec3 scol = mix(vec3(1.0), base * 1.6, metal);
  vec3 col = base * (1.0 - 0.45 * metal) * (0.38 + 0.22 * hemi + 0.48 * d1 + 0.16 * d2) + scol * spec;
  if (color_mode == 3) {   // zebra: stripes of a striped environment reflected by the normals (continuity check)
    vec3 rv = reflect(-vdir, n);
    float ph = rv.y * 9.0 * 6.2831853;
    float band = clamp(0.5 + 0.5 * sin(ph) / max(fwidth(ph), 1e-4), 0.0, 1.0);
    col = mix(vec3(0.07), vec3(0.96), band);
  }
  if (color_mode == 0) {
    vec3 em = texelFetch(tri_tex3, tc, 0).rgb;
    float es = max(max(em.r, em.g), em.b);
    if (es > 0.0) col = mix(col, em / es, clamp(es, 0.0, 1.0)) + 0.15 * em;
  }
  if (back && !dsided) {
    if (use_cut == 1) col = base * 0.45 + vec3(0.05);              // cut interior: darker section fill
    else col = mix(col, vec3(0.85, 0.1, 0.6), 0.55);               // inside-out faces show magenta
  }
  if (wire == 1) {
    vec3 d = fwidth(g_bary);
    vec3 a = smoothstep(vec3(0.0), d * 1.2, g_bary);
    float e = min(min(a.x, a.y), a.z);
    col = mix(col * 0.35, col, e);
  }
  if (pass_mode == 1) {
    out_col = vec4(col, max(alpha, 0.15));
    out_nd = vec4(0.0);
    out_id = vec4(0.0);
  } else {
    out_col = vec4(col, 1.0);
    out_nd = vec4(n, -g_vpos.z);
    out_id = vec4(td.a + 1.0, 0.0, 0.0, 1.0);
  }
}
"""


def _ctx():
    global _CTX, _PROG
    if _CTX is None:
        import moderngl
        try:
            _CTX = moderngl.create_standalone_context(backend="egl")
        except Exception:
            try:
                _CTX = moderngl.create_standalone_context()
            except Exception as e:  # pragma: no cover
                raise GeomError(f"no OpenGL context available for rendering: {e}",
                                "install Mesa (EGL/llvmpipe) or run on a machine with a GPU")
        _PROG = _CTX.program(vertex_shader=_VS, geometry_shader=_GS, fragment_shader=_FS)
    return _CTX, _PROG


# ---------------------------------------------------------------- scene collection

@dataclass
class _Part:
    name: str
    mesh: Mesh


def _to_mesh(o, sharp_angle):
    if isinstance(o, Solid):
        return o.to_mesh(sharp_angle)
    if o.normals is None or o.shade is not None:
        return o.compute_normals(o.shade if o.shade is not None else (sharp_angle or config.sharp_angle))
    return o


def _collect(obj, sharp_angle, layout: str | None = None) -> list[_Part]:
    parts: list[_Part] = []
    if isinstance(obj, (dict, list, tuple)):
        items = list(obj.items()) if isinstance(obj, dict) else \
            [(getattr(v, "name", None) or f"obj{i}", v) for i, v in enumerate(obj)]
        offset = 0.0
        gap = None
        for k, v in items:
            if layout == "row":
                bb = v.bbox
                if gap is None:
                    gap = 0.15 * max(float(np.max(v.bbox.size)), 1e-6)
                v = v.move(offset - bb.min[0], -bb.center[1], 0)
                offset += float(bb.size[0]) + gap
            sub = _collect(v, sharp_angle)
            for p in sub:
                single = len(sub) == 1 and not isinstance(v, Group)
                parts.append(_Part(str(k) if single else f"{k}/{p.name}", p.mesh))
        return parts
    if isinstance(obj, Group):
        for path, o, M, t in obj.flatten_tinted():
            o = o.transform(M) if not np.allclose(M, np.eye(4)) else o
            m = _to_mesh(o, sharp_angle)
            parts.append(_Part(path, m.tinted(t) if t is not None else m))
        return parts
    if isinstance(obj, Solid):
        return [_Part(obj.name or "solid", obj.to_mesh(sharp_angle))]
    if isinstance(obj, Mesh):
        return [_Part(obj.name or "mesh", _to_mesh(obj, sharp_angle))]
    raise GeomError(f"cannot render {type(obj).__name__}", "pass a Solid, Mesh, Group, list or dict of them")


def _filter(parts, only, hide):
    def match(n, pats):
        return any(fnmatch.fnmatch(n, p) or fnmatch.fnmatch(n.split("/")[-1], p) or n.startswith(p + "/")
                   for p in pats)
    if only:
        only = [only] if isinstance(only, str) else list(only)
        parts = [p for p in parts if match(p.name, only)]
    if hide:
        hide = [hide] if isinstance(hide, str) else list(hide)
        parts = [p for p in parts if not match(p.name, hide)]
    if not parts:
        raise GeomError("render: no parts left after only=/hide= filtering", "check the part names (see the legend)")
    return parts


_VIEWS = {
    # name: (direction from target to camera, up)
    "front": ((0, -1, 0), (0, 0, 1)),
    "back": ((0, 1, 0), (0, 0, 1)),
    "right": ((1, 0, 0), (0, 0, 1)),
    "left": ((-1, 0, 0), (0, 0, 1)),
    "top": ((0, 0, 1), (0, 1, 0)),
    "bottom": ((0, 0, -1), (0, -1, 0)),
    "iso": ((1, -1, 0.8), (0, 0, 1)),
    "iso_back": ((-1, 1, 0.8), (0, 0, 1)),
    "iso_left": ((-1, -1, 0.8), (0, 0, 1)),
    "iso_back_right": ((1, 1, 0.8), (0, 0, 1)),
    "persp": ((1.1, -1.6, 0.9), (0, 0, 1)),
    "persp_back": ((-1.1, 1.6, 0.9), (0, 0, 1)),
    "persp_left": ((-1.1, -1.6, 0.9), (0, 0, 1)),
    "persp_low": ((1.2, -1.8, 0.25), (0, 0, 1)),
}


def _parse_view(v):
    """View spec -> (name_or_tuple, persp_fov or None). Accepts preset names, (dir, up) tuples,
    dicts {azimuth, elevation, fov, roll} and strings like 'az30el20' / 'az-45el10fov35'."""
    import re as _re
    if isinstance(v, str):
        m = _re.fullmatch(r"az(-?[\d.]+)el(-?[\d.]+)(?:fov([\d.]+))?", v.replace(" ", ""))
        if m:
            v = {"azimuth": float(m.group(1)), "elevation": float(m.group(2)),
                 "fov": float(m.group(3)) if m.group(3) else None}
    if isinstance(v, dict):
        from .imageref import view_dir
        d, up = view_dir(v.get("azimuth", 0.0), v.get("elevation", 0.0), v.get("roll", 0.0))
        return (tuple(d), tuple(up)), v.get("fov")
    if isinstance(v, str) and v.startswith("persp"):
        return v, 30.0
    return v, None


def _view_basis(name):
    if isinstance(name, dict) or (isinstance(name, str) and name.startswith("az")):
        name = _parse_view(name)[0]
    if isinstance(name, str):
        if name not in _VIEWS:
            raise GeomError(f"unknown view {name!r}", f"use one of {', '.join(_VIEWS)} or a (dir, up) tuple")
        d, u = _VIEWS[name]
    else:
        d, u = name
    d = np.asarray(d, float)
    d /= np.linalg.norm(d)
    u = np.asarray(u, float)
    r = np.cross(u, d)
    if np.linalg.norm(r) < 1e-9:
        r = np.cross((0, 1, 0), d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    return d, u, r


def _look(d, u, r, target, dist):
    eye = target + d * dist
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, d
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _ortho(half_w, half_h, near, far):
    m = np.eye(4)
    m[0, 0] = 1 / half_w
    m[1, 1] = 1 / half_h
    m[2, 2] = -2 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def _persp(fov_y, aspect, near, far):
    f = 1 / math.tan(math.radians(fov_y) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def _parse_cut(cut, lo=None, hi=None):
    """'x=0.1' removes x > 0.1, '-y=0' removes y < 0. Side names remove the half nearest that side's camera
    (through the bbox centre): 'front' lets the front view look inside, also 'back', 'left', 'right', 'top'."""
    if cut is None:
        return None
    sides = {"front": ("-y", 1), "back": ("y", 1), "left": ("-x", 0), "right": ("x", 0), "top": ("z", 2),
             "bottom": ("-z", 2)}
    if isinstance(cut, str) and cut in sides and lo is not None:
        ax, k = sides[cut]
        c = (lo[k] + hi[k]) / 2
        cut = f"{ax}={c}"
    if isinstance(cut, str):
        k, v = cut.replace(" ", "").split("=")
        neg = k.startswith("-")
        k = k.lstrip("+-")
        n = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[k]
        n = np.array(n, float) * (-1 if neg else 1)
        return n, float(v) * (-1 if neg else 1)
    p, n = cut
    n = np.asarray(n, float)
    n /= np.linalg.norm(n)
    return n, float(np.dot(n, np.asarray(p, float)))


# ---------------------------------------------------------------- core draw

def _family(name: str) -> str:
    import re as _re
    head = name.split("/")[0]
    return _re.sub(r"_?\d+$", "", head) or head


class _Scene:
    def __init__(self, parts: list[_Part], color_by: str):
        ctx, prog = _ctx()
        self.parts = parts
        self.families = None
        if color_by == "part" and len(parts) > 40:  # colour + legend by family (child / instance group)
            fams = []
            for p in parts:
                f = _family(p.name)
                if f not in fams:
                    fams.append(f)
            self.families = fams
            self.fam_of = [fams.index(_family(p.name)) for p in parts]
        pos, nrm, tnt, idx, tri_data, tri_data2, tri_data3 = [], [], [], [], [], [], []
        off = 0
        for pi, p in enumerate(parts):
            m = p.mesh
            if len(m.tris) == 0:
                continue
            n = m.normals if m.normals is not None else np.zeros_like(m.verts)
            pos.append(m.verts.astype(np.float32))
            nrm.append(n.astype(np.float32))
            tnt.append((m.tint if getattr(m, "tint", None) is not None else np.zeros((len(m.verts), 4))).astype(np.float32))
            idx.append((m.tris + off).astype(np.uint32))
            off += len(m.verts)
            if color_by == "part":
                ci = self.fam_of[pi] if self.families else pi
                cols = np.tile(np.array(id_color(ci)), (len(m.tris), 1))
            else:
                cols = np.array([mat.color[:3] for mat in m.mats])[m.tri_mat]
            alpha = np.array([mat.color[3] for mat in m.mats])[m.tri_mat]
            ds = np.array([1.0 if mat.double_sided else 0.0 for mat in m.mats])[m.tri_mat]
            tri_data.append(np.concatenate([cols, np.full((len(m.tris), 1), pi)], axis=1).astype(np.float32))
            rough = np.array([mat.roughness for mat in m.mats])[m.tri_mat]
            metal = np.array([mat.metallic for mat in m.mats])[m.tri_mat]
            tri_data2.append(np.column_stack([alpha, ds, rough, metal]).astype(np.float32))
            em = np.array([list(mat.emissive)[:3] for mat in m.mats], float)[m.tri_mat]
            tri_data3.append(np.column_stack([em, np.zeros(len(em))]).astype(np.float32))
        if not pos:
            raise GeomError("nothing to render (empty geometry)", "check that the object is not empty")
        self.pos = np.vstack(pos)
        self.ctx, self.prog = ctx, prog
        vbo = ctx.buffer(np.hstack([self.pos, np.vstack(nrm), np.vstack(tnt)]).astype(np.float32).tobytes())
        ibo = ctx.buffer(np.vstack(idx).tobytes())
        self.vao = ctx.vertex_array(prog, [(vbo, "3f 3f 4f", "in_pos", "in_nrm", "in_tint")], index_buffer=ibo)
        td, td2, td3 = np.vstack(tri_data), np.vstack(tri_data2), np.vstack(tri_data3)
        self.has_transparent = bool((td2[:, 0] < 0.99).any()) and color_by == "material"
        ntri = len(td)
        w = min(ntri, 4096)
        h = (ntri + w - 1) // w
        texs = []
        for arr in (td, td2, td3):
            pad = np.zeros((w * h, 4), np.float32)
            pad[:ntri] = arr
            t = ctx.texture((w, h), 4, pad.tobytes(), dtype="f4")
            t.filter = (ctx.NEAREST, ctx.NEAREST)
            texs.append(t)
        self.tex, self.tex2, self.tex3 = texs
        self.tex_w = w
        self._res = [vbo, ibo, self.vao, self.tex, self.tex2, self.tex3]
        self.lo = self.pos.min(0)
        self.hi = self.pos.max(0)

    def release(self):
        for r in self._res:
            r.release()

    def draw(self, mvp, mv, size, *, wire, flat, color_mode, ortho, cut=None, ss=2):
        ctx, prog = self.ctx, self.prog
        W, H = size[0] * ss, size[1] * ss
        col = ctx.renderbuffer((W, H), 4)
        nd = ctx.renderbuffer((W, H), 4, dtype="f4")
        idb = ctx.renderbuffer((W, H), 4, dtype="f4")
        dep = ctx.depth_renderbuffer((W, H))
        fbo = ctx.framebuffer([col, nd, idb], dep)
        fbo.use()
        ctx.enable(ctx.DEPTH_TEST)
        ctx.disable(ctx.CULL_FACE)
        ctx.disable(ctx.BLEND)
        fbo.clear(0, 0, 0, 0)
        prog["mvp"].write(mvp.T.astype("f4").tobytes())
        prog["mv"].write(mv.T.astype("f4").tobytes())
        prog["tex_w"].value = self.tex_w
        prog["wire"].value = int(wire)
        prog["flat_shade"].value = int(flat)
        prog["color_mode"].value = color_mode
        prog["ortho"].value = 1.0 if ortho else 0.0
        prog["use_cut"].value = 1 if cut is not None else 0
        prog["cut_plane"].value = tuple(cut[0].tolist()) + (cut[1],) if cut is not None else (0, 0, 1, 0)
        self.tex.use(0)
        self.tex2.use(1)
        self.tex3.use(2)
        prog["tri_tex"].value = 0
        prog["tri_tex2"].value = 1
        prog["tri_tex3"].value = 2
        prog["pass_mode"].value = 0
        self.vao.render()
        if self.has_transparent:
            ctx.enable(ctx.BLEND)
            # colour: over-blend; alpha: accumulate (glass over an opaque part stays opaque, no background bleed)
            ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA, ctx.ONE, ctx.ONE_MINUS_SRC_ALPHA
            ctx.depth_mask = False
            prog["pass_mode"].value = 1
            ctx.enable(ctx.CULL_FACE)
            ctx.cull_face = "back"
            ctx.front_face = "cw"    # far (back) faces first ...
            self.vao.render()
            ctx.front_face = "ccw"   # ... then near faces: no order-dependent mosaic on closed shells
            self.vao.render()
            ctx.disable(ctx.CULL_FACE)
            ctx.depth_mask = True
            ctx.disable(ctx.BLEND)
        rgba = np.frombuffer(fbo.read(components=4, attachment=0), np.uint8).reshape(H, W, 4)[::-1]
        ndb = np.frombuffer(fbo.read(components=4, attachment=1, dtype="f4"), np.float32).reshape(H, W, 4)[::-1]
        idbuf = np.frombuffer(fbo.read(components=4, attachment=2, dtype="f4"), np.float32).reshape(H, W, 4)[::-1, :, 0]
        for r in (fbo, col, nd, idb, dep):
            r.release()
        return rgba, ndb, np.rint(idbuf).astype(np.int32) - 1


def _edges(nd: np.ndarray, mask: np.ndarray, depth_tol: float) -> np.ndarray:
    """Silhouettes, depth discontinuities (second difference, so smooth slopes don't draw dashes) and creases."""
    n = nd[..., :3]
    d = nd[..., 3]
    e = np.zeros(mask.shape, bool)
    for ax in (0, 1):
        n2 = np.roll(n, 1, axis=ax)
        d2 = np.roll(d, 1, axis=ax)
        d0 = np.roll(d, -1, axis=ax)
        m2 = np.roll(mask, 1, axis=ax)
        m0 = np.roll(mask, -1, axis=ax)
        both = mask & m2
        crease = both & (np.einsum("ijk,ijk->ij", n, n2) < 0.75)
        lap = np.abs(d2 - 2 * d + d0)
        step = both & m0 & (lap > depth_tol) & (np.abs(d - d2) > depth_tol)
        sil = mask != m2
        e |= crease | step | sil
    return e


def _font(size: int):
    from importlib.resources import files
    for f in (str(files("ag3nd") / "fonts" / "DejaVuSans.ttf"), "DejaVuSans.ttf",
              "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _render_view(scene: _Scene, view, size: int, *, half_extent: float, target, color_by: str, wire: bool,
                 edges: bool, grid: bool, labels: bool, flat: bool, bg, title: str | None, cut=None):
    vspec, vfov = _parse_view(view)
    d, u, r = _view_basis(vspec)
    persp = vfov is not None
    axis_view = isinstance(view, str) and view in ("front", "back", "left", "right", "top", "bottom")
    # reserve the title bar: enlarge the extent and shift the target so content stays below it
    th = max(11, size // 40) + 8
    he0 = half_extent
    half_extent = he0 * size / (size - th)
    target = np.asarray(target, float) + u * (half_extent - he0)
    span = float(np.linalg.norm(scene.hi - scene.lo)) + 1e-9
    dist = span * 2 + half_extent * 4
    mv = _look(d, u, r, target, dist)
    near, far = max(dist - span * 2 - half_extent * 2, 1e-4), dist + span * 2 + half_extent * 2
    if persp:
        fov = float(vfov)
        dist_p = half_extent / math.tan(math.radians(fov / 2)) * 1.05
        mv = _look(d, u, r, target, dist_p)
        near, far = max(dist_p * 0.05, 1e-4), dist_p + span * 2
        proj = _persp(fov, 1.0, near, far)
    else:
        proj = _ortho(half_extent, half_extent, near, far)
    mvp = proj @ mv
    ss = 2
    rgba, nd, ids = scene.draw(mvp, mv, (size, size), wire=wire, flat=flat,
                               color_mode={"material": 0, "part": 1, "normal": 2, "zebra": 3}[color_by], ortho=not persp,
                               cut=cut, ss=ss)
    mask = rgba[..., 3] > 0
    img = np.zeros(rgba.shape[:2] + (3,), np.float32)
    img[:] = np.array(bg, np.float32)
    step = None
    W = size * ss
    px_per_m = W / (2 * half_extent)
    if grid and axis_view:
        step = nice_step(2 * he0, 8)
        c_r = float(np.dot(target, r))
        c_u = float(np.dot(target, u))
        xs = np.arange(math.floor((c_r - half_extent) / step), math.ceil((c_r + half_extent) / step) + 1) * step
        ys = np.arange(math.floor((c_u - half_extent) / step), math.ceil((c_u + half_extent) / step) + 1) * step
        gl = np.zeros(mask.shape, np.float32)
        for x in xs:
            px = int(round((x - c_r + half_extent) * px_per_m))
            if 0 <= px < W:
                gl[:, max(px - 1, 0):px + 1] = 1.0 if abs(x) < 1e-9 else 0.5
        for y in ys:
            py = int(round((half_extent - (y - c_u)) * px_per_m))
            if 0 <= py < W:
                gl[max(py - 1, 0):py + 1, :] = np.maximum(gl[max(py - 1, 0):py + 1, :], 1.0 if abs(y) < 1e-9 else 0.5)
        img = img * (1 - 0.12 * gl[..., None])
        img[gl >= 1.0] = np.array([0.55, 0.62, 0.75])
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    img = img * (1 - a) + rgba[..., :3].astype(np.float32) / 255.0 * a
    if edges:
        dt = half_extent * 2 * 0.004 if not persp else span * 0.01
        opaque = ids >= 0
        e = _edges(nd, opaque, dt)
        img[e] = img[e] * 0.25
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    dr = ImageDraw.Draw(out)
    f = _font(max(11, size // 40))
    fsmall = _font(max(9, size // 52))
    head = title or (view if isinstance(view, str) else
                     ("az{a:g} el{e:g}".format(a=view.get("azimuth", 0), e=view.get("elevation", 0))
                      if isinstance(view, dict) else "view"))
    if cut is not None:
        head += "  [cut]"
    if step is not None:
        head += f"   grid {fmt(step, 3)} m"
        px_m = size / (2 * half_extent)
        c_r = float(np.dot(target, r))
        c_u = float(np.dot(target, u))
        for x in np.arange(math.ceil((c_r - half_extent) / step), math.floor((c_r + half_extent) / step) + 1) * step:
            px = (x - c_r + half_extent) * px_m
            if 18 < px < size - 18:
                dr.text((px + 2, size - fsmall.size - 3), f"{fmt(x, 3)}", fill=(90, 100, 120), font=fsmall)
        for y in np.arange(math.ceil((c_u - half_extent) / step), math.floor((c_u + half_extent) / step) + 1) * step:
            py = (half_extent - (y - c_u)) * px_m
            if 18 < py < size - 18:
                dr.text((3, py - fsmall.size - 1), f"{fmt(y, 3)}", fill=(90, 100, 120), font=fsmall)
        axes = {"front": "x→ z↑", "back": "-x→ z↑", "right": "y→ z↑", "left": "-y→ z↑", "top": "x→ y↑",
                "bottom": "x→ -y↑"}.get(view if isinstance(view, str) else "", "")
        if axes:
            head += f"   ({axes})"
    elif grid and not persp:
        sb = nice_step(2 * he0, 5)
        px = sb * size / (2 * half_extent)
        y0 = size - 14
        dr.line([(10, y0), (10 + px, y0)], fill=(40, 40, 40), width=2)
        dr.line([(10, y0 - 4), (10, y0 + 4)], fill=(40, 40, 40), width=2)
        dr.line([(10 + px, y0 - 4), (10 + px, y0 + 4)], fill=(40, 40, 40), width=2)
        dr.text((14 + px, y0 - fsmall.size + 2), f"{fmt(sb, 3)} m", fill=(40, 40, 40), font=fsmall)
    if title != "":   # title="" -> clean image (no view label), e.g. for masks
        dr.rectangle([0, 0, size, f.size + 6], fill=(255, 255, 255))
        dr.text((4, 2), head, fill=(20, 20, 20), font=f)
    if labels:
        _draw_labels(dr, ids, ss, scene, color_by, fsmall, size)
    return out


def _draw_labels(dr, ids, ss, scene, color_by, font, size):
    """Label each part at the centroid of its VISIBLE pixels (hidden parts get no label)."""
    small = ids[::ss, ::ss]
    placed = []
    vals, counts = np.unique(small[small >= 0], return_counts=True)
    top = vals[np.argsort(-counts)][:30]  # label at most the 30 most visible parts
    for pi in top:
        ys, xs = np.nonzero(small == pi)
        if len(xs) < 6:
            continue
        cx, cy = float(np.median(xs)), float(np.median(ys))
        # snap to a pixel of the part nearest the median (concave parts)
        k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        x, y = float(xs[k]), float(ys[k])
        txt = scene.parts[pi].name.split("/")[-1][:20]
        tw = dr.textlength(txt, font=font)
        box = [x - tw / 2 - 2, y - font.size / 2 - 1, x + tw / 2 + 2, y + font.size / 2 + 2]
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed):
            y += font.size + 2
            box = [box[0], box[1] + font.size + 2, box[2], box[3] + font.size + 2]
        placed.append(box)
        dr.rectangle(box, fill=(255, 255, 255))
        ci = scene.fam_of[int(pi)] if getattr(scene, "families", None) else int(pi)
        c = tuple(int(255 * v * 0.8) for v in id_color(ci)) if color_by == "part" else (30, 30, 30)
        dr.text((x - tw / 2, y - font.size / 2), txt, fill=c, font=font)


def _fit(lo, hi, views, focus=None, radius=None, margin=1.08):
    if focus is not None:
        if radius is None:
            raise GeomError("focus needs radius=", "e.g. render(obj, focus=(0,0,1), radius=0.1)")
        return np.asarray(focus, float), float(radius)
    target = (lo + hi) / 2
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - target
    he = 1e-6
    for v in views:
        _, u, r = _view_basis(_parse_view(v)[0])
        he = max(he, np.abs(corners @ r).max(), np.abs(corners @ u).max())
    return target, he * margin


def render(obj, path=None, *, views=("front", "right", "top", "iso"), size: int = 512, color_by: str = "material",
           wire: bool = False, edges: bool = True, grid: bool = True, labels: bool | None = None, flat: bool = False,
           focus=None, radius: float | None = None, cut=None, only=None, hide=None, layout: str | None = None,
           bg=(0.97, 0.97, 0.98), sharp_angle: float | None = None, legend: bool | None = None,
           title: str | None = None, clip: str | None = None, t: float = 0.0):
    """Render views into one image (grid of `size` px tiles). Returns a PIL image; saves PNG if path given.
    clip=, t=: render a Group posed at time t of an animation clip (Group.pose).

    color_by: 'material' | 'part' (categorical colors per part, legend + labels) | 'normal' | 'zebra' (reflected
    stripes: kinks and wobbles in the stripes are dents, facets and highlight breaks a silhouette never shows —
    check smooth product shells and blends with it).
    wire: triangle edges. labels: part names on their visible pixels (default on for color_by='part').
    focus=(x,y,z), radius=r: zoom; usually combine with only=/hide= so other parts don't block the view.
    cut: 'front' | 'back' | 'left' | 'right' | 'top' (remove the half facing that view, through the bbox centre),
         'x=0' (removes x > 0), '-y=0.1' (removes y < 0.1), or (point, normal) (removes the side the normal points to).
    views: preset names, 'az30el20' / 'az30el20fov35' strings, or dicts {azimuth, elevation, fov}
         (azimuth 0 = front, 90 = right; fov=None -> orthographic).
    only / hide: glob patterns on part names (legend names), e.g. only=["snail*", "terrain"].
    layout='row': place list/dict items side by side (instead of in place).
    Transparent materials (alpha < 1) are blended; double-sided materials are lit on both sides.
    All ortho views share one scale (grid spacing in each title bar). Back faces render magenta.
    """
    from .anim import rest_visible
    obj = obj.pose(clip, t) if clip is not None else rest_visible(obj)   # rest pose: what the export shows
    if color_by not in ("material", "part", "normal", "zebra"):
        raise GeomError(f"color_by {color_by!r}", "use 'material', 'part', 'normal' or 'zebra'")
    if isinstance(views, str):
        views = tuple(v.strip() for v in views.split(",")) if "," in views else (views,)
    parts = _filter(_collect(obj, sharp_angle, layout), only, hide)
    scene = _Scene(parts, color_by)
    cutp = _parse_cut(cut, scene.lo, scene.hi)
    lab = labels if labels is not None else (color_by == "part")
    try:
        target, he = _fit(scene.lo, scene.hi, views, focus, radius)
        tiles = [_render_view(scene, v, size, half_extent=he, target=target, color_by=color_by, wire=wire,
                              edges=edges, grid=grid, labels=lab, flat=flat, bg=bg,
                              title="" if title == "" else None, cut=cutp)
                 for v in views]
    finally:
        scene.release()
    n = len(tiles)
    cols = 1 if n == 1 else 2 if n <= 4 else 3
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * size), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * size, (i // cols) * size))
    dr = ImageDraw.Draw(sheet)
    for i in range(1, cols):
        dr.line([(i * size, 0), (i * size, rows * size)], fill=(200, 200, 200))
    for j in range(1, rows):
        dr.line([(0, j * size), (cols * size, j * size)], fill=(200, 200, 200))
    show_legend = legend if legend is not None else (
        color_by == "part" or len({m.name for p in scene.parts for m in p.mesh.mats}) > 1)
    if show_legend:
        if scene.families:
            fam_parts = [_Part(f"{f} ({sum(1 for k in scene.fam_of if k == i)})", None)
                         for i, f in enumerate(scene.families)]
            sheet = _add_legend(sheet, fam_parts, color_by)
        else:
            sheet = _add_legend(sheet, scene.parts, color_by)
    if title:   # "" = no titles at all
        sheet = _add_title(sheet, title)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(p)
    return sheet


def _add_title(img: Image.Image, title: str) -> Image.Image:
    f = _font(14)
    out = Image.new("RGB", (img.width, img.height + 22), (255, 255, 255))
    out.paste(img, (0, 22))
    ImageDraw.Draw(out).text((6, 3), title, fill=(0, 0, 0), font=f)
    return out


def _add_legend(img: Image.Image, parts: list[_Part], color_by: str) -> Image.Image:
    f = _font(12)
    if color_by == "part":
        entries = [(p.name[:28], id_color(i)) for i, p in enumerate(parts)]
    else:
        seen = {}
        for p in parts:
            for m in p.mesh.mats:
                seen.setdefault(m.name, m.color[:3])
        entries = list(seen.items())
    entries = entries[:60]
    colw = 180
    per_col = max(1, (img.height - 8) // 16)
    ncol = (len(entries) + per_col - 1) // per_col
    out = Image.new("RGB", (img.width + ncol * colw, img.height), (255, 255, 255))
    out.paste(img, (0, 0))
    dr = ImageDraw.Draw(out)
    for i, (name, c) in enumerate(entries):
        x = img.width + (i // per_col) * colw + 6
        y = 6 + (i % per_col) * 16
        dr.rectangle([x, y + 2, x + 11, y + 13], fill=tuple(int(255 * v) for v in c), outline=(60, 60, 60))
        dr.text((x + 16, y), name, fill=(20, 20, 20), font=f)
    return out


def compare(a, b, path=None, *, views=("front", "right", "top", "iso"), size: int = 384, labels=("before", "after"),
            color_by: str = "material"):
    """Before/after with identical cameras. Rows = views; columns = A | B | diff (changed pixels magenta)."""
    if isinstance(views, str):
        views = (views,)
    sa_scene = _Scene(_collect(a, None), color_by)
    sb_scene = _Scene(_collect(b, None), color_by)
    try:
        lo = np.minimum(sa_scene.lo, sb_scene.lo)
        hi = np.maximum(sa_scene.hi, sb_scene.hi)
        target, he = _fit(lo, hi, views)
        rows = []
        for v in views:
            ia = _render_view(sa_scene, v, size, half_extent=he, target=target, color_by=color_by, wire=False,
                              edges=True, grid=True, labels=False, flat=False, bg=(0.97, 0.97, 0.98),
                              title=f"{labels[0]} · {v}")
            ib = _render_view(sb_scene, v, size, half_extent=he, target=target, color_by=color_by, wire=False,
                              edges=True, grid=True, labels=False, flat=False, bg=(0.97, 0.97, 0.98),
                              title=f"{labels[1]} · {v}")
            A = np.asarray(ia).astype(np.int16)
            Bm = np.asarray(ib).astype(np.int16)
            diff = np.abs(A - Bm).sum(-1) > 40
            gray = (np.asarray(ib).mean(-1, keepdims=True) * 0.5 + 127).astype(np.uint8).repeat(3, -1)
            gray[diff] = np.array([230, 20, 160], np.uint8)
            idf = Image.fromarray(gray)
            ImageDraw.Draw(idf).text((4, 2), f"diff · {v} ({diff.mean() * 100:.1f}% px)", fill=(0, 0, 0),
                                     font=_font(max(11, size // 40)))
            rows.append((ia, ib, idf))
    finally:
        sa_scene.release()
        sb_scene.release()
    sheet = Image.new("RGB", (3 * size, len(rows) * size), (255, 255, 255))
    for j, r in enumerate(rows):
        for i, t in enumerate(r):
            sheet.paste(t, (i * size, j * size))
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
    return sheet


def plot_section(obj, path=None, *, z: float | None = None, x: float | None = None, y: float | None = None,
                 plane=None, size: int = 512, title: str | None = None):
    """Filled planar cross-section with a metric grid; Group parts get distinct colors.
    z= (axes x, y), x= (axes y, z), y= (axes x, z), or plane=(point, normal) (v axis as close to +Z as possible)."""
    from .probe import section
    kw = dict(z=z, x=x, y=y, plane=plane)
    items = obj.leaves() if isinstance(obj, Group) else [(getattr(obj, "name", None) or "part", obj)]
    secs = []
    frame = ""
    for nm, o in items:
        if not isinstance(o, Solid):
            continue
        polys, frame = section(o, return_frame=True, **kw)
        if polys:
            secs.append((nm, polys))
    img = Image.new("RGB", (size, size), (250, 250, 252))
    dr = ImageDraw.Draw(img)
    f = _font(12)
    if not secs:
        dr.text((10, 10), "empty section", fill=(200, 0, 0), font=f)
    else:
        allp = np.vstack([np.vstack(p) for _, p in secs])
        lo, hi = allp.min(0), allp.max(0)
        c = (lo + hi) / 2
        he = max((hi - lo).max() / 2 * 1.15, 1e-6)
        s = size / (2 * he)

        def tp(p):
            return [((px - c[0] + he) * s, (he - (py - c[1])) * s) for px, py in p]

        step = nice_step(2 * he, 8)
        for gx in np.arange(math.floor((c[0] - he) / step), math.ceil((c[0] + he) / step) + 1) * step:
            px = (gx - c[0] + he) * s
            dr.line([(px, 0), (px, size)], fill=(225, 228, 235))
            dr.text((px + 2, size - 14), str(fmt(gx, 3)), fill=(120, 120, 140), font=f)
        for gy in np.arange(math.floor((c[1] - he) / step), math.ceil((c[1] + he) / step) + 1) * step:
            py = (he - (gy - c[1])) * s
            dr.line([(0, py), (size, py)], fill=(225, 228, 235))
            dr.text((2, py - 14), str(fmt(gy, 3)), fill=(120, 120, 140), font=f)
        for i, (nm, polys) in enumerate(secs):
            col = tuple(int(255 * v) for v in (id_color(i) if len(secs) > 1 else (0.47, 0.63, 0.86)))
            # draw outers then holes
            for p in sorted(polys, key=lambda q: -abs(0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1)
                                                                     - np.roll(q[:, 0], -1) * q[:, 1]))):
                a = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
                dr.polygon(tp(p), fill=col if a > 0 else (250, 250, 252), outline=(20, 40, 90))
        if len(secs) > 1:
            for i, (nm, _) in enumerate(secs[:30]):
                col = tuple(int(255 * v) for v in id_color(i))
                dr.rectangle([size - 150, 20 + i * 14, size - 140, 30 + i * 14], fill=col)
                dr.text((size - 136, 18 + i * 14), nm[:20], fill=(20, 20, 20), font=f)
        dr.text((4, 2), (title or "section") + f"  grid {fmt(step, 3)} m  axes {frame}", fill=(0, 0, 0), font=f)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
    return img
