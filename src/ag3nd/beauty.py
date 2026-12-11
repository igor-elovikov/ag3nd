"""Beauty renders through Blender (if installed): physically based materials, gloss, metal, glass, vertex colours,
soft shadows — what the asset looks like in an engine, for critique sheets and presentation.

    beauty(model, "build/x/beauty.png")                          # 3/4 hero, 768 px, Cycles on the GPU
    beauty(model, "work/b.png", views=["az35el18", "az-140el25"], size=640, samples=48)

The fast OpenGL preview (render()) stays the tool for iteration; beauty() costs seconds per view.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ._util import GeomError

_SCRIPT = r'''
import bpy, json, math, sys, mathutils
args = json.loads(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args["glb"])
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
# vertex colours: glTF COLOR_0 multiplies the base colour — make sure every material uses it
for o in objs:
    if not o.data.color_attributes:
        continue
    name = o.data.color_attributes[0].name
    for slot in o.material_slots:
        m = slot.material
        if m is None or not m.use_nodes:
            continue
        m = m.copy()              # materials are shared between objects: wire vertex colours on a private copy,
        slot.material = m         # otherwise unpainted objects using the same material would render black
        nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or bsdf.inputs["Base Color"].is_linked:
            continue
        ca = nt.nodes.new("ShaderNodeVertexColor"); ca.layer_name = name
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        mix.inputs[6].default_value = bsdf.inputs["Base Color"].default_value
        nt.links.new(ca.outputs["Color"], mix.inputs[7])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
# bounds (world)
lo = mathutils.Vector((1e9, 1e9, 1e9)); hi = -lo
for o in objs:
    for c in o.bound_box:
        w = o.matrix_world @ mathutils.Vector(c)
        lo = mathutils.Vector(map(min, lo, w)); hi = mathutils.Vector(map(max, hi, w))
center = (lo + hi) / 2; radius = max((hi - lo).length / 2, 1e-3)
if args.get("focus") is not None:
    center = mathutils.Vector(args["focus"])
if args.get("radius") is not None:
    radius = float(args["radius"])
sc = bpy.context.scene
sc.render.engine = "CYCLES"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev; prefs.get_devices()
            for d in prefs.devices: d.use = True
            sc.cycles.device = "GPU"; break
        except Exception:
            pass
except Exception:
    pass
sc.cycles.samples = args["samples"]; sc.cycles.use_denoising = True
sc.render.resolution_x = sc.render.resolution_y = args["size"]
pc = args.get("camera")
if pc:
    sc.render.resolution_x, sc.render.resolution_y = pc["res"]
sc.render.film_transparent = False
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]
sky = world.node_tree.nodes.new("ShaderNodeTexSky")
try:
    sky.sky_type = "HOSEK_WILKIE"
except Exception:
    pass
sd = mathutils.Vector(args.get("sun_dir") or (-0.5, -0.6, 0.62)).normalized()
sky.sun_direction = sd
world.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"]); bg.inputs["Strength"].default_value = args.get("sky", 0.35)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = args.get("sun", 3.2); sun.data.angle = math.radians(4)
sun.rotation_euler = mathutils.Vector((0, 0, -1)).rotation_difference(-sd).to_euler()
sc.view_settings.exposure = args.get("exposure", 0.0)
# ground (skipped when asked, or when any view looks up from below the object)
if args["ground"]:
    ground_z = lo.z
    bpy.ops.mesh.primitive_plane_add(size=max((hi - lo).length, radius) * 20, location=(center.x, center.y, ground_z))
    gm = bpy.data.materials.new("ground"); gm.use_nodes = True
    gb = gm.node_tree.nodes["Principled BSDF"]; gb.inputs["Base Color"].default_value = tuple(args.get("ground_color") or (0.42, 0.42, 0.43)) + (1,); gb.inputs["Roughness"].default_value = 0.85
    bpy.context.object.data.materials.append(gm)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens_unit = "FOV"
if pc:                                   # a solved photo camera: exact pose, focal length and principal point
    cam.data.lens_unit = "MILLIMETERS"
    cam.data.sensor_fit = pc["fit"]
    cam.data.sensor_width = cam.data.sensor_height = 36.0
    cam.data.lens = pc["lens"]
    cam.data.shift_x, cam.data.shift_y = pc["shift"]
    cam.data.clip_start, cam.data.clip_end = pc["clip"]
    cam.matrix_world = mathutils.Matrix(pc["matrix"])
    sc.render.filepath = args["out"][0]
    bpy.ops.render.render(write_still=True)
for i, v in enumerate([] if pc else args["views"]):
    az, el, fov = math.radians(v.get("azimuth", 0)), math.radians(v.get("elevation", 0)), math.radians(v.get("fov") or 30)
    d = mathutils.Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    dist = radius / math.tan(fov / 2) * 1.08
    cam.data.angle = fov
    cam.data.clip_start = max(dist * 1e-3, 1e-6)      # scale with the object: Blender's 0.1 m default clips an earbud
    cam.data.clip_end = dist * 10 + radius * 50
    cam.location = center + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = args["out"][i]
    bpy.ops.render.render(write_still=True)
'''


def _blender_camera(cam, obj, size: int) -> dict:
    """Blender camera settings reproducing a pinhole Camera (pose, f, principal point) at longer side = size."""
    k = size / max(cam.width, cam.height)
    W, H = int(round(cam.width * k)), int(round(cam.height * k))
    big = max(cam.width, cam.height)
    M = np.eye(4)
    M[:3, :3] = np.column_stack([cam.R[0], -cam.R[1], -cam.R[2]])      # Blender camera: x right, y up, looks down -z
    M[:3, 3] = cam.position
    lo, hi = np.asarray(obj.bbox.min, float), np.asarray(obj.bbox.max, float)
    far = float(np.linalg.norm(cam.position - (lo + hi) / 2) + np.linalg.norm(hi - lo)) * 2 + 1.0
    return {"res": [W, H], "fit": "HORIZONTAL" if cam.width >= cam.height else "VERTICAL",
            "lens": float(cam.f * 36.0 / big), "shift": [float((cam.width / 2 - cam.cx) / big),
                                                        float((cam.cy - cam.height / 2) / big)],
            "clip": [far * 1e-5, far], "matrix": M.tolist()}


def _named_view(v: str) -> dict:
    """'az35el18[fov30]' or a render() preset name (front, iso, persp_back, top, ...) -> {azimuth, elevation, fov}."""
    import re
    from .render import _VIEWS
    m = re.fullmatch(r"az(-?[\d.]+)el(-?[\d.]+)(?:fov([\d.]+))?", v.replace(" ", ""))
    if m:
        return {"azimuth": float(m.group(1)), "elevation": float(m.group(2)), "fov": float(m.group(3) or 30)}
    if v in _VIEWS:
        d = np.asarray(_VIEWS[v][0], float)
        d /= np.linalg.norm(d)
        el = float(np.degrees(np.arcsin(np.clip(d[2], -1, 1))))
        az = float(np.degrees(np.arctan2(d[0], -d[1]))) if abs(d[2]) < 0.999 else 0.0
        return {"azimuth": az, "elevation": max(min(el, 89.5), -89.5), "fov": 30.0}
    raise GeomError(f"beauty view {v!r}", f"use 'az35el18' / 'az35el18fov30', a preset ({', '.join(_VIEWS)}) or "
                    "{azimuth, elevation, fov}")


def _blender() -> str | None:
    return shutil.which("blender")


def beauty(obj, path, *, views=("az35el18",), size: int = 768, samples: int = 48, timeout: int = 600,
           ground: bool | None = None, camera=None, photo=None, focus=None, radius: float | None = None,
           sky: float = 0.35, sun: float = 3.2, sun_dir=None, exposure: float = 0.0, ground_color=None):
    """Path-traced render(s) of obj (Solid/Mesh/Group) via headless Blender Cycles: real gloss/metal/glass, vertex
    colours (tint), soft sun + sky shadows on a grey ground. views: 'az35el18[fov30]' strings, render() preset names
    (front, right, iso, persp_back, ...) or view dicts (negative elevation = from below). Works at any scale (the
    camera clip range follows the object). ground=None: a ground plane unless a view looks up from below; True/False
    forces it. Several views are tiled side by side into `path`.
    focus=(x, y, z) / radius= (m): frame a region instead of the whole object (close-ups of big assets).
    Lighting: sky= (sky strength, 0.35), sun= (sun energy, 3.2), sun_dir=(x, y, z) towards the sun (default: a key light
    45 deg left of the first view / the camera and 40 deg up, so the side you look at is lit), exposure= (stops),
    ground_color= (linear rgb; a light pavement ~(0.6, 0.58, 0.55) bounces light into soffits like a sunny photo).
    camera=: a Camera (solve_camera) — one render through the photo's own camera at its aspect (longer side = size);
    photo= puts the photo next to it. Returns the output path. Needs Blender."""
    from PIL import Image
    from .export import export_glb
    from .render import _parse_view
    exe = _blender()
    if exe is None:
        raise GeomError("beauty() needs Blender on PATH", "use render() for previews")
    vs = []
    for v in ([] if camera is not None else [views] if isinstance(views, (str, dict)) else list(views)):
        if isinstance(v, str):
            v = _named_view(v)
        vs.append(v)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        glb = Path(td) / "m.glb"
        export_glb(obj, glb)
        outs = [str(Path(td) / f"v{i}.png") for i in range(max(len(vs), 1 if camera is not None else 0))]
        if camera is not None:
            lo = np.asarray(obj.bbox.min, float)
            use_ground = ground if ground is not None else bool(camera.position[2] > lo[2])
        else:
            use_ground = ground if ground is not None else all(v.get("elevation", 0) >= 0 for v in vs)
        args = {"glb": str(glb), "views": vs, "size": int(size), "samples": int(samples), "out": outs,
                "ground": bool(use_ground), "focus": None if focus is None else [float(x) for x in focus],
                "radius": radius, "sky": float(sky), "sun": float(sun), "exposure": float(exposure),
                "sun_dir": None if sun_dir is None else [float(x) for x in sun_dir],
                "ground_color": None if ground_color is None else [float(x) for x in ground_color][:3]}
        if camera is not None:
            args["camera"] = _blender_camera(camera, obj, size)
        if sun_dir is None:
            if camera is not None:
                c = (np.asarray(obj.bbox.min, float) + np.asarray(obj.bbox.max, float)) / 2
                dx, dy = (camera.position - c)[:2]
                az = float(np.degrees(np.arctan2(dx, -dy)))
            else:
                az = float(vs[0].get("azimuth", 0)) if vs else 35.0
            a = np.radians(az - 45.0)
            el = np.radians(40.0)
            args["sun_dir"] = [float(np.sin(a) * np.cos(el)), float(-np.cos(a) * np.cos(el)), float(np.sin(el))]
        script = Path(td) / "beauty.py"
        script.write_text(_SCRIPT)
        r = subprocess.run([exe, "-b", "--factory-startup", "-noaudio", "--python", str(script), "--", json.dumps(args)],
                           capture_output=True, text=True, timeout=timeout)
        ims = [Image.open(o).convert("RGB") for o in outs if Path(o).exists()]
        if len(ims) != len(outs):
            tail = (r.stderr or r.stdout or "")[-800:]
            raise GeomError(f"beauty(): Blender failed ({len(ims)}/{len(outs)} views rendered): {tail}")
        if photo is not None:
            ims = [Image.open(photo).convert("RGB").resize(ims[0].size, Image.LANCZOS)] + ims
        w, h = ims[0].size
        sheet = Image.new("RGB", (w * len(ims) + 6 * (len(ims) - 1), h), (255, 255, 255))
        for i, im in enumerate(ims):
            sheet.paste(im, (i * (w + 6), 0))
        sheet.save(path)
    return path
