# Guide: modelling from images (photos, drawings, sketches, concept art)

Numbers beat looking. Every good result in the evaluations came from measuring masks and pixels, solving cameras
and checking overlays — not from eyeballing a thumbnail.

## 1. Inventory before modelling
- For each image: what it shows (view, crop, clutter), what is hidden, what scale cue exists (ruler, door ~2 m,
  key pitch 19 mm, wheel size, a known product dimension).
- Write the STRUCTURE list: count every repeated element (spokes, windows, bars, gores, battens, teeth) and note
  which part passes in front of which. Read crops at 2-4x with `ref_grid(img, out, crop=..., zoom=3)`.
- Multi-photo sets: decide which photo shows which side; the same width must measure the same in every view.

## 2. Cameras (photos with perspective)
- Pixel ratios in a perspective photo are NOT proportions (a close, pitched camera made a chair 20% too tall).
- Pick 6-15 points you can identify on both photo and model (corners, joints, wheel centres, feet, finials);
  `cam = solve_camera(px, pts3d, (W, H))`. Unknown dimensions: give a function of params and solve both
  (`solve_camera(px, lambda d: pts(d), size, params0=d0)` -> (cam, d)). rms < 3 px is good; check `cam.residuals`.
- Cropped photos have off-centre principal points: `fit_principal=True` with 8+ well-spread points.
- Near-coplanar points (one façade, a flat pistol, a basket face) leave focal length and distance ambiguous: fix
  `f` (EXIF, or a typical lens) or pass `init=`, and reject solves with the camera below ground, f -> infinity or
  absurd dimensions even when rms looks fine. A low rms does not prove the depth.
- Parallax pairs fix depth: the same feature on the near and the far side (both arch apexes, front and back rim)
  as one shared unknown moved a tower camera by 40 m and its arch by 3 m.
- Round parts are strong features: pass their edge pixels with the model curve, `solve_camera(...,
  curves=[(rim_px, rim_polyline)])` — rims, labels and wheels pin the camera better than clicked points on rounded
  silhouettes. Several photos of one object: `solve_cameras(views, params0=)` shares the unknown dimensions.
- Read `cam.info["warnings"]` (focal/distance uncertainty, fov at its limit, camera below the model).
- Verify with `render_camera(model, cam, "agent-work/cmp.png", photo=img)` — photo | render | overlay.
- `fit_view(model, img)` (az/el/fov search) is a quick start when you have no points; its look-at camera cannot
  match cropped photos exactly.

## 3. Measuring
- `scan_line(img, row=)` / `edge_profile(img, rows=)`: subpixel edges, stroke centres, widths along the height.
- Planes seen at an angle (façades, panels, a chair back): `rectify_plane(img, quad=[BL, BR, TR, TL], size_m=)` gives
  a metric front-on image; trace or grid it directly.
- Turned/revolved objects: `image_profile(img, height=, smooth=2)` on a side view; for perspective photos use the
  silhouette edges at the ellipse SIDES (rim fronts sit lower by r*sin(elevation)).
- Masks: exclude rulers, stands, hands, labels and shadows (`exclude=[rects/polygons]`, `include=`, `key=`), use
  `close_gaps` for sketches, `fill_holes=False` for frames; or build your own bool mask and pass `ref_mask=`.
- Check every reference mask with a zoomed EDGE overlay on the photo before trusting IoU: shadows on the backdrop,
  highlights and clutter enter masks silently, and IoU then rewards fitting the shadow (a grip modelled 1-2 cm too
  fat for two rounds). Cluttered backgrounds: hand-trace polygons/ellipses and pass `ref_mask=`.

## 4. Build and compare
- Blockout from the measurements, then `match_view(model, img, camera=cam, out=...)`: outline IoU and holes IoU,
  aspect and width errors per height band. Fix the biggest overlay mismatch, re-run. Photos 0.85+ outline (0.90+
  with an exact camera), clean drawings 0.95+. Open structures: report holes IoU too (biased low for lattice finer
  than a pixel: the photo blends it into a solid tone — judge density per height band visually).
- Detail never changes IoU much — once the outline is right, judge detail visually against the photo side by side.

## 5. Drawings and schematics
- Read dimensions; check every given number against pixels (`scan_line` stroke centres); turn every dimension into an
  `expect`/`check` on the card. Write down which dimensions were ambiguous and how you resolved them.

## 6. Sketches and concept art
- Guidance, not specification: keep proportions, part layout and shape language; invent thickness, hidden sides and
  construction sensibly. A lower IoU is expected where you deviate on purpose — say how much and why.

## 7. Report
- IoU per image for every version (first vs final), what you measured vs inferred vs invented, and the overlays.
