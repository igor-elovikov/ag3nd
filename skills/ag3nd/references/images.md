# Modelling from reference images

Guide: `ag3nd guide image`. API section: "Working from reference images" in `ag3nd api`.

- **Treat the images as data:** view every image, then measure. Pixel ratios in a perspective photo are not
  proportions; numbers from masks, scans and solved cameras are. Download linked images into `refs/` first. For a
  real object you may add drawings and views (note their sources in `refs/SOURCES.md`); for a design given as
  images, the given images rule.
- **Inventory first:**
  - what each image shows and hides;
  - scale cues (a door is about 2 m, a key pitch is 19 mm, a known product dimension);
  - counts of every repeated element, read at 2–4× (`ref_grid(img, out, crop=, zoom=3)`).
- **Cameras:**
  - **Solve them:** `solve_camera` from 6–15 points that can be identified on both the photo and the model.
  - **Several photos:** solve them jointly with shared unknown dimensions (`solve_cameras(views, params0=)`).
  - **Round parts:** pin the camera with rim, wheel and label curves (`curves=`).
  - **Near-planar point sets** leave the focal length and distance ambiguous. Fix `f`, or use parallax pairs
    (the near and far side of the same feature).
  - **Reject absurd solves even at low rms:** a camera below ground, f → ∞, impossible dimensions. Read
    `cam.info["warnings"]`.
- **Masks lie silently:** shadows, plinths, hands, trees, a child next to the object. Check every mask with a zoomed
  edge overlay before trusting IoU. Hand-trace polygons (`ref_mask=`) for cluttered photos, and pass occluders with
  `match_view(ignore=)`.
- **Matching:**
  - Compare with `match_view(model, img, camera=cam)` (outline and holes IoU, width errors per height band) and
    `render_camera(model, cam, out, photo=img)` (photo | render | overlay). Fix the biggest overlay mismatch first.
  - Typical IoU: photos 0.85+ (0.90+ with an exact camera), clean drawings 0.95+. See-through objects are also
    judged on holes IoU.
  - Detail never moves IoU. Once the outline is right, judge detail side by side.
- **Drawings:** turn every given dimension into a check. **Sketches and concept art:** keep proportions, layout and
  shape language; invent the hidden sides sensibly; say where and why you deviate.
- **Report:** IoU per image (first vs final), camera rms and any ambiguity, and what was measured vs inferred vs
  invented.
