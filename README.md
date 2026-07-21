# Dieline Box Projector — ComfyUI custom node

Builds perspective-correct **box mockups from flat dieline panels** with zero
3D dependencies. Give it a carton's dimensions (`W/H/D`, read off the print
spec) and a camera angle; it computes where each visible face lands in the
frame (pinhole projection) and warp-composites your flat panel artwork onto
those quads. The artwork survives as **real pixels** — nothing is regenerated
— which is the whole point for brand packaging (exact wordmarks, legal copy,
PMS colors).

Designed as the geometry stage of a packaging-imagery pipeline:

    panels (RGBA) ──► Dieline Box Projector ──► AI relight / background
                                              ──► re-composite front art
                                              ──► final imagery

## Install

1. Copy this folder to `ComfyUI/custom_nodes/dieline_box/`
2. `pip install -r requirements.txt` (numpy, opencv-python-headless, Pillow —
   torch comes with ComfyUI)
3. Restart ComfyUI. The node appears as **Dieline Box Projector** under
   `Silverside/packaging`.

## Inputs

| Input | Type | Meaning |
|---|---|---|
| `width, height, depth` | FLOAT | Carton dimensions in mm (e.g. 52 / 120 / 22). Units only matter relative to `distance`. |
| `yaw` | FLOAT ° | Rotation about the vertical axis. 0 = dead-on front; ~25–35 = classic 3/4 view. |
| `pitch` | FLOAT ° | Camera elevation. ~10–20 shows the top face. |
| `fov` | FLOAT ° | Lens field of view. 30–35 ≈ product-photo tele look; higher = wider/more dramatic perspective. |
| `distance` | FLOAT | Camera distance, same units as dimensions. |
| `canvas_size` | INT | Output resolution (square). |
| `do_composite` | BOOL | ON: warp+composite the supplied panels internally (needs cv2). OFF: wireframe preview only. |
| `front_panel / side_panel / top_panel` | IMAGE (optional) | Flat panel artwork, sliced from the dieline raster. |
| `background` | IMAGE (optional) | Composited behind the box; else black. |

## Outputs

| Output | Type | Meaning |
|---|---|---|
| `preview` | IMAGE | The composited box (or wireframe if not compositing). |
| `front_quad / side_quad / top_quad` | MASK | Filled quad of each visible face — usable as inpaint/attention masks or to drive external warp nodes. Empty (all-zero) if that face is hidden. |
| `quads_json` | STRING | Authoritative per-face corner coords `{face: [[u,v] x4, TL,TR,BR,BL order]}` plus `which_side` (+X or -X). Feed to external warpers or your own tooling. |

## Behavior notes

- **Side auto-selection:** whichever of the two side faces (+X/-X) faces the
  camera is used; the other is culled. `quads_json.which_side` tells you which,
  so you can feed the correct side artwork (left vs right panel differ on real
  packaging — swap the `side_panel` input accordingly).
- **Seams are exact:** adjacent faces share projected corners to sub-pixel,
  so panels tile with no gaps.
- **Edge-on faces cull:** at `yaw=0` the sides disappear (mask empty,
  JSON `null`) rather than rendering degenerate slivers.
- **Mirrored/rotated panel?** Flip that face's corner list in `_face_defs`
  in `dieline_box_projector.py` rather than rotating your source art.
- **Finishes bake flat.** Spot gloss / emboss have no light behavior here —
  that requires the CGI path (Blender). This node trades that for zero 3D deps.

## Typical graph

`LoadImage` (panels) → **Dieline Box Projector** (`do_composite=ON`) →
relight model of choice (e.g. Qwen-Image-Edit + relight LoRA) for background,
shadow and mood → composite the crisp front-panel artwork back over the result
(e.g. ImageCompositeMasked with `front_quad`) → save. The re-composite step is
what guarantees logo/legal-copy fidelity — don't skip it.

An example workflow JSON is included: `example_workflow.json` (projector +
preview only; wire your own relight stage after it).
