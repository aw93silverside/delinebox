"""
dieline_box_projector.py  ·  ComfyUI custom node
---------------------------------------------------------------------------
Constructs a carton "model" from three numbers (W, H, D) + a camera angle and
projects its visible faces into 2D destination quads — the piece that no
existing warp node provides. Feed the quad masks into a warp node
(e.g. comfyui_bmad_nodes RemapToQuadrilateral) to place each pre-separated
panel image, OR let this node do the warp + composite itself (do_composite).

No mesh, no Blender. The projection math is a plain pinhole camera; visible
faces are chosen by normal·view sign so the back face is culled automatically.
Adjacent faces share projected corners exactly, so panels tile seamlessly.

Outputs
  preview     IMAGE   composite (if do_composite) else a wireframe of the box
  front_quad  MASK    filled quad of the front face (+Z), empty if hidden
  side_quad   MASK    filled quad of whichever side (+X / -X) is visible
  top_quad    MASK    filled quad of the top face (+Y), empty if hidden
  quads_json  STRING  authoritative corner coords {face: [[u,v]x4 TL,TR,BR,BL]}

Install: drop this file in  ComfyUI/custom_nodes/dieline_box/  (add an empty
__init__.py that does `from .dieline_box_projector import *`), then restart.
Category in the node menu: Silverside/packaging.
---------------------------------------------------------------------------
"""
import json
import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


# ---------------------------------------------------------------------------
# geometry helpers (verified numerically before shipping)
# ---------------------------------------------------------------------------
def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _face_defs(W, H, D):
    """Corners in TL,TR,BR,BL order (as the panel image is read), chosen so no
    face comes out mirrored. Flip a face's list here if art lands rotated."""
    w, h, d = W / 2.0, H / 2.0, D / 2.0
    return {
        "front": dict(n=(0, 0, 1), c=(0, 0, d),
                      q=[(-w, h, d), (w, h, d), (w, -h, d), (-w, -h, d)]),
        "+X":    dict(n=(1, 0, 0), c=(w, 0, 0),
                      q=[(w, h, d), (w, h, -d), (w, -h, -d), (w, -h, d)]),
        "-X":    dict(n=(-1, 0, 0), c=(-w, 0, 0),
                      q=[(-w, h, -d), (-w, h, d), (-w, -h, d), (-w, -h, -d)]),
        "top":   dict(n=(0, 1, 0), c=(0, h, 0),
                      q=[(-w, h, -d), (w, h, -d), (w, h, d), (-w, h, d)]),
    }


def _project(pts3d, R, cam, f, cx, cy):
    out = []
    for p in pts3d:
        pv = R @ np.asarray(p, float) - cam       # camera at `cam`, looks -Z
        depth = -pv[2]
        depth = depth if abs(depth) > 1e-6 else 1e-6
        out.append([cx + f * (pv[0] / depth), cy - f * (pv[1] / depth)])
    return np.asarray(out, dtype=np.float32)       # [4,2] TL,TR,BR,BL


def _visible(nrm, ctr, R, cam):
    return float(np.dot(R @ np.asarray(nrm, float), cam - R @ np.asarray(ctr, float)))


# ---------------------------------------------------------------------------
# tensor <-> numpy
# ---------------------------------------------------------------------------
def _img_to_np(img_tensor):
    arr = (img_tensor[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return arr[..., :3]                            # drop alpha if present


def _np_to_img(arr_float):                         # HxWx3 float 0..1 -> IMAGE
    return torch.from_numpy(arr_float.astype(np.float32))[None, ...]


def _poly_mask(quad, size):                        # -> MASK [1,size,size]
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in quad], fill=255)
    return torch.from_numpy(np.asarray(m, np.float32) / 255.0)[None, ...]


def _empty_mask(size):
    return torch.zeros((1, size, size), dtype=torch.float32)


def _warp_onto(canvas, panel_np, dst_quad):
    h, w = panel_np.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, dst_quad)
    s = canvas.shape[0]
    warped = cv2.warpPerspective(panel_np.astype(np.float32) / 255.0, M, (s, s))
    alpha = cv2.warpPerspective(np.ones((h, w), np.float32), M, (s, s))[..., None]
    return canvas * (1 - alpha) + warped * alpha


# ---------------------------------------------------------------------------
# the node
# ---------------------------------------------------------------------------
class DielineBoxProjector:
    CATEGORY = "Silverside/packaging"
    FUNCTION = "project"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("preview", "front_quad", "side_quad", "top_quad", "quads_json")

    @classmethod
    def INPUT_TYPES(cls):
        f = lambda d, lo, hi, st=0.5: ("FLOAT", {"default": d, "min": lo, "max": hi, "step": st})
        return {
            "required": {
                "width":  f(52.0, 1.0, 2000.0),
                "height": f(120.0, 1.0, 2000.0),
                "depth":  f(22.0, 1.0, 2000.0),
                "yaw":    f(28.0, -180.0, 180.0),      # turn about vertical
                "pitch":  f(18.0, -89.0, 89.0),        # camera elevation
                "fov":    f(32.0, 5.0, 120.0),         # degrees
                "distance": f(400.0, 10.0, 10000.0, 1.0),
                "canvas_size": ("INT", {"default": 1024, "min": 128, "max": 4096, "step": 8}),
                "do_composite": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "front_panel": ("IMAGE",),
                "side_panel":  ("IMAGE",),
                "top_panel":   ("IMAGE",),
                "background":  ("IMAGE",),
            },
        }

    def project(self, width, height, depth, yaw, pitch, fov, distance, canvas_size,
                do_composite, front_panel=None, side_panel=None, top_panel=None,
                background=None):
        S = int(canvas_size)
        R = _rot_x(np.radians(pitch)) @ _rot_y(np.radians(yaw))
        cam = np.array([0.0, 0.0, float(distance)])
        f = 0.5 * S / np.tan(0.5 * np.radians(fov))
        cx = cy = S / 2.0
        faces = _face_defs(width, height, depth)

        # front + top: fixed identities. side: whichever of +X / -X is visible.
        vis = {k: _visible(v["n"], v["c"], R, cam) for k, v in faces.items()}
        side_key = "+X" if vis["+X"] >= vis["-X"] else "-X"
        chosen = {"front": "front", "side": side_key, "top": "top"}

        quads, coords = {}, {}
        for role, fk in chosen.items():
            if vis[fk] > 0:
                q = _project(faces[fk]["q"], R, cam, f, cx, cy)
                quads[role] = q
                coords[role] = q.round(1).tolist()
            else:
                quads[role] = None
                coords[role] = None
        coords["which_side"] = side_key

        # masks
        front_m = _poly_mask(quads["front"], S) if quads["front"] is not None else _empty_mask(S)
        side_m  = _poly_mask(quads["side"], S)  if quads["side"]  is not None else _empty_mask(S)
        top_m   = _poly_mask(quads["top"], S)   if quads["top"]   is not None else _empty_mask(S)

        # preview: self-contained composite, or a wireframe if we can't/shouldn't
        panels = {"front": front_panel, "side": side_panel, "top": top_panel}
        can_composite = do_composite and _HAS_CV2 and any(
            panels[r] is not None and quads[r] is not None for r in panels)

        if can_composite:
            if background is not None:
                canvas = _img_to_np(background).astype(np.float32) / 255.0
                canvas = cv2.resize(canvas, (S, S)) if canvas.shape[0] != S else canvas
            else:
                canvas = np.zeros((S, S, 3), np.float32)
            for role in ("top", "side", "front"):          # painter's order
                if panels[role] is not None and quads[role] is not None:
                    canvas = _warp_onto(canvas, _img_to_np(panels[role]), quads[role])
            preview = _np_to_img(canvas)
        else:
            img = Image.new("RGB", (S, S), (18, 18, 20))
            dr = ImageDraw.Draw(img)
            palette = {"front": (230, 70, 90), "side": (90, 150, 230), "top": (120, 210, 160)}
            for role in ("top", "side", "front"):
                if quads[role] is not None:
                    pts = [tuple(p) for p in quads[role]]
                    dr.polygon(pts, outline=palette[role], width=3)
            preview = _np_to_img(np.asarray(img, np.float32) / 255.0)

        return (preview, front_m, side_m, top_m, json.dumps(coords))


NODE_CLASS_MAPPINGS = {"DielineBoxProjector": DielineBoxProjector}
NODE_DISPLAY_NAME_MAPPINGS = {"DielineBoxProjector": "Dieline Box Projector"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
