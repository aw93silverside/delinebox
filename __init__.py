"""Dieline Box Projector — ComfyUI custom node package.

Projects a parametric carton (W/H/D + camera) into per-face 2D quads and
optionally warp-composites flat dieline panels into a box mockup.
"""
from .dieline_box_projector import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
