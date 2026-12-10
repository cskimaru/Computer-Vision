"""The full single-view metrology pipeline for one annotated photo.

Annotation file (JSON), one per photo, made with experiments/single_view_metrology/annotate.py:

{
  "image": "hallway_01.jpg",
  "unit": "cm",
  "reference": {"name": "door", "base": [x, y], "top": [x, y], "height": 203.0},
  "targets": [
    {"name": "chair", "base": [x, y], "top": [x, y], "true_height": 88.0}
  ],
  "lines": {                     # optional: hand-drawn edges for the manual mode
    "vertical": [[[x1, y1], [x2, y2]], ...],
    "ground_1": [...],
    "ground_2": [...]
  }
}

Which steps are automatic: the vanishing points and the horizon (mode "auto").
Which steps are manual: the base and top clicks of the reference and target objects.
"""
import json
import pathlib

import numpy as np

from . import metrology as mt
from . import vp_detect as vd


def load_annotation(path):
    path = pathlib.Path(path)
    ann = json.loads(path.read_text(encoding="utf-8"))
    ann["_dir"] = str(path.parent)
    return ann


def vanishing_geometry(image, ann, mode="auto", **kwargs):
    """Vanishing geometry from automatic line detection or from the hand-drawn lines."""
    if mode == "auto":
        return vd.detect_vanishing_geometry(image, **kwargs)
    if mode == "manual":
        lines = ann.get("lines")
        if not lines:
            raise ValueError("Manual mode needs 'lines' in the annotation file.")
        return vd.geometry_from_manual_lines(lines["vertical"], lines["ground_1"], lines["ground_2"])
    raise ValueError(f"unknown mode {mode!r}")


def measure_all(geom, reference, targets, snap=True):
    """Heights of all targets, given the vanishing geometry and one reference object."""
    v, l = geom.vz, geom.horizon
    ref_top = mt.snap_to_vertical(reference["base"], reference["top"], v) if snap else reference["top"]
    alpha = mt.calibrate_alpha(reference["base"], ref_top, reference["height"], v, l)
    out = []
    for t in targets:
        z = mt.measure_height(t["base"], t["top"], v, l, alpha, snap=snap)
        z_cr = mt.measure_height_cross_ratio(reference["base"], reference["top"], reference["height"],
                                             t["base"], t["top"], v, l, snap=snap)
        row = {"name": t["name"], "base": list(map(float, t["base"])), "top": list(map(float, t["top"])),
               "height": float(z), "height_cross_ratio": float(z_cr)}
        if t.get("true_height"):
            row["true_height"] = float(t["true_height"])
            row["error"] = float(z - t["true_height"])
            row["rel_error_pct"] = float(100 * (z - t["true_height"]) / t["true_height"])
        out.append(row)
    cam_h = mt.camera_height(alpha, v, l, reference["base"]) if abs(np.asarray(v)[2]) > 1e-12 else None
    return out, alpha, cam_h


def leave_one_out(geom, objects, snap=True):
    """Use each measured object in turn as the reference and measure all the others.

    With k measured objects in a photo this gives k*(k-1) measurements instead of k-1,
    which makes the error statistics from a small dataset much more reliable.
    """
    rows = []
    for i, ref in enumerate(objects):
        reference = {"base": ref["base"], "top": ref["top"], "height": ref["true_height"]}
        others = [o for j, o in enumerate(objects) if j != i]
        res, _, _ = measure_all(geom, reference, others, snap=snap)
        for r in res:
            r["reference"] = ref["name"]
        rows.extend(res)
    return rows
