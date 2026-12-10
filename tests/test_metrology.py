"""Checks for the single-view metrology pipeline, on a synthetic scene with a known answer."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from cvgeom import metrology as mt     # noqa: E402
from cvgeom import svm                 # noqa: E402
from cvgeom import synthetic as sy     # noqa: E402
from cvgeom import vp_detect as vd     # noqa: E402


@pytest.fixture(scope="module")
def scene_gt():
    scene = sy.default_scene()
    return scene, sy.ground_truth(scene)


def test_exact_geometry_gives_exact_heights(scene_gt):
    _, gt = scene_gt
    v, l = gt["vp_z"], gt["horizon"]
    ref = gt["objects"]["door_frame"]
    alpha = mt.calibrate_alpha(ref["base"], ref["top"], ref["height"], v, l)
    for o in gt["objects"].values():
        assert mt.measure_height(o["base"], o["top"], v, l, alpha) == pytest.approx(o["height"], rel=1e-9)


def test_cross_ratio_construction_matches_closed_form(scene_gt):
    _, gt = scene_gt
    v, l = gt["vp_z"], gt["horizon"]
    ref = gt["objects"]["door_frame"]
    for o in gt["objects"].values():
        z = mt.measure_height_cross_ratio(ref["base"], ref["top"], ref["height"], o["base"], o["top"], v, l)
        assert z == pytest.approx(o["height"], rel=1e-9)


def test_scale_of_v_and_l_does_not_matter(scene_gt):
    _, gt = scene_gt
    v, l = np.array(gt["vp_z"]), np.array(gt["horizon"])
    ref, o = gt["objects"]["door_frame"], gt["objects"]["cabinet"]
    a1 = mt.calibrate_alpha(ref["base"], ref["top"], 200, v, l)
    a2 = mt.calibrate_alpha(ref["base"], ref["top"], 200, -7 * v, 0.01 * l)
    z1 = mt.measure_height(o["base"], o["top"], v, l, a1)
    z2 = mt.measure_height(o["base"], o["top"], -7 * v, 0.01 * l, a2)
    assert z1 == pytest.approx(z2)


def test_camera_height_is_recovered(scene_gt):
    scene, gt = scene_gt
    ref = gt["objects"]["door_frame"]
    alpha = mt.calibrate_alpha(ref["base"], ref["top"], ref["height"], gt["vp_z"], gt["horizon"])
    h = mt.camera_height(alpha, gt["vp_z"], gt["horizon"], gt["objects"]["box_small"]["base"])
    assert h == pytest.approx(scene.camera.C[2])


def test_snap_moves_top_onto_vertical(scene_gt):
    _, gt = scene_gt
    o = gt["objects"]["chair_like"]
    top_off = np.array(o["top"]) + [6.0, 0.0]          # a sloppy click 6 px to the side
    snapped = mt.snap_to_vertical(o["base"], top_off, gt["vp_z"])
    line = np.cross(mt.to_h(o["base"]), mt.to_h(gt["vp_z"]))
    assert abs(line @ snapped) / np.linalg.norm(line[:2]) < 1e-6


def test_ransac_vp_on_exact_lines_at_infinity():
    # three horizontal segments are parallel in the image: their VP is at infinity
    segs = np.array([[0, 10, 100, 10], [0, 50, 80, 50], [20, 90, 200, 90]], float)
    v, inl = vd.ransac_vp(segs, iters=50)
    assert inl.all()
    assert abs(v[2]) < 1e-6 and abs(v[1]) < 1e-6


def test_automatic_pipeline_on_rendered_image(scene_gt):
    scene, gt = scene_gt
    img, _ = sy.render(scene)
    geom = vd.detect_vanishing_geometry(img)
    assert vd.vp_angle_error_deg(geom.vz, gt["vp_z"], scene.camera.K) < 1.0
    assert vd.horizon_error_px(geom.horizon, gt["horizon"], img.shape[1], img.shape[0]) < 5.0
    ref = {"base": gt["objects"]["door_frame"]["base"], "top": gt["objects"]["door_frame"]["top"],
           "height": 200.0}
    targets = [{"name": n, "base": o["base"], "top": o["top"], "true_height": o["height"]}
               for n, o in gt["objects"].items() if n != "door_frame"]
    rows, _, _ = svm.measure_all(geom, ref, targets)
    assert max(abs(r["rel_error_pct"]) for r in rows) < 2.0
