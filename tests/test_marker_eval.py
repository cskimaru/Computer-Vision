"""Checks for the marker reprojection error (cvgeom/marker_eval.py)."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from cvgeom import doc_synthetic as ds   # noqa: E402
from cvgeom import homography as hm      # noqa: E402
from cvgeom import marker_eval as me     # noqa: E402


def _markers_through(H):
    return {i: hm.apply(H, c) for i, c in ds.marker_corners_mm().items()}


def test_exact_corners_give_zero_error():
    pytest.importorskip("cv2")
    K, R, C = ds.camera_for_angle(40, yaw_deg=15, roll_deg=5)
    H = ds.page_homography(K, R, C)
    r = me.evaluate_photo(hm.apply(H, ds.page_corners_mm()), _markers_through(H))
    assert r["n_points"] == 32
    assert r["max_err_mm"] < 1e-6
    assert r["dlt_vs_opencv_mm"] < 1e-3


def test_error_formula_by_hand():
    # H = identity scaled 2 px per mm; one corner clicked 2 px (= 1 mm) too far right
    H = np.diag([2.0, 2.0, 1.0])
    corners = hm.apply(H, ds.page_corners_mm())
    markers = _markers_through(H)
    H_est = me.homography_from_corners(corners)
    e, _ = me.marker_errors_mm(H_est, markers)
    assert np.allclose(e, 0, atol=1e-9)
    shifted = corners.copy()
    shifted[1, 0] += 2.0
    e, _ = me.marker_errors_mm(me.homography_from_corners(shifted), markers)
    assert 0 < e.max() < 1.0 + 1e-9         # no point moves more than the corner itself


def test_turned_page_is_relabelled_from_marker_0():
    K, R, C = ds.camera_for_angle(20)
    H = ds.page_homography(K, R, C)
    corners = hm.apply(H, ds.page_corners_mm())
    markers = _markers_through(H)
    turned = np.roll(corners, 1, axis=0)           # labels start at the wrong corner
    fixed, shift = me.orient_corners(turned, markers)
    assert np.allclose(fixed, corners) and shift == 1


def test_synthetic_photo_end_to_end():
    pytest.importorskip("cv2")
    from cvgeom import document as dc
    img, H, _ = ds.render_photo(30, 10, 5, seed=3)
    markers = me.detect_markers_by_id(img)
    assert len(markers) == 8
    r = me.evaluate_photo(dc.detect_corners(img), markers)
    assert r["mean_err_mm"] < 0.6
