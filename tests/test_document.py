"""Checks for the homography and document-rectification code."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from cvgeom import doc_synthetic as ds   # noqa: E402
from cvgeom import document as dc        # noqa: E402
from cvgeom import homography as hm      # noqa: E402

RNG = np.random.default_rng(0)


def random_h():
    H = np.eye(3) + RNG.normal(0, 0.2, (3, 3))
    H[2, :2] *= 0.002
    return H / H[2, 2]


def test_dlt_recovers_exact_homography_from_four_points():
    H = random_h()
    src = np.array([[0, 0], [210, 0], [210, 297], [0, 297]], float)
    est = hm.dlt(src, hm.apply(H, src))
    assert np.allclose(est, H, atol=1e-8)


def test_dlt_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    src = RNG.uniform(0, 500, (20, 2))
    dst = hm.apply(random_h(), src) + RNG.normal(0, 0.5, (20, 2))
    ours = hm.dlt(src, dst)
    theirs, _ = cv2.findHomography(src, dst, 0)
    # with noise OpenCV also polishes the DLT answer (Levenberg-Marquardt), so the matrices
    # differ slightly; the fits must be equally good
    e_ours = hm.reprojection_error(ours, src, dst).mean()
    e_cv = hm.reprojection_error(theirs, src, dst).mean()
    assert e_ours == pytest.approx(e_cv, rel=0.05)
    exact = hm.apply(random_h(), src)
    assert np.allclose(hm.dlt(src, exact), cv2.findHomography(src, exact, 0)[0], atol=1e-4)


def test_own_warp_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    img = (RNG.uniform(0, 255, (120, 160, 3))).astype(np.uint8)
    H = np.array([[0.9, 0.1, 5], [-0.05, 1.1, 3], [1e-4, 2e-4, 1]])
    ours = hm.warp(img, H, (150, 110))
    theirs = cv2.warpPerspective(img, H, (150, 110))
    diff = np.abs(ours.astype(int) - theirs.astype(int))
    # identical except a few pixels on the border of the warped area, where OpenCV blends with black
    assert np.median(diff) == 0 and np.mean(diff > 2) < 0.02


def test_viewing_angle_from_homography():
    for ang in (0, 30, 60):
        K, R, C = ds.camera_for_angle(ang, yaw_deg=20, roll_deg=10)
        assert hm.viewing_angle_deg(ds.page_homography(K, R, C), K) == pytest.approx(ang, abs=1e-6)


def test_aspect_ratio_and_focal_from_exact_corners():
    K, R, C = ds.camera_for_angle(40, yaw_deg=25)
    corners = hm.apply(ds.page_homography(K, R, C), ds.page_corners_mm())
    assert dc.aspect_ratio(corners, K) == pytest.approx(297 / 210, rel=1e-9)
    f = dc.focal_from_rectangle(corners, K[:2, 2])
    assert f == pytest.approx(K[0, 0], rel=1e-6)


def test_order_corners():
    pts = np.array([[10, 200], [300, 10], [5, 5], [310, 190]], float)
    assert np.allclose(dc.order_corners(pts), [[5, 5], [300, 10], [310, 190], [10, 200]])


@pytest.mark.parametrize("angle", [0, 35, 60])
def test_detector_on_synthetic_photo(angle):
    img, H, K = ds.render_photo(angle, yaw_deg=10, seed=angle)
    corners = dc.detect_corners(img)
    truth = hm.apply(H, ds.page_corners_mm())
    assert corners is not None
    assert np.linalg.norm(corners - truth, axis=1).max() < 1.0


def test_markers_give_ground_truth():
    img, H, K = ds.render_photo(30, yaw_deg=15, seed=3)
    page, pix = ds.detect_markers(img)
    assert len(page) >= 24
    est = hm.dlt(page, pix)
    err = np.linalg.norm(hm.apply(est, ds.page_corners_mm()) - hm.apply(H, ds.page_corners_mm()), axis=1)
    assert err.max() < 1.0
