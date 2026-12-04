"""Quick checks that the geometry helpers do what the lectures say.

Run from the repo folder:   pytest
Each test is a small fact from the lectures, written as code.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from cvgeom import homogeneous as hg          # noqa: E402
from cvgeom import projection as pj           # noqa: E402
from cvgeom import rotations3d as r3          # noqa: E402
from cvgeom import transforms2d as t2         # noqa: E402
from cvgeom import vanishing as vp            # noqa: E402


def test_scaled_homogeneous_points_are_equal():
    assert np.allclose(hg.from_homogeneous([2, 4, 2]), hg.from_homogeneous([1, 2, 1]))


def test_line_through_lecture_points():
    # Lecture 2: the line through (5, 25) and (20, 10) is y = -x + 30
    line = hg.line_through((5, 25), (20, 10))
    a, b, c = line / line[1]
    assert np.allclose([a, b, c], [1, 1, -30])


def test_parallel_lines_meet_at_infinity():
    p = hg.intersect(hg.line_through((0, 0), (1, 1)), hg.line_through((0, 5), (1, 6)))
    assert np.isclose(p[2], 0)


def test_rigid_transform_keeps_lengths():
    H = t2.rigid(0.7, 3, -2)
    a, b = t2.apply(H, [[0, 0], [3, 4]])
    assert np.isclose(np.linalg.norm(b - a), 5)


def test_rotation_representations_agree():
    R1 = r3.rot_z(0.5)
    R2 = r3.axis_angle_to_matrix([0, 0, 1], 0.5)
    R3 = r3.quaternion_to_matrix([np.cos(0.25), 0, 0, np.sin(0.25)])
    assert np.allclose(R1, R2) and np.allclose(R1, R3) and r3.is_rotation(R1)


def test_projection_models_agree_far_away():
    # A small object far away: all models give almost the same image
    pts = np.random.default_rng(0).uniform(-0.1, 0.1, (20, 3)) + [0.5, 0.2, 100]
    persp = pj.perspective(pts)
    for other in (pj.scaled_orthographic(pts), pj.para_perspective(pts)):
        assert np.abs(other - persp).max() < 1e-3


def test_perspective_matrix_matches_function():
    pts = np.array([[1.0, 2.0, 4.0], [-1.0, 0.5, 2.0]])
    h = (pj.perspective_matrix(2.0) @ hg.to_homogeneous(pts).T).T
    assert np.allclose(hg.from_homogeneous(h), pj.perspective(pts, f=2.0))


def test_vanishing_point_of_converging_lines():
    # Three lines that all pass through (100, 50)
    segs = [((0, 0), (50, 25)), ((0, 100), (50, 75)), ((0, 50), (50, 50))]
    v = vp.vanishing_point(segs)
    assert np.allclose(v[:2], [100, 50])
