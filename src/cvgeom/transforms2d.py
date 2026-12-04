"""2D transformations as 3x3 matrices (Lecture 2: Scene Geometry I).

Every function here returns a 3x3 matrix H. To transform a point you
multiply in homogeneous coordinates:   x'~ = H @ x~

The hierarchy from the lecture, from most to least restrictive:

    name          what it keeps                 degrees of freedom
    translation   orientation, lengths, angles  2
    rigid (Euclidean) lengths, angles           3   (rotation + translation)
    similarity    angles, ratios of lengths     4   (+ uniform scale)
    affine        parallel lines                6
    projective    straight lines only           8   (a "homography")
"""
import numpy as np

from .homogeneous import to_homogeneous, from_homogeneous


def translation(tx, ty):
    """Move every point by (tx, ty)."""
    return np.array([[1, 0, tx],
                     [0, 1, ty],
                     [0, 0, 1]], dtype=float)


def rotation(theta):
    """Rotate counter-clockwise by `theta` radians around the origin."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=float)


def scaling(sx, sy=None):
    """Scale by sx horizontally and sy vertically (sy defaults to sx)."""
    sy = sx if sy is None else sy
    return np.array([[sx, 0, 0],
                     [0, sy, 0],
                     [0,  0, 1]], dtype=float)


def shear(kx=0.0, ky=0.0):
    """Slant the shape: x' = x + kx*y and y' = y + ky*x."""
    return np.array([[1, kx, 0],
                     [ky, 1, 0],
                     [0,  0, 1]], dtype=float)


def rigid(theta, tx, ty):
    """Rotation followed by translation (keeps lengths and angles)."""
    return translation(tx, ty) @ rotation(theta)


def similarity(scale, theta, tx, ty):
    """Uniform scale, then rotation, then translation."""
    return translation(tx, ty) @ rotation(theta) @ scaling(scale)


def apply(H, points):
    """Apply a 3x3 matrix H to 2D points given as rows [[x, y], ...].

    Steps: (1) add w = 1, (2) multiply by H, (3) divide by the new w.
    Step 3 only matters for projective transforms, where w changes.
    """
    pts_h = to_homogeneous(points)      # shape (N, 3)
    moved = (H @ pts_h.T).T             # multiply every point by H
    return from_homogeneous(moved)


# Why homogeneous coordinates help (the "???" exercise in the lecture):
# two affine steps P' = M1 P + b1 and P'' = M2 P' + b2 become ONE matrix,
#     H = H2 @ H1      with  H1 = [[M1, b1], [0, 0, 1]],  H2 = [[M2, b2], [0, 0, 1]]
# Note the order: the transform applied FIRST is on the RIGHT.
