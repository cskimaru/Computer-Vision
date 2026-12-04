"""3D -> 2D projection models (Lecture 3: Scene Geometry II).

Set-up used in the lecture: the camera looks along the z axis, and the
image plane is parallel to the xy plane. A 3D point is p = (x, y, z).

    model                what it does                       good for
    orthography          drop z: (x, y)                     far, shallow objects; CG
    scaled orthography   s * (x, y), one scale per object   many small objects at different distances
    para-perspective     an affine approximation            better than scaled ortho, still cheap
    perspective          (x/z, y/z): divide by depth        real cameras, close-up, precise 3D shape

Every function takes points as rows [[x, y, z], ...] and returns [[u, v], ...].
"""
import numpy as np


def orthographic(points, s0=1.0):
    """Orthography: throw away z (then optionally scale by a constant s0)."""
    p = np.asarray(points, float)
    return s0 * p[:, :2]


def scaled_orthographic(points, s=None):
    """Scaled orthography: x = s * (x, y).

    The scale s approximates "far things look small". If s is not given we
    use 1 / (average depth of the points), i.e. the whole object is treated
    as if it sits at one depth.
    """
    p = np.asarray(points, float)
    if s is None:
        s = 1.0 / p[:, 2].mean()
    return s * p[:, :2]


def para_perspective(points):
    """Para-perspective (a common textbook form, here with focal length 1).

    1) Project each point onto the plane through the object's centre,
       moving along the line of sight to that centre (not straight down z).
    2) Then scale that plane into the image by 1 / (centre depth).
    The combined result is an affine map, so there is no per-point division.
    """
    p = np.asarray(points, float)
    c = p.mean(axis=0)                   # object centre (cx, cy, cz)
    zc = c[2]
    # Moving along the direction to the centre shifts x and y in proportion
    # to how far each point is in front of / behind the centre plane.
    x = (p[:, 0] - (c[0] / zc) * (p[:, 2] - zc)) / zc
    y = (p[:, 1] - (c[1] / zc) * (p[:, 2] - zc)) / zc
    return np.stack([x, y], axis=1)


def perspective(points, f=1.0):
    """Perspective (pinhole camera): (f * x / z, f * y / z).

    f is the focal length: it only changes the image size.
    Points must be in front of the camera (z > 0).
    """
    p = np.asarray(points, float)
    if np.any(p[:, 2] <= 0):
        raise ValueError("All points must have z > 0 (in front of the camera).")
    return f * p[:, :2] / p[:, 2:3]


def perspective_matrix(f=1.0):
    """The same perspective projection as a 3x4 matrix on homogeneous points.

    x~ = P @ p~, then divide by the third number. This is the form that the
    camera-model lecture extends to the full camera matrix K [R | t].
    """
    return np.array([[f, 0, 0, 0],
                     [0, f, 0, 0],
                     [0, 0, 1, 0]], dtype=float)
