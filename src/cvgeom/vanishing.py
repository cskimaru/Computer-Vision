"""Vanishing points and the vanishing line (Lecture 3: Scene Geometry II).

Parallel lines in 3D meet at a point in the image: the vanishing point.
In homogeneous coordinates this is easy: write each image line as l~ and
intersect two of them with a cross product. With more than two lines
(real, noisy data) we use least squares instead.

The vanishing points of all directions within one plane (e.g. the ground)
lie on one line: the vanishing line, or the horizon for the ground plane.
This is the key idea in Criminisi et al. (1999), "Single view metrology".
"""
import numpy as np

from .homogeneous import line_through, normalize_line


def vanishing_point(segments):
    """Estimate the vanishing point of image line segments that are parallel in 3D.

    `segments` is a list of ((x1, y1), (x2, y2)) pairs.

    Each line l~ should satisfy l~ . v~ = 0 for the vanishing point v~.
    Stack all lines into a matrix L and find v~ that makes L @ v~ as close to
    zero as possible: that is the last right-singular vector of L (SVD).
    Returns a homogeneous 3-vector (w may be ~0 if the lines are parallel in the image).
    """
    L = np.array([normalize_line(line_through(a, b)) for a, b in segments])
    _, _, Vt = np.linalg.svd(L)
    v = Vt[-1]
    if not np.isclose(v[2], 0.0):
        v = v / v[2]
    return v


def vanishing_line(vp1, vp2):
    """The line through two vanishing points of the same plane (the horizon for the ground)."""
    return np.cross(np.asarray(vp1, float), np.asarray(vp2, float))
