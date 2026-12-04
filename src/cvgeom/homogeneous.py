"""Homogeneous coordinates (Lecture 2: Scene Geometry I).

The big idea
------------
A normal 2D point is (x, y). In homogeneous coordinates we add one extra
number w and write it as (x~, y~, w~). The real point is (x~/w~, y~/w~).

Why bother?
  * (2, 4, 2) and (1, 2, 1) are the SAME point (1, 2). Only the ratio matters.
  * If w~ = 0 the point is "at infinity": it is a pure direction.
    This lets us talk about where parallel lines meet (vanishing points!).
  * Every transformation (move, rotate, scale, project) becomes ONE matrix
    multiplication, so chaining transformations is just multiplying matrices.

Lines work the same way: the line  a*x + b*y + c = 0  is stored as l~ = (a, b, c).
Two handy facts from the lecture (both use the cross product):
  * the line through two points:      l~ = x1~ cross x2~
  * the point where two lines meet:   x~ = l1~ cross l2~
"""
import numpy as np


def to_homogeneous(points):
    """Add a 1 at the end of each point: (x, y) -> (x, y, 1).

    `points` can be one point, e.g. [5, 25], or many points as rows,
    e.g. [[5, 25], [20, 10]]. Works for 2D and 3D points.
    """
    p = np.asarray(points, dtype=float)
    ones = np.ones(p.shape[:-1] + (1,))
    return np.concatenate([p, ones], axis=-1)


def from_homogeneous(points):
    """Divide by the last number and drop it: (x~, y~, w~) -> (x~/w~, y~/w~).

    Raises an error for points at infinity (w~ = 0), because they have no
    ordinary (Cartesian) position.
    """
    p = np.asarray(points, dtype=float)
    w = p[..., -1:]
    if np.any(np.isclose(w, 0.0)):
        raise ValueError("Point at infinity (w = 0) has no Cartesian coordinates.")
    return p[..., :-1] / w


def line_through(p1, p2):
    """Return the homogeneous line (a, b, c) through two 2D points.

    Example from the lecture: the line through (5, 25) and (20, 10).
    """
    return np.cross(to_homogeneous(p1), to_homogeneous(p2))


def intersect(l1, l2):
    """Return the homogeneous point where two lines meet.

    If the lines are parallel, the result has w = 0: a point at infinity.
    """
    return np.cross(np.asarray(l1, float), np.asarray(l2, float))


def normalize_line(line):
    """Scale (a, b, c) so that (a, b) has length 1.

    After this, (a, b) is the unit normal of the line and |c| is the
    distance from the origin to the line (the (n^, d) form in the lecture).
    """
    line = np.asarray(line, dtype=float)
    return line / np.linalg.norm(line[:2])


def point_line_distance(point, line):
    """Distance from a 2D point (x, y) to a homogeneous line (a, b, c)."""
    a, b, c = normalize_line(line)
    x, y = point
    return abs(a * x + b * y + c)
