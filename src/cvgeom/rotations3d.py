"""3D rotations (Lecture 2: Scene Geometry I, "3D rotation").

A 3D rotation can be written in several ways. They all describe the same
thing, but each has pros and cons:

  * Rotation matrix R (3x3): easy to apply (p' = R @ p), but 9 numbers
    for only 3 degrees of freedom.
  * Euler angles (roll, pitch, yaw): intuitive, but suffer "gimbal lock"
    when the pitch is +/-90 degrees.
  * Axis/angle: rotate by `angle` around a unit `axis`. Rodrigues' formula
    turns it into a matrix.
  * Unit quaternion (w, x, y, z): no gimbal lock, and good for smooth
    interpolation (used in animation and SLAM).
"""
import numpy as np


def rot_x(a):
    """Rotation by angle a (radians) around the x axis (roll)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    """Rotation by angle a (radians) around the y axis (pitch)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    """Rotation by angle a (radians) around the z axis (yaw)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_to_matrix(roll, pitch, yaw):
    """Roll about x, then pitch about y, then yaw about z.

    Written as R = Rz(yaw) @ Ry(pitch) @ Rx(roll): the first rotation
    applied sits on the right.
    """
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def skew(v):
    """The 3x3 matrix [v]x such that [v]x @ u == np.cross(v, u)."""
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def axis_angle_to_matrix(axis, angle):
    """Rodrigues' formula: R = I + sin(t) K + (1 - cos(t)) K^2, K = [axis]x."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def quaternion_to_matrix(q):
    """Convert a quaternion (w, x, y, z) to a rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def is_rotation(R, tol=1e-9):
    """A real rotation has R^T R = I and det(R) = +1."""
    R = np.asarray(R, float)
    return np.allclose(R.T @ R, np.eye(3), atol=tol) and np.isclose(np.linalg.det(R), 1.0)
