"""Single-view metrology: real heights from ONE photo (Criminisi, Reid & Zisserman).

What we know
------------
* l : the vanishing line of the ground plane (the horizon), a homogeneous line.
* v : the vertical vanishing point, where all vertical edges meet in the image.
* One reference object standing on the ground, with image base b_r, image top t_r
  and a known real height Z_r (for example a door frame of 200 cm).

What we want
------------
* The real height Z_x of any other object standing on the same ground, from its image
  base b_x and top t_x.

Why it works (the short version)
--------------------------------
Every vertical line in the scene passes through v in the image. Along one vertical line,
the four points  base, top, "the point at the camera's height" and v  keep their
cross-ratio under perspective projection. The horizon tells us where "camera height" is,
so each measurement only needs one unknown scale (alpha). The reference object fixes alpha,
and after that every other height follows. We never need the focal length or the camera pose.

Two ways to compute it are given, and they agree (see tests):

1. `height_ratio_criminisi`: the closed-form formula from the paper,
       alpha * Z = - ||b x t|| / ( (l_hat . b) * ||v x t|| )
2. `height_ratio_cross_ratio`: the step-by-step construction from the lecture:
   slide the reference over to the target using the horizon, then read the ratio
   off one vertical line with a cross-ratio.
"""
import numpy as np


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def to_h(p):
    """(x, y) -> (x, y, 1). A homogeneous 3-vector is returned unchanged."""
    p = np.asarray(p, dtype=float)
    return p if p.shape[-1] == 3 else np.append(p, 1.0)


def unit_w(p):
    """Scale a finite homogeneous point so that w = 1."""
    p = to_h(p)
    if np.isclose(p[2], 0.0):
        raise ValueError("This point is at infinity; it needs a finite image position.")
    return p / p[2]


def is_infinite(p, tol=1e-9):
    """True if a homogeneous point is (numerically) at infinity."""
    p = np.asarray(p, float)
    return abs(p[2]) <= tol * max(np.linalg.norm(p[:2]), 1.0)


def snap_to_vertical(base, top, v):
    """Move the clicked top onto the image line through `base` and `v`.

    A hand click is never exactly on the vertical through the base. Projecting it onto
    that line first removes the sideways part of the click error, which carries no
    height information anyway.
    """
    b = unit_w(base)
    line = np.cross(b, to_h(v))                 # the vertical through the base
    n = line[:2] / np.linalg.norm(line[:2])     # unit normal of that line
    t = unit_w(top)[:2]
    dist = (line @ np.append(t, 1.0)) / np.linalg.norm(line[:2])
    return np.append(t - dist * n, 1.0)


# ---------------------------------------------------------------------------
# method 1: Criminisi's closed form
# ---------------------------------------------------------------------------
def height_ratio_criminisi(base, top, v, l):
    """Return alpha * Z for one object (Criminisi et al. 1999, eq. for parallel planes).

    The value is only known up to the scale alpha, so on its own it is meaningless;
    divide two of them (target / reference) to get a real height ratio.
    """
    b, t = unit_w(base), unit_w(top)
    v = to_h(v)
    l = to_h(l) / np.linalg.norm(to_h(l)[:2])   # l_hat: normalised vanishing line
    num = np.linalg.norm(np.cross(b, t))
    den = abs(l @ b) * np.linalg.norm(np.cross(v, t))
    # If v is at infinity (camera looking exactly horizontal), ||v x t|| is still
    # well defined, so the formula keeps working.
    return num / den


def calibrate_alpha(ref_base, ref_top, ref_height, v, l):
    """Find the scale alpha from the reference object with known real height."""
    return height_ratio_criminisi(ref_base, ref_top, v, l) / float(ref_height)


def measure_height(base, top, v, l, alpha, snap=True):
    """Real height of an object, in the same unit as the reference height."""
    if snap:
        top = snap_to_vertical(base, top, v)
    return height_ratio_criminisi(base, top, v, l) / alpha


# ---------------------------------------------------------------------------
# method 2: the lecture's geometric construction with a cross-ratio
# ---------------------------------------------------------------------------
def transfer_reference(ref_base, ref_top, target_base, v, l):
    """Slide the reference height over to the target's vertical line.

    1. The line through both bases lies on the ground, so it meets the horizon at a
       vanishing point u.
    2. The line from u through the reference top is parallel (in 3D) to the ground line,
       so it stays at height Z_r above the ground.
    3. Where it crosses the target's vertical line is the point that is Z_r above the
       target's base.
    """
    br, tr, bx = unit_w(ref_base), unit_w(ref_top), unit_w(target_base)
    if np.linalg.norm(br[:2] - bx[:2]) < 1e-6:      # same vertical line: nothing to slide
        return tr
    u = np.cross(np.cross(br, bx), to_h(l))          # step 1
    line_top = np.cross(tr, u)                       # step 2
    vertical_x = np.cross(bx, to_h(v))               # the target's vertical line
    t_tilde = np.cross(line_top, vertical_x)         # step 3
    return unit_w(t_tilde)


def _dist(p, q):
    return float(np.linalg.norm(unit_w(p)[:2] - unit_w(q)[:2]))


def height_ratio_cross_ratio(base, t_ref_transferred, top, v):
    """Z_x / Z_r from the cross-ratio of (base, transferred top, target top, v).

    On one vertical line in 3D the points are at heights 0, Z_r, Z_x and infinity.
    The cross-ratio is kept by the camera, which gives

        Z_x / Z_r = ( |t_x - b| * |v - t~| ) / ( |t~ - b| * |v - t_x| )

    When v is at infinity the last factors cancel (|v - t~| / |v - t_x| -> 1).
    """
    b, tt, tx = unit_w(base), unit_w(t_ref_transferred), unit_w(top)
    ratio = _dist(tx, b) / _dist(tt, b)
    if not is_infinite(v):
        ratio *= _dist(v, tt) / _dist(v, tx)
    return ratio


def measure_height_cross_ratio(ref_base, ref_top, ref_height, base, top, v, l, snap=True):
    """Real height of the target using method 2 (same answer as method 1)."""
    if snap:
        top = snap_to_vertical(base, top, v)
        ref_top = snap_to_vertical(ref_base, ref_top, v)
    t_tilde = transfer_reference(ref_base, ref_top, base, v, l)
    return ref_height * height_ratio_cross_ratio(base, t_tilde, top, v)


# ---------------------------------------------------------------------------
# a bonus that comes for free: the camera's height above the ground
# ---------------------------------------------------------------------------
def camera_height(alpha, v, l, base):
    """Height of the camera centre above the ground, in reference units.

    Any 3D point at exactly the camera's height projects onto the horizon. So take the
    vertical line through any ground point `base`, see where it crosses the horizon, and
    measure that point like an ordinary object top.
    """
    b = unit_w(base)
    t_h = np.cross(np.cross(b, to_h(v)), to_h(l))
    return height_ratio_criminisi(b, unit_w(t_h), v, l) / alpha
