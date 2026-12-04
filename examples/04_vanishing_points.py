"""Example 4: find vanishing points and the horizon (Lecture 3).

Run:   python examples/04_vanishing_points.py
Saves: results/04_vanishing_points.png

We build a synthetic "floor grid" in 3D, photograph it with a perspective
camera, then recover the vanishing points of the two families of parallel
lines and the horizon that joins them. Later you can replace the synthetic
segments with lines detected in a real photo (e.g. OpenCV's HoughLinesP).
"""
from _setup import RESULTS

import numpy as np
import matplotlib.pyplot as plt
from cvgeom import projection as pj
from cvgeom import rotations3d as r3
from cvgeom import vanishing as vp

# A camera 1.5 m above a flat floor, tilted down 15 degrees and turned 30 degrees.
R = r3.rot_x(np.deg2rad(-15)) @ r3.rot_y(np.deg2rad(30))
cam_height = 1.5


def to_image(points_world):
    """World (x right, y up, z forward) -> camera -> perspective image."""
    p = np.asarray(points_world, float) - np.array([0, cam_height, 0])
    p = p @ R.T
    # Our camera keeps y pointing UP, so the plot is already the right way up.
    # (Real image files count y DOWNWARDS from the top-left corner: flip y
    # when you swap in lines from a photo.)
    return pj.perspective(p, f=800)


# Two families of parallel lines on the floor (y = 0): along x and along z
family_a = [((-3, 0, z), (3, 0, z)) for z in np.arange(3, 10, 1.0)]
family_b = [((x, 0, 3), (x, 0, 10)) for x in np.arange(-3, 3.1, 1.0)]

segs_a = [tuple(to_image([a, b])) for a, b in family_a]
segs_b = [tuple(to_image([a, b])) for a, b in family_b]

va = vp.vanishing_point(segs_a)
vb = vp.vanishing_point(segs_b)
horizon = vp.vanishing_line(va, vb)
print("Vanishing point A:", va[:2].round(1))
print("Vanishing point B:", vb[:2].round(1))
print("Horizon line (a, b, c):", (horizon / np.linalg.norm(horizon[:2])).round(4))

fig, ax = plt.subplots(figsize=(9, 6))
for (p, q) in segs_a:
    ax.plot(*np.array([p, q]).T, "b-")
for (p, q) in segs_b:
    ax.plot(*np.array([p, q]).T, "g-")
# Extend each segment towards its vanishing point (dotted) to show they meet
for segs, v, col in ((segs_a, va, "b"), (segs_b, vb, "g")):
    for (p, q) in segs:
        ax.plot([q[0], v[0]], [q[1], v[1]], col + ":", lw=0.6)
    ax.plot(*v[:2], col + "o", ms=10)
ax.axline(va[:2], vb[:2], color="r", lw=2, label="horizon (vanishing line)")
ax.set_aspect("equal")
ax.legend()
ax.set_title("Floor grid: two vanishing points and the horizon")
fig.tight_layout()
out = RESULTS / "04_vanishing_points.png"
fig.savefig(out, dpi=120)
print("Saved", out)
