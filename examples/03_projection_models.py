"""Example 3: compare the four projection models (Lecture 3).

Run:   python examples/03_projection_models.py
Saves: results/03_projection_models.png

The same 3D cube is projected with orthography, scaled orthography,
para-perspective and perspective. Try changing DISTANCE: when the cube is
far away all four look alike; up close, only perspective shows the
"closer is bigger" effect. This is useful for Report 1's question on
choosing a projection model.
"""
from _setup import RESULTS

import itertools
import numpy as np
import matplotlib.pyplot as plt
from cvgeom import projection as pj
from cvgeom import rotations3d as r3

DISTANCE = 4.0   # how far the cube centre is from the camera (try 2, 4, 20)

# 8 corners of a cube with side 1, centred at the origin
corners = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
         if np.sum(np.abs(corners[i] - corners[j])) == 1]   # corners differing in one coordinate

# Turn the cube a little so we see three faces, then move it in front of the camera
R = r3.euler_to_matrix(np.deg2rad(25), np.deg2rad(35), 0)
cube = corners @ R.T + np.array([0.6, 0.4, DISTANCE])

models = {
    "orthographic": pj.orthographic(cube, s0=1 / DISTANCE),  # same image size as the others
    "scaled orthographic": pj.scaled_orthographic(cube),
    "para-perspective": pj.para_perspective(cube),
    "perspective": pj.perspective(cube),
}

fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
for ax, (name, uv) in zip(axes, models.items()):
    for i, j in edges:
        ax.plot(*uv[[i, j]].T, "b-")
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
fig.suptitle(f"Cube at distance {DISTANCE}")
fig.tight_layout()
out = RESULTS / "03_projection_models.png"
fig.savefig(out, dpi=120)
print("Saved", out)

# How different is each model from the true (perspective) image?
for name, uv in models.items():
    err = np.linalg.norm(uv - models["perspective"], axis=1).mean()
    print(f"{name:>20}: mean difference from perspective = {err:.4f}")
