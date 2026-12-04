"""Example 2: the 2D transformation hierarchy (Lecture 2).

Run:   python examples/02_transforms_2d.py
Saves: results/02_transforms_2d.png

A unit square is transformed by each kind of transform so you can SEE
what each one keeps (lengths, angles, parallel lines, or only straightness).
"""
from _setup import RESULTS

import numpy as np
import matplotlib.pyplot as plt
from cvgeom import transforms2d as t2

square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)  # closed outline

transforms = {
    "translation":  t2.translation(1.5, 0.5),
    "rigid (rotate + move)": t2.rigid(np.deg2rad(30), 1.5, 0.2),
    "similarity (+ scale)": t2.similarity(1.6, np.deg2rad(30), 1.5, 0.2),
    "affine (+ shear)": t2.translation(1.5, 0) @ t2.shear(0.6, 0.2) @ t2.scaling(1.2, 0.8),
    # A projective matrix: the bottom row is no longer (0, 0, 1).
    "projective (homography)": np.array([[1.0, 0.2, 1.5],
                                         [0.1, 1.0, 0.2],
                                         [0.4, 0.3, 1.0]]),
}

fig, axes = plt.subplots(1, len(transforms), figsize=(4 * len(transforms), 4))
for ax, (name, H) in zip(axes, transforms.items()):
    moved = t2.apply(H, square)
    ax.plot(*square.T, "k--", label="original")
    ax.plot(*moved.T, "r-", lw=2, label="transformed")
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
axes[0].legend(loc="upper left")
fig.tight_layout()
out = RESULTS / "02_transforms_2d.png"
fig.savefig(out, dpi=120)
print("Saved", out)

# Chaining: two steps become one matrix (the transform applied first goes on the right)
H1, H2 = t2.rotation(np.deg2rad(90)), t2.translation(2, 0)
print("Rotate then move, as one matrix:\n", (H2 @ H1).round(3))
