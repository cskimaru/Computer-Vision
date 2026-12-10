"""Step 3: how fast does the error grow when the clicks and the camera get worse?

    python experiments/single_view_metrology/sensitivity.py

Uses the synthetic scene (exact ground truth) and Monte Carlo trials:
  A. click noise: add Gaussian noise of sigma = 0..6 px to every base/top click
  B. line noise: add noise to the line endpoints used for the vanishing points
  C. camera tilt: how the error changes as the camera looks more or less downwards
     (with noisy lines: a nearly level camera puts the vertical VP very far away)
  D. distance: how the error grows as the target moves away from the camera
Saves plots and a CSV in results/single_view_metrology/.
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from _paths import RESULTS
from cvgeom import metrology as mt
from cvgeom import synthetic as sy
from cvgeom import vp_detect as vd

TRIALS = 400


def exact_lines(scene, rng, sigma):
    """Visible scene edges grouped by 3D direction, with endpoint noise."""
    cam = scene.camera
    groups = {"x": [], "y": [], "z": []}
    for lab, A, B in sy.scene_segments_3d(scene):
        if cam.depth(A)[0] < 50 or cam.depth(B)[0] < 50:
            continue
        p = cam.project(np.array([A, B]))
        if not (np.all((p[:, 0] > 0) & (p[:, 0] < cam.width) & (p[:, 1] > 0) & (p[:, 1] < cam.height))):
            continue
        p = p + rng.normal(0, sigma, p.shape)
        groups[lab].append(p.ravel())
    return {k: np.array(v) for k, v in groups.items()}


def geometry_with_line_noise(scene, rng, sigma):
    g = exact_lines(scene, rng, sigma)
    s = float(max(scene.camera.width, scene.camera.height))
    vz, vx, vy = (vd.refine_vp(g[k], s) for k in ("z", "x", "y"))
    return vz, np.cross(vx, vy)


def rel_errors(scene, click_sigma=0.0, line_sigma=0.0, seed=0, trials=TRIALS):
    rng = np.random.default_rng(seed)
    gt = sy.ground_truth(scene)
    objs = gt["objects"]
    ref = objs["door_frame"]
    names = [n for n in objs if n != "door_frame"]
    errs = {n: [] for n in names}
    for _ in range(trials):
        if line_sigma > 0:
            v, l = geometry_with_line_noise(scene, rng, line_sigma)
        else:
            v, l = np.array(gt["vp_z"]), np.array(gt["horizon"])
        jitter = lambda p: np.asarray(p) + rng.normal(0, click_sigma, 2)  # noqa: E731
        rb, rt = jitter(ref["base"]), jitter(ref["top"])
        a = mt.calibrate_alpha(rb, mt.snap_to_vertical(rb, rt, v), ref["height"], v, l)
        for n in names:
            o = objs[n]
            z = mt.measure_height(jitter(o["base"]), jitter(o["top"]), v, l, a)
            errs[n].append(100 * abs(z - o["height"]) / o["height"])
    return {n: np.array(e) for n, e in errs.items()}


def main():
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # A. click noise
    sigmas = [0, 1, 2, 3, 4, 5, 6]
    scene = sy.default_scene()
    ax = axes[0, 0]
    for n in ["box_small", "chair_like", "cabinet", "person_like"]:
        med = [np.median(rel_errors(scene, click_sigma=s)[n]) for s in sigmas]
        ax.plot(sigmas, med, "o-", label=n)
        rows += [("click_noise", n, s, m) for s, m in zip(sigmas, med)]
    ax.set(xlabel="click noise sigma (px)", ylabel="median |error| (%)", title="A. Click noise")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # B. line endpoint noise
    ax = axes[0, 1]
    lsig = [0, 0.5, 1, 2, 3, 4]
    med = [np.median(np.concatenate(list(rel_errors(scene, line_sigma=s, trials=150).values()))) for s in lsig]
    ax.plot(lsig, med, "o-", color="tab:purple")
    rows += [("line_noise", "all", s, m) for s, m in zip(lsig, med)]
    ax.set(xlabel="line endpoint noise sigma (px)", ylabel="median |error| (%)",
           title="B. Noise on the edges used for vanishing points")
    ax.grid(alpha=0.3)

    # C. camera tilt
    ax = axes[1, 0]
    tilts = [-2, -5, -8, -12, -16, -20, -25]
    med = []
    for p in tilts:
        sc = sy.default_scene(pitch_deg=p)
        med.append(np.median(np.concatenate(list(rel_errors(sc, click_sigma=2.0, line_sigma=1.0, trials=100).values()))))
    ax.plot([-t for t in tilts], med, "o-", color="tab:red")
    rows += [("tilt", "all", -p, m) for p, m in zip(tilts, med)]
    ax.set(xlabel="camera looks down by (degrees)", ylabel="median |error| (%)",
           title="C. Camera tilt (2 px clicks, 1 px line noise)")
    ax.grid(alpha=0.3)

    # D. distance of the target
    ax = axes[1, 1]
    dists = [300, 450, 600, 800, 1000, 1300]
    med = []
    for d in dists:
        sc = sy.default_scene()
        sc.floor_extent = (-300.0, 600.0, 150.0, 1500.0)
        sc.objects = [sc.objects[0], sy.Box("probe", 150, d, 40, 40, 100.0)]
        med.append(np.median(rel_errors(sc, click_sigma=2.0, trials=300)["probe"]))
    ax.plot([d / 100 for d in dists], med, "o-", color="tab:green")
    rows += [("distance", "probe_100cm", d, m) for d, m in zip(dists, med)]
    ax.set(xlabel="target distance along the floor (m)", ylabel="median |error| (%)",
           title="D. Target distance (100 cm object, 2 px click noise)")
    ax.grid(alpha=0.3)

    fig.suptitle("Single-view metrology: sensitivity analysis on a synthetic scene (Monte Carlo)")
    fig.tight_layout()
    fig.savefig(RESULTS / "sensitivity.png", dpi=150)
    with open(RESULTS / "sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "object", "value", "median_abs_rel_error_pct"])
        w.writerows(rows)
    for r in rows:
        print(f"{r[0]:>12} {r[1]:>12} {r[2]:>7} {r[3]:6.2f} %")
    print("saved", RESULTS / "sensitivity.png")


if __name__ == "__main__":
    main()
