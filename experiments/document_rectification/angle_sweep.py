"""The main experiment on synthetic photos: accuracy vs viewing angle, manual vs automatic corners.

    python experiments/document_rectification/angle_sweep.py            # about 1 minute
    python experiments/document_rectification/angle_sweep.py --quick    # fewer trials

For each viewing angle from 0 to 70 degrees we render several photos of the A4 test sheet
(different turn, roll and noise), where the true homography H_true is known exactly. Then:

  corner methods   manual    = true corners + Gaussian click noise (sigma = 1.5 px by default)
                   auto      = contour detector + sub-pixel line refinement
                   auto_raw  = contour detector without refinement (ablation)
  measures         corner error (px), reprojection error on a 7 x 9 grid (px),
                   rectification error on the page (mm), aspect-ratio error (%),
                   success (all four corners within 5 px, after matching the corner labels),
                   order_ok (the detector labelled TL/TR/BR/BL correctly without help)

Outputs: results/document_rectification/angle_sweep.csv and angle_sweep.png
"""
import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from _paths import RESULTS
from cvgeom import doc_synthetic as ds
from cvgeom import document as dc
from cvgeom import homography as hm

A4_ASPECT = ds.A4[1] / ds.A4[0]


def evaluate(H_true, corners, K, image_size):
    """All error measures for one set of 4 detected corners."""
    page = ds.page_corners_mm()
    grid = ds.check_grid_mm()
    true_corners = hm.apply(H_true, page)
    # A bare rectangle has no "up": the detector may label it starting from another corner.
    # Match the labels to the truth first (cyclic shift), and record whether that was needed.
    shifts = [np.roll(corners, -k, axis=0) for k in range(4)]
    k_best = int(np.argmin([np.linalg.norm(c - true_corners, axis=1).sum() for c in shifts]))
    corners = shifts[k_best]
    H_est = hm.dlt(page, corners)                       # page (mm) -> image (px)
    true_grid_px = hm.apply(H_true, grid)
    c_err = np.linalg.norm(corners - true_corners, axis=1)
    return {
        "corner_err_px": float(c_err.mean()),
        "corner_err_max_px": float(c_err.max()),
        "reproj_err_px": float(np.mean(np.linalg.norm(hm.apply(H_est, grid) - true_grid_px, axis=1))),
        "rect_err_mm": float(np.mean(np.linalg.norm(hm.apply(np.linalg.inv(H_est), true_grid_px) - grid, axis=1))),
        "rect_err_max_mm": float(np.max(np.linalg.norm(hm.apply(np.linalg.inv(H_est), true_grid_px) - grid, axis=1))),
        "aspect_err_pct_K": float(100 * (dc.aspect_ratio(corners, K) - A4_ASPECT) / A4_ASPECT),
        "aspect_err_pct_noK": float(100 * (dc.aspect_ratio(corners, image_size=image_size) - A4_ASPECT) / A4_ASPECT),
        "success": bool(c_err.max() < 5.0),
        "order_ok": k_best == 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--click-sigma", type=float, default=1.5)
    args = ap.parse_args()

    angles = list(range(0, 71, 10 if args.quick else 5))
    trials = 3 if args.quick else 8
    rng = np.random.default_rng(0)
    rows = []
    for ang in angles:
        for k in range(trials):
            yaw, roll = rng.uniform(-40, 40), rng.uniform(-15, 15)
            img, H_true, K = ds.render_photo(ang, yaw, roll, seed=1000 * ang + k)
            size = (img.shape[1], img.shape[0])
            true_corners = hm.apply(H_true, ds.page_corners_mm())
            methods = {"manual": true_corners + rng.normal(0, args.click_sigma, (4, 2)),
                       "auto": dc.detect_corners(img),
                       "auto_raw": dc.detect_corners(img, refine=False)}
            for name, corners in methods.items():
                row = {"angle": ang, "trial": k, "method": name,
                       "measured_angle": hm.viewing_angle_deg(H_true, K)}
                if corners is None:
                    row["success"] = False
                else:
                    row.update(evaluate(H_true, corners, K, size))
                rows.append(row)
        print(f"angle {ang:2d} done")

    keys = ["angle", "trial", "method", "measured_angle", "corner_err_px", "corner_err_max_px",
            "reproj_err_px", "rect_err_mm", "rect_err_max_mm", "aspect_err_pct_K", "aspect_err_pct_noK", "success", "order_ok"]
    with open(RESULTS / "angle_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def series(method, key, ok_only=True):
        out = []
        for a in angles:
            v = [r[key] for r in rows if r["angle"] == a and r["method"] == method
                 and key in r and (r["success"] or not ok_only)]
            out.append(np.median(np.abs(v)) if v else np.nan)
        return out

    styles = {"manual": ("tab:blue", f"manual clicks (sigma {args.click_sigma} px)"),
              "auto": ("tab:orange", "automatic + sub-pixel refinement"),
              "auto_raw": ("tab:grey", "automatic, no refinement")}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for m, (c, lab) in styles.items():
        axes[0, 0].plot(angles, series(m, "corner_err_px"), "o-", color=c, label=lab)
        axes[0, 1].plot(angles, series(m, "rect_err_mm"), "o-", color=c, label=lab)
        sr = [100 * np.mean([r["success"] for r in rows if r["angle"] == a and r["method"] == m]) for a in angles]
        axes[1, 1].plot(angles, sr, "o-", color=c, label=lab)
    axes[1, 0].plot(angles, series("auto", "aspect_err_pct_K"), "o-", color="tab:orange", label="auto corners, K known")
    axes[1, 0].plot(angles, series("auto", "aspect_err_pct_noK"), "s--", color="tab:red",
                    label="auto corners, focal estimated")
    axes[1, 0].plot(angles, series("manual", "aspect_err_pct_K"), "o-", color="tab:blue", label="manual corners, K known")
    titles = [("Corner error", "median error (px)"), ("Rectification error on the page", "median error (mm)"),
              ("Aspect-ratio error (page size unknown)", "median |error| (%)"), ("Detection success", "corners within 5 px (%)")]
    for ax, (t, yl) in zip(axes.ravel(), titles):
        ax.set(title=t, xlabel="viewing angle (degrees from straight on)", ylabel=yl)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Homography rectification of an A4 page vs viewing angle (synthetic, %d photos per angle)" % trials)
    fig.tight_layout()
    fig.savefig(RESULTS / "angle_sweep.png", dpi=150)

    print(f"\n{'angle':>5} | {'corner px (man/auto/raw)':>26} | {'rect mm (man/auto/raw)':>24} | aspect % auto(K/noK)")
    for i, a in enumerate(angles):
        cp = [series(m, "corner_err_px")[i] for m in styles]
        rm = [series(m, "rect_err_mm")[i] for m in styles]
        print(f"{a:5d} | {cp[0]:7.2f} {cp[1]:7.2f} {cp[2]:7.2f}    | {rm[0]:6.2f} {rm[1]:6.2f} {rm[2]:6.2f}      | "
              f"{series('auto', 'aspect_err_pct_K')[i]:5.2f} {series('auto', 'aspect_err_pct_noK')[i]:6.2f}")
    wrong = [r for r in rows if r["method"] == "auto" and r.get("order_ok") is False]
    print(f"automatic corners labelled in the wrong order (page orientation): {len(wrong)} photos")
    print("saved", RESULTS / "angle_sweep.png")


if __name__ == "__main__":
    main()
