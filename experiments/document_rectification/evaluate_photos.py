"""Score real photos of the printed test sheet, grouped by measured viewing angle.

    python experiments/document_rectification/evaluate_photos.py data/document_rectification/photos

For every photo:
  1. ground truth: detect the ArUco markers (32 points with known mm positions) and fit the
     true homography H_gt with our DLT; the true page corners are H_gt applied to the A4 corners
  2. the real viewing angle from H_gt and K (camera.json from calibrate.py, or --hfov guess)
  3. automatic corners (detector) and, if <photo>.corners.json exists, your clicked corners
  4. the same error measures as the synthetic angle sweep
Writes photos.csv, prints a table per angle group, and saves photos.png.
"""
import argparse
import csv
import json
import pathlib

import cv2
import matplotlib.pyplot as plt
import numpy as np

from _camera import load_camera
from _paths import RESULTS
from angle_sweep import evaluate
from cvgeom import doc_synthetic as ds
from cvgeom import document as dc
from cvgeom import homography as hm

BINS = [(0, 10, "frontal"), (10, 30, "slight"), (30, 50, "moderate"), (50, 90, "strong")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--hfov", type=float, default=None)
    args = ap.parse_args()

    rows = []
    files = sorted(p for p in pathlib.Path(args.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for f in files:
        img = cv2.imread(str(f))
        size = (img.shape[1], img.shape[0])
        K, dist, _ = load_camera(size, args.hfov)
        if dist is not None and np.any(dist):
            img = cv2.undistort(img, K, dist)
        page_pts, img_pts = ds.detect_markers(img)
        if len(page_pts) < 12:
            print(f"{f.name}: only {len(page_pts) // 4} markers found, skipped")
            continue
        H_gt = hm.dlt(page_pts, img_pts)
        fit = float(np.mean(hm.reprojection_error(H_gt, page_pts, img_pts)))
        angle = hm.viewing_angle_deg(H_gt, K)
        methods = {"auto": dc.detect_corners(img)}
        cj = f.with_suffix(".corners.json")
        if cj.exists():
            methods["manual"] = dc.order_corners(json.loads(cj.read_text())["corners"])
        for name, corners in methods.items():
            row = {"image": f.name, "method": name, "angle": round(angle, 1), "markers": len(page_pts) // 4,
                   "gt_fit_px": round(fit, 3)}
            if corners is None:
                row["success"] = False
            else:
                row.update({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in evaluate(H_gt, corners, K, size).items()})
            rows.append(row)
            print(row)
    if not rows:
        raise SystemExit("no usable photos")

    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(RESULTS / "photos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'group':>9} {'method':>7} {'n':>3} {'success':>8} {'corner px':>10} {'rect mm':>8} {'aspect %':>9}")
    for lo, hi, name in BINS:
        for m in ("manual", "auto"):
            sel = [r for r in rows if r["method"] == m and lo <= r["angle"] < hi]
            ok = [r for r in sel if r["success"]]
            if not sel:
                continue
            med = lambda k: np.median([abs(r[k]) for r in ok]) if ok else float("nan")  # noqa: E731
            print(f"{name:>9} {m:>7} {len(sel):3d} {100 * len(ok) / len(sel):7.0f}% {med('corner_err_px'):10.2f} "
                  f"{med('rect_err_mm'):8.2f} {med('aspect_err_pct_K'):9.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, c in (("manual", "tab:blue"), ("auto", "tab:orange")):
        sel = [r for r in rows if r["method"] == m and r["success"]]
        ax[0].scatter([r["angle"] for r in sel], [r["corner_err_px"] for r in sel], c=c, label=m)
        ax[1].scatter([r["angle"] for r in sel], [r["rect_err_mm"] for r in sel], c=c, label=m)
    ax[0].set(xlabel="measured viewing angle (deg)", ylabel="corner error (px)", title="Corner error")
    ax[1].set(xlabel="measured viewing angle (deg)", ylabel="rectification error (mm)", title="Rectification error")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "photos.png", dpi=150)
    print("saved", RESULTS / "photos.csv")


if __name__ == "__main__":
    main()
