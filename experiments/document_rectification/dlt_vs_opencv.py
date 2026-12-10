"""Check our hand-written DLT and warp against OpenCV, and test Hartley normalisation.

    python experiments/document_rectification/dlt_vs_opencv.py
"""
import time

import cv2
import numpy as np

import _paths  # noqa: F401  (adds src/ to the path)
from cvgeom import doc_synthetic as ds
from cvgeom import document as dc
from cvgeom import homography as hm


def main():
    img, H_true, _ = ds.render_photo(45, 20, 5, seed=1)
    corners = dc.detect_corners(img)
    page = ds.page_corners_mm()
    grid = ds.check_grid_mm()

    H_ours = hm.dlt(page, corners)
    H_cv, _ = cv2.findHomography(page, corners, 0)
    H_cv /= H_cv[2, 2]
    print("max |H_ours - H_opencv| (relative):", np.max(np.abs(H_ours - H_cv) / np.abs(H_cv).max()))

    # Normalisation matters most when there are many noisy points (here: 63 grid points + 1 px noise)
    rng = np.random.default_rng(0)
    errs = {"normalised": [], "not normalised": [], "opencv": []}
    for _ in range(200):
        noisy = hm.apply(H_true, grid) + rng.normal(0, 1.0, (len(grid), 2))
        for name, H in (("normalised", hm.dlt(grid, noisy)), ("not normalised", hm.dlt(grid, noisy, normalise=False)),
                        ("opencv", cv2.findHomography(grid, noisy, 0)[0])):
            errs[name].append(np.mean(np.linalg.norm(hm.apply(H, grid) - hm.apply(H_true, grid), axis=1)))
    for k, v in errs.items():
        print(f"63 noisy points, {k:>15}: mean error vs true H = {np.mean(v):.4f} px")
    print("(In double precision and with coordinates in the hundreds, normalisation changes little;\n"
          " Hartley's argument is about conditioning, which matters more with float32 or extreme coordinates.)")

    size = (630, 891)
    dst = np.array([[0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1], [0, size[1] - 1]], float)
    H = hm.dlt(corners, dst)
    cv2.warpPerspective(img, H, size)        # first call loads OpenCV's code: do not time it
    t0 = time.perf_counter()
    ours = hm.warp(img, H, size)
    t1 = time.perf_counter()
    theirs = cv2.warpPerspective(img, H, size)
    t2 = time.perf_counter()
    diff = np.abs(ours.astype(int) - theirs.astype(int))
    print(f"warp: ours {1000 * (t1 - t0):.0f} ms, OpenCV {1000 * (t2 - t1):.1f} ms, "
          f"mean pixel difference {diff.mean():.3f} grey levels, max {diff.max()}")


if __name__ == "__main__":
    main()
