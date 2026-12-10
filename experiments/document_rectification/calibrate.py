"""Camera intrinsics K from checkerboard photos (camera model lecture, Zhang 2000).

    python experiments/document_rectification/calibrate.py data/document_rectification/calibration --cols 9 --rows 6 --square 25

--cols/--rows count the INNER corners of the checkerboard; --square is one square's side in mm.
Take 15-20 photos of the printed board from different angles with the SAME phone settings
(main 1x lens, no zoom) you use for the document photos. Saves camera.json with K and the
distortion coefficients, which rectify.py and evaluate_photos.py read.
"""
import argparse
import json
import pathlib

import cv2
import numpy as np

from _paths import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=25.0)
    args = ap.parse_args()

    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
    obj_pts, img_pts, size = [], [], None
    files = sorted(p for p in pathlib.Path(args.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows))
        if not ok:
            print("no board found in", f.name)
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj_pts.append(objp)
        img_pts.append(corners)
    if len(obj_pts) < 5:
        raise SystemExit("need at least 5 photos where the board was found")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"{len(obj_pts)} photos used, RMS reprojection error {rms:.3f} px")
    print("K =\n", np.round(K, 2))
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / "camera.json"
    out.write_text(json.dumps({"K": K.tolist(), "dist": dist.ravel().tolist(), "image_size": size,
                               "rms_px": rms}, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
