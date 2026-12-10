"""Rectify one photo of a document and save the result.

    python experiments/document_rectification/rectify.py photo.jpg
    python experiments/document_rectification/rectify.py photo.jpg --a4 --method opencv
    python experiments/document_rectification/rectify.py photo.jpg --corners photo.corners.json

Corners come from the automatic detector unless --corners gives a clicked set.
--a4 uses the known A4 size for the output; otherwise the aspect ratio is recovered from
the photo (with camera.json if you calibrated, else by estimating the focal length).
Saves <name>_rectified.png and <name>_overlay.png in results/document_rectification/.
"""
import argparse
import json
import pathlib

import cv2
import numpy as np

from _camera import load_camera
from _paths import RESULTS
from cvgeom import doc_synthetic as ds
from cvgeom import document as dc
from cvgeom import homography as hm


def draw_quad(img, corners, colour=(0, 140, 255)):
    out = img.copy()
    pts = np.round(corners).astype(np.int32)
    cv2.polylines(out, [pts], True, colour, 3, cv2.LINE_AA)
    for (x, y), name in zip(pts, ["TL", "TR", "BR", "BL"]):
        cv2.circle(out, (int(x), int(y)), 8, colour, -1, cv2.LINE_AA)
        cv2.putText(out, name, (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--corners", help="JSON from annotate_corners.py")
    ap.add_argument("--a4", action="store_true", help="output at the real A4 size")
    ap.add_argument("--method", choices=["dlt", "opencv"], default="dlt")
    ap.add_argument("--hfov", type=float, default=None, help="guess K from this field of view")
    args = ap.parse_args()

    path = pathlib.Path(args.image)
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit("could not read the image")
    K, dist, src = load_camera((img.shape[1], img.shape[0]), args.hfov)
    if dist is not None and np.any(dist):
        img = cv2.undistort(img, K, dist)

    if args.corners:
        corners = dc.order_corners(json.loads(pathlib.Path(args.corners).read_text())["corners"])
    else:
        corners = dc.detect_corners(img)
        if corners is None:
            raise SystemExit("no page found: try --corners with clicked corners")

    a_K = dc.aspect_ratio(corners, K)
    a_f = dc.aspect_ratio(corners, image_size=(img.shape[1], img.shape[0]))
    H_page = hm.dlt(ds.page_corners_mm(), corners)
    print(f"camera: {src}")
    print(f"viewing angle: {hm.viewing_angle_deg(H_page, K):.1f} deg (from corners, assumes the page is A4)")
    print(f"aspect ratio h/w: {a_K:.4f} with K, {a_f:.4f} with estimated focal (A4 = {297 / 210:.4f})")

    rect, _ = dc.rectify(img, corners, size_mm=ds.A4 if args.a4 else None, aspect=a_K, method=args.method)
    cv2.imwrite(str(RESULTS / f"{path.stem}_rectified.png"), rect)
    cv2.imwrite(str(RESULTS / f"{path.stem}_overlay.png"), draw_quad(img, corners))
    print("saved", RESULTS / f"{path.stem}_rectified.png")


if __name__ == "__main__":
    main()
