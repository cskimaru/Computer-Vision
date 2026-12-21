"""Marker reprojection error: how far off is the rectified page, in millimetres?

This is the main accuracy measure of the document-rectification experiment.

The idea
--------
The printed test sheet has 8 ArUco markers. Each marker has 4 corners, so there are 32
points whose positions on the page (X_i, Y_i) in mm are known from the design of the sheet.

For one photo:
  1. Estimate the homography H (page mm -> image px) from the 4 PAGE corners only, found
     either by clicking (manual) or by the detector (automatic). The markers are not used.
  2. Find the markers in the photo (ArUco detector): pixel positions (u_i, v_i).
  3. Map every marker point back onto the page with the inverse homography:
         (x, y, w) = H^-1 (u_i, v_i, 1),     (X^_i, Y^_i) = (x / w, y / w)      [mm]
  4. The error of point i is the distance on the page between where H puts it and where it
     really is:
         e_i = sqrt((X^_i - X_i)^2 + (Y^_i - Y_i)^2)        [mm]
     Report the mean and the maximum over the 32 points.

Because the markers play no part in estimating H, this is an honest test: a perfect H gives
e_i close to 0 (only the marker detector's own sub-pixel error is left), and any error in the
4 corners shows up as millimetres on the page.
"""
import numpy as np

from . import doc_synthetic as ds
from . import homography as hm


def orient_corners(corners, marker_px_by_id):
    """Relabel 4 page corners so that index 0 is the page's real top-left.

    Corner ordering from the image alone (smallest x + y = top-left) fails when the page is
    turned in the photo. The page's top-left is the corner nearest marker 0, so we cyclically
    shift the labels until corner 0 is the one nearest that marker. (If marker 0 is not
    visible we use the nearest of the other corner markers.) This only fixes the labels;
    it does not move any corner.
    Returns (corners, shift) where shift is how many places the labels were rotated.
    """
    corners = np.asarray(corners, float).reshape(4, 2)
    # page corner index nearest to each corner marker: 0 = TL, 1 = TR, 3 = BL, 2 = BR
    corner_marker = {0: 0, 1: 1, 2: 3, 3: 2}         # marker id -> page corner index
    for mid, page_idx in corner_marker.items():
        if mid in marker_px_by_id:
            centre = marker_px_by_id[mid].mean(axis=0)
            nearest = int(np.argmin(np.linalg.norm(corners - centre, axis=1)))
            shift = (nearest - page_idx) % 4
            return np.roll(corners, -shift, axis=0), shift
    return corners, 0


def detect_markers_by_id(image):
    """ArUco markers in a photo: dict id -> 4 x 2 pixel corners (TL, TR, BR, BL)."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ds.ARUCO_DICT))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(d, params).detectMarkers(gray)
    known = ds.marker_corners_mm()
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in known:
                out[int(i)] = c.reshape(4, 2).astype(float)
    return out


def homography_from_corners(corners_px, size_mm=ds.A4, method="dlt"):
    """H (page mm -> image px) from the 4 page corners TL, TR, BR, BL.

    method "dlt": our own DLT (cvgeom.homography.dlt, written out by hand).
    method "opencv": cv2.getPerspectiveTransform, used to check ours.
    """
    page = ds.page_corners_mm(size_mm)
    if method == "opencv":
        import cv2

        H = cv2.getPerspectiveTransform(page.astype(np.float32), np.asarray(corners_px, np.float32))
        return H / H[2, 2]
    return hm.dlt(page, corners_px)


def marker_errors_mm(H, marker_px_by_id):
    """Per-point error on the page (mm): ||H^-1 (u_i, v_i) - (X_i, Y_i)|| for every marker corner.

    Returns (errors, ids) with one entry per marker corner point (4 per marker).
    """
    known = ds.marker_corners_mm()
    Hinv = np.linalg.inv(H)
    errs, ids = [], []
    for mid, px in sorted(marker_px_by_id.items()):
        back = hm.apply(Hinv, px)                  # image px -> page mm (divides by w)
        errs.extend(np.linalg.norm(back - known[mid], axis=1))
        ids.extend([mid] * 4)
    return np.asarray(errs), np.asarray(ids)


def evaluate_photo(corners_px, marker_px_by_id, size_mm=ds.A4):
    """Everything we report for one photo and one corner method.

    Returns a dict: mean and max marker error (mm) with our DLT, the same with OpenCV's
    homography, and how far apart the two homographies put the marker points (mm).
    """
    corners, shift = orient_corners(corners_px, marker_px_by_id)
    H = homography_from_corners(corners, size_mm, "dlt")
    H_cv = homography_from_corners(corners, size_mm, "opencv")
    e, _ = marker_errors_mm(H, marker_px_by_id)
    e_cv, _ = marker_errors_mm(H_cv, marker_px_by_id)
    # same marker pixels, mapped through both homographies: how different are the answers?
    pts = np.vstack([px for _, px in sorted(marker_px_by_id.items())])
    diff = np.linalg.norm(hm.apply(np.linalg.inv(H), pts) - hm.apply(np.linalg.inv(H_cv), pts), axis=1)
    return {
        "n_markers": len(marker_px_by_id),
        "n_points": len(e),
        "mean_err_mm": float(e.mean()),
        "max_err_mm": float(e.max()),
        "mean_err_mm_opencv": float(e_cv.mean()),
        "max_err_mm_opencv": float(e_cv.max()),
        "dlt_vs_opencv_mm": float(diff.max()),
        "label_shift": int(shift),
        "corners": corners,
        "H": H,
    }
