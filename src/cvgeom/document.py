"""Find a flat rectangular document in a photo and rectify it.

1. `detect_corners`: the page is usually the biggest bright quadrilateral. Threshold
   (Otsu) and edge (Canny) masks both give candidate outlines; approxPolyDP reduces each
   outline to a polygon and we keep the largest convex one with four corners.
2. `refine_corners`: the polygon's corners are only as good as one contour pixel. Fit a
   straight line to each side's edge pixels (in homogeneous coordinates, a 3-vector) and
   intersect neighbouring sides (cross product) to get sub-pixel corners.
3. `aspect_ratio`: the true width/height of the page, from the photo alone, using the
   camera intrinsics K (or estimating the focal length from the page itself).
4. `rectify`: homography from the corners to an upright rectangle, then warp.
"""
import numpy as np

from . import homography as hm


def order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left (image coordinates)."""
    pts = np.asarray(pts, float).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                 # clockwise in image coords (y down)
    start = np.argmin(pts.sum(axis=1))         # top-left has the smallest x + y
    return np.roll(pts, -start, axis=0)


def _candidate_masks(gray):
    import cv2

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    return [otsu, edges]


def detect_corners(image, min_area_frac=0.05, refine=True):
    """Four page corners (TL, TR, BR, BL) as a 4 x 2 array, or None if no page is found."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    best, best_area = None, min_area_frac * h * w
    for mask in _candidate_masks(gray):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            peri = cv2.arcLength(cnt, True)
            for eps in (0.01, 0.02, 0.03, 0.05):
                poly = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(poly) == 4 and cv2.isContourConvex(poly):
                    area = cv2.contourArea(poly)
                    if area > best_area:
                        best, best_area = poly.reshape(4, 2).astype(float), area
                    break
    if best is None:
        return None
    corners = order_corners(best)
    if refine:
        corners = refine_corners(gray, corners)
    return corners


def refine_corners(gray, corners, band=4.0, trim=0.12):
    """Sub-pixel corners: fit a line to each side's strongest edge pixels, intersect neighbours.

    For each side we look at gradient-magnitude pixels within `band` px of the rough side,
    ignore the `trim` fraction near both ends (corners are rounded and noisy), and fit a
    line by weighted total least squares. Each corner is the cross product of its two lines.
    """
    import cv2

    g = gray.astype(float)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    h, w = g.shape
    lines = []
    for i in range(4):
        p, q = corners[i], corners[(i + 1) % 4]
        d = q - p
        L = np.linalg.norm(d)
        if L < 10:
            return corners
        u, n = d / L, np.array([-d[1], d[0]]) / L
        ts = np.linspace(trim * L, (1 - trim) * L, max(int(L * (1 - 2 * trim)), 2))
        ss = np.arange(-band, band + 0.5, 0.5)
        P = p + ts[:, None, None] * u + ss[None, :, None] * n      # sample grid along the side
        xi = np.clip(np.round(P[..., 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(P[..., 1]).astype(int), 0, h - 1)
        m = mag[yi, xi]
        # sub-pixel edge position across the side: weighted centre of the gradient peak
        wts = np.maximum(m - 0.5 * m.max(axis=1, keepdims=True), 0)
        ok = wts.sum(axis=1) > 0
        if ok.sum() < 5:
            return corners
        s_hat = (wts[ok] * ss).sum(axis=1) / wts[ok].sum(axis=1)
        pts = p + ts[ok, None] * u + s_hat[:, None] * n
        c = pts.mean(axis=0)
        _, _, Vt = np.linalg.svd(pts - c)
        normal = Vt[-1]
        lines.append(np.array([normal[0], normal[1], -normal @ c]))
    out = []
    for i in range(4):
        x = np.cross(lines[i - 1], lines[i])
        if abs(x[2]) < 1e-12:
            return corners
        out.append(x[:2] / x[2])
    out = np.array(out)
    if np.max(np.linalg.norm(out - corners, axis=1)) > 3 * band:   # refinement went wrong
        return corners
    return out


def focal_from_rectangle(corners, principal_point):
    """Estimate the focal length (pixels) from one imaged rectangle (Zhang & He 2007).

    The two side directions of a rectangle are perpendicular in 3D. With square pixels and
    a known principal point, that single constraint fixes f. Returns None when it cannot,
    e.g. a frontal view or tilt about only one axis (then a vanishing point is at infinity).
    """
    H = hm.dlt(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float),
               np.asarray(corners, float) - np.asarray(principal_point, float))
    h1, h2 = H[:, 0], H[:, 1]
    den = h1[2] * h2[2]
    if abs(den) < 1e-12 * np.linalg.norm(h1) * np.linalg.norm(h2):
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
    return float(np.sqrt(f2)) if f2 > 0 else None


def aspect_ratio(corners, K=None, image_size=None):
    """Height / width of the real rectangle, from its 4 image corners (TL, TR, BR, BL).

    The homography from the unit square to the image is H = K [w r1, h r2, t] (up to scale),
    so the ratio of the lengths of the first two columns of K^-1 H is h / w.
    Without K we assume the principal point is the image centre and estimate f.
    Falls back to the average side lengths in the image if no focal length can be found.
    """
    corners = np.asarray(corners, float)
    if K is None and image_size is not None:
        pp = np.array(image_size, float) / 2
        f = focal_from_rectangle(corners, pp)
        if f is not None:
            K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]])
    if K is None:
        tl, tr, br, bl = corners
        w = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
        h = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
        return float(h / w)
    H = hm.dlt(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), corners)
    M = np.linalg.inv(K) @ H
    return float(np.linalg.norm(M[:, 1]) / np.linalg.norm(M[:, 0]))


def rectify(image, corners, size_mm=None, px_per_mm=3.0, aspect=None, width_px=800,
            method="dlt"):
    """Warp the page to an upright rectangle. Returns (rectified image, H image->output).

    size_mm: (width, height) of the real page if known, e.g. (210, 297) for A4 portrait.
    Otherwise `aspect` (height/width) sets the shape, with the output `width_px` wide.
    method: "dlt" (our own DLT + our own warp) or "opencv" (findHomography + warpPerspective).
    """
    if size_mm is not None:
        W, Hh = int(round(size_mm[0] * px_per_mm)), int(round(size_mm[1] * px_per_mm))
    else:
        a = aspect if aspect is not None else aspect_ratio(corners, image_size=image.shape[1::-1])
        W, Hh = width_px, int(round(width_px * a))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, Hh - 1], [0, Hh - 1]], float)
    if method == "opencv":
        import cv2

        H, _ = cv2.findHomography(np.asarray(corners, np.float64), dst, 0)
        return cv2.warpPerspective(image, H, (W, Hh), flags=cv2.INTER_LINEAR), H
    H = hm.dlt(corners, dst)
    return hm.warp(image, H, (W, Hh)), H
