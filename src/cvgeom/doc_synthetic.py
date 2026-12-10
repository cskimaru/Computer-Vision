"""Test sheet and synthetic photos of it, with an exactly known homography.

The test sheet is an A4 page with ArUco markers at known positions (in millimetres) and
some text-like clutter. Printed, it gives ground truth for real photos: every marker corner
is a point whose page position is known, so the true homography of each photo can be found
from dozens of points, much more precisely than by clicking four page corners.

Rendered, it gives synthetic photos from any viewing angle, where the homography is known
exactly. Page coordinates: X to the right, Y down, in mm, origin at the top-left corner.
"""
import numpy as np

from .synthetic import look_at

A4 = (210.0, 297.0)
MARKER_MM = 25.0
# top-left corners (mm) of the markers; ids 0..7
MARKER_POS = [(20, 20), (165, 20), (20, 252), (165, 252), (92.5, 60), (92.5, 210), (20, 136), (165, 136)]
ARUCO_DICT = "DICT_4X4_50"


def marker_corners_mm():
    """Dict id -> 4 x 2 corners (TL, TR, BR, BL) of each marker on the page, in mm."""
    s = MARKER_MM
    return {i: np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)
            for i, (x, y) in enumerate(MARKER_POS)}


def page_corners_mm(size=A4):
    w, h = size
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], float)


def check_grid_mm(size=A4, nx=7, ny=9, margin=15.0):
    """A grid of page points used to measure the rectification error."""
    w, h = size
    xs, ys = np.linspace(margin, w - margin, nx), np.linspace(margin, h - margin, ny)
    return np.array([(x, y) for y in ys for x in xs], float)


def make_sheet(px_per_mm=4.0, seed=0, with_clutter=True):
    """Draw the test sheet as a greyscale image (white page, black markers)."""
    import cv2

    rng = np.random.default_rng(seed)
    W, H = int(A4[0] * px_per_mm), int(A4[1] * px_per_mm)
    img = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    side = int(round(MARKER_MM * px_per_mm))
    for i, (x, y) in enumerate(MARKER_POS):
        m = cv2.aruco.generateImageMarker(d, i, side)
        x0, y0 = int(round(x * px_per_mm)), int(round(y * px_per_mm))
        img[y0:y0 + side, x0:x0 + side] = m
    if with_clutter:  # "text lines" so the page looks like a document
        for y in np.arange(95, 200, 6.0):
            x = 20.0
            while x < 185:
                wlen = rng.uniform(4, 16)
                in_marker = any(mx - 3 < x + wlen and x < mx + MARKER_MM + 3 and my - 3 < y + 2.2
                                and y < my + MARKER_MM + 3 for mx, my in MARKER_POS)
                if not in_marker:
                    p1 = (int(x * px_per_mm), int(y * px_per_mm))
                    p2 = (int(min(x + wlen, 190) * px_per_mm), int((y + 2.2) * px_per_mm))
                    cv2.rectangle(img, p1, p2, int(rng.uniform(40, 110)), -1)
                x += wlen + rng.uniform(2, 4)
    # scale bar (to check the print is 100 %): 150 mm long
    y = int(287 * px_per_mm)
    cv2.line(img, (int(30 * px_per_mm), y), (int(180 * px_per_mm), y), 0, max(1, int(px_per_mm / 2)))
    cv2.putText(img, "150 mm - print at 100 % (actual size)", (int(55 * px_per_mm), y - int(2 * px_per_mm)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.18 * px_per_mm, 0, max(1, int(px_per_mm / 3)), cv2.LINE_AA)
    return img


def camera_for_angle(angle_deg, yaw_deg=0.0, roll_deg=0.0, width=1280, height=960, focal=1100.0,
                     fill=0.6, size=A4):
    """A camera looking at the page centre, tilted `angle_deg` away from the page normal.

    The distance is chosen so the page fills about `fill` of the image height when frontal.
    yaw turns the direction of the tilt around the page normal; roll turns the camera on its axis.
    Returns (K, R, C) with R world->camera and C the camera centre in page coordinates (mm).
    """
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    D = focal * size[1] / (fill * height)
    a, y = np.radians(angle_deg), np.radians(yaw_deg)
    centre = np.array([size[0] / 2, size[1] / 2, 0.0])
    # page normal towards the camera is -Z (Z points into the table)
    offset = np.array([np.sin(a) * np.sin(y), np.sin(a) * np.cos(y), -np.cos(a)])
    C = centre + D * offset
    R = look_at(C, centre, up=(0.0, -1.0, 0.0))
    r = np.radians(roll_deg)
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1.0]])
    return K, Rz @ R, C


def page_homography(K, R, C):
    """True homography page (mm) -> image (px): H = K [r1 r2 t] with t = -R C."""
    t = -R @ C
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def render_photo(angle_deg, yaw_deg=0.0, roll_deg=0.0, seed=0, noise=3.0, blur=1.0,
                 width=1280, height=960, focal=1100.0, supersample=2):
    """A synthetic photo of the test sheet on a wooden-looking desk. Returns (bgr, H_true, K)."""
    import cv2

    rng = np.random.default_rng(seed)
    K, R, C = camera_for_angle(angle_deg, yaw_deg, roll_deg, width, height, focal)
    H = page_homography(K, R, C)

    ss = supersample
    o = (ss - 1) / 2.0                     # pixel-centre convention of cv2.resize(INTER_AREA)
    S = np.array([[ss, 0, o], [0, ss, o], [0, 0, 1.0]])
    # desk: smooth brown-grey texture with grain
    desk = rng.normal(0, 1, (height // 8 + 2, width // 8 + 2))
    desk = cv2.resize(desk, (width * ss, height * ss), interpolation=cv2.INTER_CUBIC)
    grain = np.sin(np.linspace(0, 60, width * ss))[None, :] * 6
    desk = np.clip(95 + 10 * desk + grain, 0, 255)

    px_per_mm = 4.0
    sheet = make_sheet(px_per_mm, seed=seed).astype(float)
    q = 0.5 / px_per_mm                    # sheet pixel i covers mm [i, i+1] / px_per_mm
    T = np.array([[1 / px_per_mm, 0, q], [0, 1 / px_per_mm, q], [0, 0, 1.0]])   # sheet px -> mm
    Hs = S @ H @ T
    warped = cv2.warpPerspective(sheet, Hs, (width * ss, height * ss), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones_like(sheet), Hs, (width * ss, height * ss), flags=cv2.INTER_LINEAR)
    # gentle light falloff across the page, like a desk lamp
    yy, xx = np.mgrid[0:height * ss, 0:width * ss]
    light = 0.85 + 0.15 * (1 - ((xx / (width * ss) - 0.3) ** 2 + (yy / (height * ss) - 0.2) ** 2))
    img = desk * (1 - mask) + warped * mask * light
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), H, K


def detect_markers(image):
    """Detected marker corners -> (page_mm N x 2, image_px N x 2) correspondences."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(d, params).detectMarkers(gray)
    known = marker_corners_mm()
    page, img = [], []
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in known:
                page.append(known[int(i)])
                img.append(c.reshape(4, 2))
    if not page:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(page), np.vstack(img).astype(float)
