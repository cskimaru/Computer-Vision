"""Automatic vanishing points: find straight edges, group them, intersect each group.

Pipeline
--------
1. `detect_segments`: straight line segments with OpenCV's Line Segment Detector (LSD).
   If LSD is missing, fall back to Canny edges + probabilistic Hough transform.
2. `ransac_vp`: pick two random segments, intersect their lines -> a candidate vanishing
   point. Count how many other segments point at it (the "inliers"). Keep the best.
3. `refine_vp`: least-squares vanishing point of all inliers (weighted by segment length).
4. `detect_vanishing_geometry`: vertical VP first (using near-vertical segments), then the
   two strongest horizontal directions among what is left. Their join is the horizon.

Everything is in homogeneous coordinates, so a vanishing point "at infinity" (lines that
stay parallel in the image) is handled the same way as a finite one.
"""
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# 1. line segments
# ---------------------------------------------------------------------------
def detect_segments(image, min_length_frac=0.03, use_lsd=True):
    """Return an (N, 4) array of segments x1, y1, x2, y2 in pixels."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    min_len = min_length_frac * float(np.hypot(*gray.shape[:2]))
    segs = None
    if use_lsd and hasattr(cv2, "createLineSegmentDetector"):
        try:
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
            found = lsd.detect(gray)[0]
            segs = np.zeros((0, 4)) if found is None else found.reshape(-1, 4)
        except cv2.error:          # some OpenCV builds ship LSD as a stub
            segs = None
    if segs is None:
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        found = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=60,
                                minLineLength=min_len, maxLineGap=5)
        segs = np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[length >= min_len]


def segment_lines(segs):
    """Homogeneous line of each segment, with (a, b) scaled to unit length."""
    p1 = np.c_[segs[:, :2], np.ones(len(segs))]
    p2 = np.c_[segs[:, 2:], np.ones(len(segs))]
    L = np.cross(p1, p2)
    return L / np.linalg.norm(L[:, :2], axis=1, keepdims=True)


def segment_angles_deg(segs):
    """Angle of each segment from the image's vertical axis, 0..90 degrees."""
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    return np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))


# ---------------------------------------------------------------------------
# 2. consistency of a segment with a vanishing point
# ---------------------------------------------------------------------------
def angular_error_deg(segs, vp):
    """Angle between each segment and the line from its midpoint to the vanishing point.

    Works for a finite vp and for one at infinity (w = 0), because the line from the
    midpoint m to vp is simply m x vp in homogeneous coordinates.
    """
    mid = np.c_[(segs[:, :2] + segs[:, 2:]) / 2, np.ones(len(segs))]
    to_vp = np.cross(mid, np.asarray(vp, float)[None, :])
    n1 = segment_lines(segs)[:, :2]
    n2 = to_vp[:, :2] / np.maximum(np.linalg.norm(to_vp[:, :2], axis=1, keepdims=True), 1e-12)
    cos = np.clip(np.abs(np.sum(n1 * n2, axis=1)), 0, 1)
    return np.degrees(np.arccos(cos))


# ---------------------------------------------------------------------------
# 3. RANSAC + least squares
# ---------------------------------------------------------------------------
def refine_vp(segs, scale):
    """Least-squares vanishing point of segments that should all meet in one point.

    Coordinates are divided by `scale` first (Hartley's normalisation idea), so the SVD
    is well conditioned, then the answer is scaled back. Long segments get more weight.
    """
    s = segs / scale
    L = segment_lines(s)
    w = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    _, _, Vt = np.linalg.svd(L * w[:, None])
    v = Vt[-1]
    v = np.array([v[0] * scale, v[1] * scale, v[2]])
    return v / np.linalg.norm(v)


def ransac_vp(segs, thresh_deg=1.5, iters=1500, seed=0, scale=1000.0):
    """Find the vanishing point that the most segments (by total length) agree with."""
    rng = np.random.default_rng(seed)
    n = len(segs)
    if n < 2:
        return None, np.zeros(n, bool)
    L = segment_lines(segs / scale)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    prob = length / length.sum()
    best_score, best_in = -1.0, None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False, p=prob)
        v = np.cross(L[i], L[j])
        if np.linalg.norm(v) < 1e-12:
            continue
        v = np.array([v[0] * scale, v[1] * scale, v[2]])
        inl = angular_error_deg(segs, v) < thresh_deg
        score = length[inl].sum()
        if score > best_score:
            best_score, best_in = score, inl
    if best_in is None or best_in.sum() < 2:
        return None, np.zeros(n, bool)
    v = refine_vp(segs[best_in], scale)
    inl = angular_error_deg(segs, v) < thresh_deg      # one re-estimation round
    if inl.sum() >= 2:
        v = refine_vp(segs[inl], scale)
    return v, inl


# ---------------------------------------------------------------------------
# 4. the full vanishing geometry of a photo
# ---------------------------------------------------------------------------
@dataclass
class VanishingGeometry:
    vz: np.ndarray                 # vertical vanishing point (homogeneous)
    vh1: np.ndarray                # horizontal vanishing points (homogeneous)
    vh2: np.ndarray
    horizon: np.ndarray            # vanishing line of the ground = vh1 x vh2
    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # 0=z,1=h1,2=h2,-1=none


def detect_vanishing_geometry(image, vertical_tol_deg=30.0, thresh_deg=1.5,
                              min_length_frac=0.03, seed=0, segments=None):
    """Find the vertical VP, two horizontal VPs and the horizon in one photo.

    Assumption (stated in the report): the photo is roughly upright, so vertical scene
    edges are within `vertical_tol_deg` of the image's vertical axis.
    """
    h, w = image.shape[:2]
    scale = float(max(h, w))
    segs = detect_segments(image, min_length_frac) if segments is None else np.asarray(segments, float)
    labels = -np.ones(len(segs), int)

    near_vertical = segment_angles_deg(segs) < vertical_tol_deg
    vz, inl_z = ransac_vp(segs[near_vertical], thresh_deg, seed=seed, scale=scale)
    if vz is None:
        raise RuntimeError("Could not find enough vertical edges for the vertical vanishing point.")
    idx = np.flatnonzero(near_vertical)[inl_z]
    # also take any other segment that agrees with vz
    labels[angular_error_deg(segs, vz) < thresh_deg] = 0
    labels[idx] = 0

    rest = labels == -1
    found = []
    for k in (1, 2):
        cand = np.flatnonzero(rest & (segment_angles_deg(segs) > 10))
        v, inl = ransac_vp(segs[cand], thresh_deg, seed=seed + k, scale=scale)
        if v is None:
            raise RuntimeError("Could not find two horizontal directions on the ground plane.")
        labels[cand[inl]] = k
        rest = labels == -1
        found.append(v)

    vh1, vh2 = found
    # order horizontal VPs left-to-right for stable output
    if _x_of(vh1) > _x_of(vh2):
        vh1, vh2 = vh2, vh1
        labels = np.where(labels == 1, 2, np.where(labels == 2, 1, labels))
    horizon = np.cross(vh1, vh2)
    # orient the vertical VP and horizon consistently (cosmetic; the formulas use abs())
    return VanishingGeometry(vz, vh1, vh2, horizon, segs, labels)


def geometry_from_manual_lines(vertical, ground_1, ground_2):
    """Vanishing geometry from hand-drawn segments (for the manual-vs-automatic ablation).

    Each argument is a list of ((x1, y1), (x2, y2)) segments that are parallel in 3D.
    """
    groups = [np.array([[*a, *b] for a, b in g], float) for g in (vertical, ground_1, ground_2)]
    scale = float(max(np.abs(np.vstack(groups)).max(), 1.0))
    vz, vh1, vh2 = (refine_vp(g, scale) for g in groups)
    segs = np.vstack(groups)
    labels = np.concatenate([np.full(len(g), k) for k, g in enumerate(groups)])
    return VanishingGeometry(vz, vh1, vh2, np.cross(vh1, vh2), segs, labels)


def _x_of(v):
    return v[0] / v[2] if abs(v[2]) > 1e-12 else np.sign(v[0]) * np.inf


def vp_angle_error_deg(v_est, v_true, K):
    """Angle between the 3D directions of two vanishing points, given intrinsics K.

    This is the standard way to score vanishing points (e.g. on the York Urban dataset):
    the direction of a VP is d = K^-1 v.
    """
    Ki = np.linalg.inv(K)
    a, b = Ki @ np.asarray(v_est, float), Ki @ np.asarray(v_true, float)
    cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos, 0, 1))))


def horizon_error_px(l_est, l_true, width, height):
    """Largest vertical gap between two horizon lines across the image width (pixels)."""
    gaps = []
    for x in (0.0, float(width)):
        ys = [-(l[0] * x + l[2]) / l[1] for l in (np.asarray(l_est, float), np.asarray(l_true, float))]
        gaps.append(abs(ys[0] - ys[1]))
    return float(max(gaps))
