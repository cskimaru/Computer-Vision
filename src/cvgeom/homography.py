"""Homographies: estimate one from point pairs, apply it, warp an image with it.

A homography H is a 3x3 matrix that maps points of one plane to another in homogeneous
coordinates:  x' ~ H x   ("~" means "equal up to scale").  Typical uses in this course:
  * a flat page and its photo,
  * the floor and its image (bird's-eye view),
  * two photos taken by a camera that only rotates.

H has 9 numbers but scale does not matter, so 8 degrees of freedom: 4 point pairs (each gives
2 equations) are enough. With more pairs we solve in the least-squares sense.

The Direct Linear Transform (DLT)
---------------------------------
From x' ~ H x we know x' x (H x) = 0 (the cross product of parallel vectors is zero).
Writing h as the 9 entries of H stacked in a column, each pair gives two linear equations
A_i h = 0. Stack all of them into A (2N x 9) and take the h that makes ||A h|| smallest with
||h|| = 1: the last right-singular vector of A.

Hartley's normalisation: before the DLT, move each point set so its centre is at the origin
and its average distance from the origin is sqrt(2). Without this, pixel values (hundreds)
and 1s are mixed in the same matrix and the answer gets much less accurate.
"""
import numpy as np


def to_h(pts):
    pts = np.asarray(pts, float)
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply(H, pts):
    """Map N x 2 points through H and return N x 2 points."""
    x = to_h(np.atleast_2d(pts)) @ np.asarray(H, float).T
    return x[:, :2] / x[:, 2:3]


def normalising_transform(pts):
    """Similarity T so the points T x have centroid 0 and mean distance sqrt(2)."""
    pts = np.asarray(pts, float)
    c = pts.mean(axis=0)
    d = np.mean(np.linalg.norm(pts - c, axis=1))
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt(src, dst, normalise=True):
    """Homography H with dst ~ H src, from N >= 4 point pairs (N x 2 each).

    Written out by hand (no OpenCV) so every step of the lecture is visible.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching point pairs")
    if normalise:
        T1, T2 = normalising_transform(src), normalising_transform(dst)
        s, d = apply(T1, src), apply(T2, dst)
    else:
        T1 = T2 = np.eye(3)
        s, d = src, dst

    rows = []
    for (x, y), (u, v) in zip(s, d):
        # two rows of  x' x (H x) = 0  for x = (x, y, 1), x' = (u, v, 1)
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
    A = np.asarray(rows)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T2) @ Hn @ T1          # undo the normalisation
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)


def reprojection_error(H, src, dst):
    """Distance (in dst units) between H src and dst, per point."""
    return np.linalg.norm(apply(H, src) - np.asarray(dst, float), axis=1)


def symmetric_transfer_error(H, src, dst):
    """Error measured in both images: ||dst - H src|| and ||src - H^-1 dst||, per point."""
    return 0.5 * (reprojection_error(H, src, dst) + reprojection_error(np.linalg.inv(H), dst, src))


def warp(image, H, out_size):
    """Warp `image` with H into an image of size (width, height), by inverse mapping.

    For every OUTPUT pixel p we ask "where did it come from?": q = H^-1 p in the input image,
    then read the input there with bilinear interpolation. (Mapping input -> output instead
    would leave holes.) This is what cv2.warpPerspective does, written in NumPy.
    """
    w, h = out_size
    Hi = np.linalg.inv(H)
    ys, xs = np.mgrid[0:h, 0:w]
    q = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]) .astype(float)
    src = Hi @ q
    sx, sy = src[0] / src[2], src[1] / src[2]

    img = image.astype(float)
    if img.ndim == 2:
        img = img[:, :, None]
    H_in, W_in = img.shape[:2]
    inside = (sx >= 0) & (sy >= 0) & (sx <= W_in - 1) & (sy <= H_in - 1)
    x0c = np.clip(np.floor(sx).astype(int), 0, W_in - 2)     # left/top neighbour
    y0c = np.clip(np.floor(sy).astype(int), 0, H_in - 2)
    fx, fy = (sx - x0c)[:, None], (sy - y0c)[:, None]          # weights of the right/bottom neighbour
    top = img[y0c, x0c] * (1 - fx) + img[y0c, x0c + 1] * fx
    bot = img[y0c + 1, x0c] * (1 - fx) + img[y0c + 1, x0c + 1] * fx
    out = top * (1 - fy) + bot * fy
    out[~inside] = 0
    out = out.reshape(h, w, -1)
    if image.ndim == 2:
        out = out[:, :, 0]
    return np.clip(out + 0.5, 0, 255).astype(image.dtype)


def plane_pose(H, K):
    """Rotation and translation of a plane from its homography (plane coords -> image).

    For a plane Z = 0, a 3D point (X, Y, 0) projects as K [r1 r2 t] (X, Y, 1), so
    K^-1 H = lambda [r1 r2 t]. Scale so r1 has length 1, complete r3 = r1 x r2, and snap
    to the nearest true rotation with an SVD (Zhang 2000, camera calibration lecture).
    """
    M = np.linalg.inv(K) @ np.asarray(H, float)
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if M[2, 2] * lam < 0:           # the plane must be in front of the camera (t_z > 0)
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return R, t


def viewing_angle_deg(H, K):
    """Angle between the camera's optical axis and the plane's normal (0 = straight on)."""
    R, _ = plane_pose(H, K)
    return float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1))))
