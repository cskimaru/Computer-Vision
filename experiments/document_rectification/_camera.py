"""Load the camera intrinsics: camera.json from calibrate.py, else a guess from the field of view."""
import json

import numpy as np

from _paths import DATA


def load_camera(image_size, hfov_deg=None):
    """Return (K, dist, source). K is rescaled if the photo size differs from the calibration size."""
    f = DATA / "camera.json"
    if f.exists() and hfov_deg is None:
        cam = json.loads(f.read_text())
        K = np.array(cam["K"], float)
        cw, ch = cam["image_size"]
        w, h = image_size
        if (cw, ch) == (h, w):                 # photo is rotated 90 degrees vs calibration
            K = np.array([[K[1, 1], 0, K[1, 2]], [0, K[0, 0], K[0, 2]], [0, 0, 1]])
            cw, ch = ch, cw
        s = w / cw
        K[:2] *= s
        return K, np.array(cam["dist"], float), "calibration"
    w, h = image_size
    fpx = (w / 2) / np.tan(np.radians(hfov_deg or 70.0) / 2)
    return np.array([[fpx, 0, w / 2], [0, fpx, h / 2], [0, 0, 1.0]]), None, f"guess (hfov {hfov_deg or 70} deg)"
