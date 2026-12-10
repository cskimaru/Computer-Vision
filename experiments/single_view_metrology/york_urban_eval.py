"""Step 4: test the automatic vanishing points on a public benchmark (York Urban Dataset).

    python experiments/single_view_metrology/york_urban_eval.py path/to/YorkUrbanDB

York Urban (Denis, Elder & Estrada, ECCV 2008) has 102 indoor and outdoor images, each with
hand-labelled line segments grouped by their Manhattan direction. From those groups we build the
ground-truth vanishing points by least squares (in pixels, so no camera conventions are needed)
and compare them with what our detector finds on the raw image.

Scores: angle error of the vertical vanishing point (needs K, which York Urban gives), and the
horizon error in pixels. Download the dataset from the Elder Lab website and unzip it anywhere.

NOTE: this loader follows the dataset's documented layout (one folder per image with
<name>.jpg and <name>LinesAndVP.mat holding `lines` and `vp_association`). It has not been run
on the real files yet; if a key differs, the script prints the keys it found.
"""
import argparse
import csv
import pathlib

import cv2
import numpy as np
from scipy.io import loadmat

from _paths import RESULTS
from cvgeom import vp_detect as vd

# York Urban camera (from the dataset's cameraParameters.mat): focal 6.05317 mm,
# pixel size 0.00896875 mm, principal point (307.551, 251.454) px.
F_PX = 6.05317 / 0.00896875
K_YUD = np.array([[F_PX, 0, 307.551], [0, F_PX, 251.454], [0, 0, 1.0]])


def load_groups(mat_path):
    m = loadmat(str(mat_path))
    if "lines" not in m or "vp_association" not in m:
        raise KeyError(f"{mat_path.name}: keys are {[k for k in m if not k.startswith('__')]}")
    lines = np.asarray(m["lines"], float)
    if lines.shape[1] == 2:                       # stored as 2N x 2: start and end rows
        lines = lines.reshape(-1, 4)
    assoc = np.asarray(m["vp_association"]).ravel().astype(int)
    return {g: lines[assoc == g] for g in np.unique(assoc) if np.sum(assoc == g) >= 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()
    rows = []
    for d in sorted(p for p in pathlib.Path(args.root).iterdir() if p.is_dir()):
        jpg, mat = d / f"{d.name}.jpg", d / f"{d.name}LinesAndVP.mat"
        if not (jpg.exists() and mat.exists()):
            continue
        img = cv2.imread(str(jpg))
        groups = load_groups(mat)
        scale = float(max(img.shape[:2]))
        gt = {g: vd.refine_vp(s, scale) for g, s in groups.items()}
        # the ground-truth vertical group is the one whose segments are most vertical
        g_vert = min(groups, key=lambda g: np.median(vd.segment_angles_deg(groups[g])))
        horiz = [g for g in gt if g != g_vert]
        try:
            geom = vd.detect_vanishing_geometry(img)
        except RuntimeError as e:
            rows.append({"image": d.name, "status": f"failed: {e}"})
            continue
        row = {"image": d.name, "status": "ok",
               "vz_err_deg": round(vd.vp_angle_error_deg(geom.vz, gt[g_vert], K_YUD), 3)}
        if len(horiz) >= 2:
            h_true = np.cross(gt[horiz[0]], gt[horiz[1]])
            row["horizon_err_px"] = round(vd.horizon_error_px(geom.horizon, h_true, img.shape[1], img.shape[0]), 2)
        rows.append(row)
        print(row)

    ok = [r for r in rows if r["status"] == "ok"]
    if ok:
        vz = np.array([r["vz_err_deg"] for r in ok])
        hz = np.array([r["horizon_err_px"] for r in ok if "horizon_err_px" in r])
        print(f"\n{len(ok)}/{len(rows)} images processed")
        print(f"vertical VP error: median {np.median(vz):.2f} deg, share < 2 deg: {100 * np.mean(vz < 2):.0f}%")
        if len(hz):
            print(f"horizon error: median {np.median(hz):.1f} px, share < 10 px: {100 * np.mean(hz < 10):.0f}%")
    out = RESULTS / "york_urban.csv"
    with open(out, "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
