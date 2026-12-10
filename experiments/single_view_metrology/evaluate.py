"""Step 2: score the whole dataset, automatic vs manual vanishing points (the ablation).

    python experiments/single_view_metrology/evaluate.py data/single_view_metrology/photos
    python experiments/single_view_metrology/evaluate.py data/single_view_metrology/synthetic

For every *.json annotation in the folder:
  * mode "auto"   : vanishing points from detected lines
  * mode "manual" : vanishing points from your hand-drawn lines (if the file has them)
  * leave-one-out : every object with a tape-measured height is used once as the reference
Writes results/single_view_metrology/evaluation.csv and prints a summary table
(mean and median absolute relative error, and the share of measurements within 5 %).
"""
import argparse
import csv
import pathlib
import time

import cv2
import numpy as np

from _paths import RESULTS
from cvgeom import svm
from cvgeom import vp_detect as vd


def objects_with_truth(ann):
    ref = ann["reference"]
    objs = [{"name": ref["name"], "base": ref["base"], "top": ref["top"], "true_height": ref["height"]}]
    objs += [t for t in ann["targets"] if t.get("true_height")]
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--no-loo", action="store_true", help="only use the file's own reference object")
    args = ap.parse_args()

    rows, vp_rows = [], []
    files = sorted(pathlib.Path(args.folder).glob("*.json"))
    if not files:
        raise SystemExit("no annotation files found")
    for f in files:
        ann = svm.load_annotation(f)
        img = cv2.imread(str(pathlib.Path(ann["_dir"]) / ann["image"]))
        modes = ["auto"] + (["manual"] if ann.get("lines") else [])
        for mode in modes:
            t0 = time.perf_counter()
            try:
                geom = svm.vanishing_geometry(img, ann, mode)
            except RuntimeError as e:
                print(f"{f.name} [{mode}]: FAILED ({e})")
                continue
            t_vp = time.perf_counter() - t0
            if args.no_loo:
                res, _, _ = svm.measure_all(geom, ann["reference"],
                                            [t for t in ann["targets"] if t.get("true_height")])
                for r in res:
                    r["reference"] = ann["reference"]["name"]
            else:
                res = svm.leave_one_out(geom, objects_with_truth(ann))
            for r in res:
                rows.append({"image": f.stem, "mode": mode, "reference": r["reference"], "target": r["name"],
                             "true": r["true_height"], "estimate": round(r["height"], 2),
                             "rel_error_pct": round(r["rel_error_pct"], 3), "vp_seconds": round(t_vp, 3)})
            gt = ann.get("ground_truth")
            if gt and ann.get("K"):
                K = np.array(ann["K"])
                vp_rows.append({"image": f.stem, "mode": mode,
                                "vz_err_deg": vd.vp_angle_error_deg(geom.vz, gt["vp_z"], K),
                                "horizon_err_px": vd.horizon_error_px(geom.horizon, gt["horizon"],
                                                                      img.shape[1], img.shape[0])})

    out = RESULTS / "evaluation.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'mode':>8} {'n':>4} {'mean|e|%':>9} {'median|e|%':>11} {'within 5%':>10}")
    for mode in ("auto", "manual"):
        e = np.array([abs(r["rel_error_pct"]) for r in rows if r["mode"] == mode])
        if len(e):
            print(f"{mode:>8} {len(e):>4} {e.mean():9.2f} {np.median(e):11.2f} {100 * np.mean(e <= 5):9.0f}%")
    for v in vp_rows:
        print(f"{v['image']} [{v['mode']}]: vertical VP error {v['vz_err_deg']:.2f} deg, "
              f"horizon error {v['horizon_err_px']:.1f} px")
    print("saved", out)


if __name__ == "__main__":
    main()
