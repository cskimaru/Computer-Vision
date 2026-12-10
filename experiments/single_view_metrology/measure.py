"""Step 1: measure heights in one photo and save the annotated overlay.

    python experiments/single_view_metrology/measure.py data/single_view_metrology/synthetic/scene_00.json
    python experiments/single_view_metrology/measure.py my_photo.json --mode manual

--mode auto    vanishing points from automatic line detection (default)
--mode manual  vanishing points from the lines you drew in annotate.py
"""
import argparse
import json
import pathlib

import cv2

from _paths import RESULTS
from cvgeom import overlay, svm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotation")
    ap.add_argument("--mode", choices=["auto", "manual"], default="auto")
    ap.add_argument("--no-snap", action="store_true", help="do not snap clicked tops onto the vertical")
    args = ap.parse_args()

    ann = svm.load_annotation(args.annotation)
    img = cv2.imread(str(pathlib.Path(ann["_dir"]) / ann["image"]))
    if img is None:
        raise SystemExit(f"could not read image {ann['image']}")

    geom = svm.vanishing_geometry(img, ann, args.mode)
    rows, alpha, cam_h = svm.measure_all(geom, ann["reference"], ann["targets"], snap=not args.no_snap)
    unit = ann.get("unit", "cm")

    print(f"vertical VP: {geom.vz / geom.vz[2] if abs(geom.vz[2]) > 1e-12 else geom.vz}")
    print(f"horizon:     {geom.horizon / (abs(geom.horizon[1]) or 1)}")
    if cam_h:
        print(f"camera height (bonus): {cam_h:.1f} {unit}")
    for r in rows:
        line = f"{r['name']:>14}: {r['height']:7.1f} {unit}"
        if "true_height" in r:
            line += f"   true {r['true_height']:6.1f}   error {r['rel_error_pct']:+6.2f} %"
        print(line)

    stem = pathlib.Path(args.annotation).stem
    pic = overlay.draw(img, geom, rows, reference=ann["reference"], unit=unit)
    cv2.imwrite(str(RESULTS / f"{stem}_{args.mode}.png"), pic)
    (RESULTS / f"{stem}_{args.mode}.json").write_text(json.dumps(
        {"mode": args.mode, "camera_height": cam_h, "measurements": rows}, indent=2))
    print("saved", RESULTS / f"{stem}_{args.mode}.png")


if __name__ == "__main__":
    main()
