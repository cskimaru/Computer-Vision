"""Step 5 (optional): the GenAI-suggested baseline, a metric monocular depth network.

    pip install torch transformers pillow
    python experiments/single_view_metrology/depth_baseline.py data/single_view_metrology/photos/hallway_01.json --hfov 70

Runs Depth Anything V2 (metric, indoor) on the photo, back-projects each object's base and
top clicks to 3D with a pinhole camera, and reports the 3D distance between them as the height.
It needs a focal length, which our geometric method does not: pass the phone's horizontal
field of view (--hfov, degrees; about 65-75 for a normal phone main camera) or --focal in pixels.

This is the comparison the report asks for: same photos, same clicks, a learned model instead
of vanishing geometry. Outdoor photos: use --model depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf.
NOTE: not run in the cloud environment where this file was written (no GPU, large download);
run it on your own computer first with one photo and check the depth map looks sensible.
"""
import argparse
import csv
import pathlib

import numpy as np

from _paths import RESULTS
from cvgeom import svm


def backproject(px, depth, f, cx, cy):
    x, y = px
    z = float(depth[int(round(y)), int(round(x))])
    return np.array([(x - cx) * z / f, (y - cy) * z / f, z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotation")
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--focal", type=float, default=None)
    args = ap.parse_args()

    from PIL import Image
    from transformers import pipeline

    ann = svm.load_annotation(args.annotation)
    img = Image.open(pathlib.Path(ann["_dir"]) / ann["image"]).convert("RGB")
    w, h = img.size
    f = args.focal or (w / 2) / np.tan(np.radians(args.hfov) / 2)

    pipe = pipeline("depth-estimation", model=args.model)
    out = pipe(img)
    depth = np.asarray(out["predicted_depth"].squeeze(), float)   # metres
    if depth.shape != (h, w):
        import cv2
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    rows = []
    objs = [{"name": ann["reference"]["name"], "base": ann["reference"]["base"],
             "top": ann["reference"]["top"], "true_height": ann["reference"]["height"]}] + ann["targets"]
    for o in objs:
        B = backproject(o["base"], depth, f, w / 2, h / 2)
        T = backproject(o["top"], depth, f, w / 2, h / 2)
        est = 100 * np.linalg.norm(T - B)              # metres -> cm
        r = {"image": pathlib.Path(args.annotation).stem, "target": o["name"], "estimate_cm": round(est, 1)}
        if o.get("true_height"):
            r["true_cm"] = o["true_height"]
            r["rel_error_pct"] = round(100 * (est - o["true_height"]) / o["true_height"], 2)
        rows.append(r)
        print(r)

    path = RESULTS / "depth_baseline.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["image", "target", "estimate_cm", "true_cm", "rel_error_pct"])
        if new:
            wr.writeheader()
        wr.writerows(rows)
    print("appended to", path)


if __name__ == "__main__":
    main()
