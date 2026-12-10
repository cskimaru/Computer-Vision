"""Click the four page corners of a photo (the "manual" method) and save them.

    python experiments/document_rectification/annotate_corners.py data/document_rectification/photos/IMG_0001.jpg

Click the corners in this order: top-left, top-right, bottom-right, bottom-left of the PAGE
(top = the edge with the first markers, ids 0 and 1). Zoom in with the toolbar first for
accuracy, then switch the zoom tool off before clicking. Saves IMG_0001.corners.json next
to the photo. The time you spend is printed: worth reporting next to the error.
"""
import argparse
import json
import pathlib
import time

import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    args = ap.parse_args()
    path = pathlib.Path(args.image)
    img = plt.imread(str(path))
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(img)
    ax.set_title("Click TL, TR, BR, BL page corners (right-click undoes)")
    ax.axis("off")
    t0 = time.time()
    pts = plt.ginput(4, timeout=0)
    dt = time.time() - t0
    out = path.with_suffix(".corners.json")
    out.write_text(json.dumps({"image": path.name, "corners": [[float(x), float(y)] for x, y in pts],
                               "seconds": round(dt, 1)}, indent=2))
    print(f"saved {out} ({dt:.0f} s)")


if __name__ == "__main__":
    main()
