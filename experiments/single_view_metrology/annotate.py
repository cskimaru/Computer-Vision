"""Click the points for one photo and save its annotation JSON.

    python experiments/single_view_metrology/annotate.py data/single_view_metrology/photos/hallway_01.jpg

A window opens. Follow the prompts in the terminal:
  1. Reference object: click its BASE (where it touches the floor), then its TOP.
     Type its real height (tape measure) in the terminal.
  2. Targets: for each one, click BASE then TOP, type a name and its tape-measured height
     (the true height is only used to score the result, never to compute it).
  3. Optional (for the manual-vs-automatic comparison): draw 2-4 segments for each of
     vertical edges, ground direction 1 and ground direction 2, clicking 2 points per segment.

Tips: zoom with the toolbar magnifier before clicking (press it again to go back to clicking),
right-click undoes the last click, press Enter to finish a step.
The BASE of a person is the floor point between their heels; the TOP is the top of the head.
"""
import argparse
import json
import pathlib

import matplotlib.pyplot as plt


def clicks(ax, n, prompt):
    ax.set_title(prompt, fontsize=10)
    plt.draw()
    pts = plt.ginput(n, timeout=0, show_clicks=True)
    for x, y in pts:
        ax.plot(x, y, "+", ms=14, mew=2, color="yellow")
    plt.draw()
    return [[float(x), float(y)] for x, y in pts]


def segments(ax, prompt, colour):
    segs = []
    print(f"{prompt}: click 2 points per segment. Enter with no clicks to stop.")
    while True:
        pts = clicks(ax, 2, f"{prompt} - segment {len(segs) + 1} (Enter to stop)")
        if len(pts) < 2:
            break
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], "-", color=colour, lw=2)
        segs.append(pts)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--unit", default="cm")
    ap.add_argument("--no-lines", action="store_true", help="skip the hand-drawn lines step")
    args = ap.parse_args()

    img_path = pathlib.Path(args.image)
    img = plt.imread(str(img_path))
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(img)
    ax.axis("off")
    plt.tight_layout()

    b, t = clicks(ax, 2, "REFERENCE: click BASE, then TOP")
    ref = {"name": input("Reference name (e.g. door): ") or "reference",
           "base": b, "top": t, "height": float(input(f"Reference real height ({args.unit}): "))}

    targets = []
    while True:
        pts = clicks(ax, 2, f"TARGET {len(targets) + 1}: click BASE, then TOP (Enter to finish)")
        if len(pts) < 2:
            break
        name = input("Target name: ") or f"target_{len(targets) + 1}"
        true_h = input(f"Tape-measured height of {name} ({args.unit}, blank if unknown): ")
        targets.append({"name": name, "base": pts[0], "top": pts[1],
                        "true_height": float(true_h) if true_h.strip() else None})

    ann = {"image": img_path.name, "unit": args.unit, "reference": ref, "targets": targets}
    if not args.no_lines:
        ann["lines"] = {
            "vertical": segments(ax, "VERTICAL edges", "lime"),
            "ground_1": segments(ax, "GROUND direction 1 (e.g. tile lines going left)", "orange"),
            "ground_2": segments(ax, "GROUND direction 2 (e.g. tile lines going right)", "magenta"),
        }

    out = img_path.with_suffix(".json")
    out.write_text(json.dumps(ann, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
