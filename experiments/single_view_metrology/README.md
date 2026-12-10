# Single-view metrology: object heights from one photo

Measure the real height of objects from **one uncalibrated photo**, using the ground plane's
vanishing line (horizon), the vertical vanishing point and one object of known height
(Criminisi, Reid & Zisserman, 1999). No focal length and no camera pose are needed.

**Automatic:** line detection, grouping, vanishing points, horizon.
**Manual:** the base and top clicks of the reference and target objects.

## Quick start (no photos needed)

```powershell
pip install -r requirements.txt
python experiments/single_view_metrology/make_synthetic.py     # 3 synthetic scenes with known heights
python experiments/single_view_metrology/measure.py data/single_view_metrology/synthetic/scene_00.json
python experiments/single_view_metrology/evaluate.py data/single_view_metrology/synthetic
python experiments/single_view_metrology/sensitivity.py
pytest
```

Figures and CSVs go to `results/single_view_metrology/`.

## The scripts, in the order you use them

| Step | Script | What it does |
|---|---|---|
| 0 | `make_synthetic.py` | Draws scenes with exactly known vanishing points and heights, to check the code before using real photos. |
| 1 | `annotate.py photo.jpg` | You click base and top of the reference and targets, type their tape-measured heights, and (optionally) draw a few edges by hand. Saves `photo.json`. |
| 1 | `measure.py photo.json` | Runs the pipeline on one photo, prints the heights and saves the annotated overlay. `--mode manual` uses your hand-drawn edges instead of automatic ones. |
| 2 | `evaluate.py folder/` | Scores every photo in a folder, automatic vs manual vanishing points (the ablation), with leave-one-out over all measured objects. |
| 3 | `sensitivity.py` | Monte Carlo study: click noise, edge noise, camera tilt, target distance. |
| 4 | `york_urban_eval.py YorkUrbanDB/` | Scores the automatic vanishing points on the York Urban benchmark (102 images with labelled lines). |
| 5 | `depth_baseline.py photo.json` | Optional: the GenAI-style baseline (Depth Anything V2 metric). Needs `torch` and `transformers`. |

The maths is in [`src/cvgeom/metrology.py`](../../src/cvgeom/metrology.py) (two equivalent methods:
Criminisi's closed form and the lecture's cross-ratio construction), the vanishing-point detector in
[`src/cvgeom/vp_detect.py`](../../src/cvgeom/vp_detect.py), and the overlay in
[`src/cvgeom/overlay.py`](../../src/cvgeom/overlay.py).

## Results so far (synthetic scenes only)

| Check | Result |
|---|---|
| Exact vanishing geometry | heights exact to 1e-9 (both methods agree) |
| Automatic VPs on rendered scenes | vertical VP within 0.07 to 0.17 deg, horizon within 0.7 to 2.4 px |
| Heights with automatic VPs (60 leave-one-out measurements) | mean error 0.23 %, all within 5 % |
| Heights with 3 hand-drawn edges per direction (simulated 1.5 px clicks) | median 0.84 %, but 30 % of measurements over 5 % |
| Click noise | error grows linearly, about 0.4 % per pixel for a 170 cm object and 0.7 % per pixel for a 45 cm box |

Real photos will be worse than this: lens distortion, rounded edges and imperfect floors are not in
the synthetic scenes. That gap is what the real-photo evaluation measures.

## Taking the photos (your dataset)

Aim for 15 to 20 photos, each with **2 to 5 objects you have measured with a tape measure**.

1. **Scene:** a floor with straight lines in two directions (tiles, floorboards, a rug, the base
   of walls) and some vertical edges (door frames, shelves, wall corners).
2. **Reference object:** a door frame is ideal (tall, straight, easy to measure). Measure
   every object from the floor to its top, in cm, and write it down before you leave.
3. **Camera:** hold the phone roughly upright, tilt it down a little (5 to 20 degrees), use the
   main 1x lens (the ultra-wide lens bends straight lines), and do not crop or zoom.
4. **Variety, for the analysis:** some photos close and some far, some level and some tilted, and
   indoors and outdoors (corridor, classroom, courtyard).
5. **People:** only with consent. Record their height, and do not upload their photos to GitHub
   (the `data/` folder is already excluded by `.gitignore`).

Put the photos in `data/single_view_metrology/photos/`, run `annotate.py` on each one, then `evaluate.py`.

## Assumptions and failure cases (state these in the report)

* The ground is flat and every measured object stands on it (its base touches the floor).
* At least two horizontal directions are visible on the ground (or on structures parallel to it),
  and enough vertical edges are visible.
* The photo has little lens distortion (main lens, no wide-angle).
* The base and top must be visible; a hidden foot or a hat changes the answer.
* Failure: a camera held perfectly level puts the vertical vanishing point at infinity. The
  formulas still work, but its estimate becomes noisier. Plot C in `sensitivity.png` shows this.
