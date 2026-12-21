# Evaluating Homography-Based Document Rectification

Research question: how does the viewing angle affect the accuracy of rectifying a flat A4 page
with a homography, and how well do automatically detected corners compare with clicked ones?

## Quick start (no photos needed)

```powershell
pip install -r requirements.txt
python experiments/document_rectification/marker_error.py --synthetic # marker error vs angle
python experiments/document_rectification/angle_sweep.py --quick     # synthetic experiment
python experiments/document_rectification/dlt_vs_opencv.py           # our DLT vs OpenCV
python experiments/document_rectification/make_test_sheet.py         # printable A4 test sheet
pytest
```

Figures and CSVs go to `results/document_rectification/`.

## Main experiment: marker error vs viewing angle

`marker_error.py` measures how far off the rectified page is, in millimetres, at the 32 printed
marker corners, for photos taken from 0° to 60° in 5° steps.

### How the error is calculated

1. Each marker corner *i* has a known position on the sheet, (Xᵢ, Yᵢ) in mm.
2. In the photo, the ArUco detector finds its pixel position (uᵢ, vᵢ).
3. H is estimated from the **4 page corners only** (clicked, or found automatically), with our
   own DLT. The point is mapped onto the page with H⁻¹ and divided by its third coordinate:
   (X̂ᵢ, Ŷᵢ).
4. The error is eᵢ = √((X̂ᵢ − Xᵢ)² + (Ŷᵢ − Yᵢ)²). For each photo the script reports the mean and
   the max over all marker points.

The markers are not used to fit H, so this is an honest test. The same numbers are also
computed with OpenCV's `getPerspectiveTransform`, to check our DLT (they agree to about 1e-5 mm).

### Run it on the HP desktop (Windows)

One-time setup, in **PowerShell** (Start menu, type "PowerShell"). You need Python 3.10 or
newer from [python.org](https://www.python.org/downloads/) with "Add Python to PATH" ticked, and
[Git for Windows](https://git-scm.com/download/win).

```powershell
cd $HOME\Documents
git clone https://github.com/cskimaru/Computer-Vision.git
cd Computer-Vision
git checkout claude/project-thread-3cikn7     # until this branch is merged
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest                                        # all tests should pass
```

If `activate` is refused with a message about scripts being disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer `Y`, and try again.

Every later session: `cd $HOME\Documents\Computer-Vision`, then `.venv\Scripts\activate`.

**Step 1. Try it without photos (about 15 seconds):**

```powershell
python experiments/document_rectification/marker_error.py --synthetic --overlays
```

This renders 3 synthetic photos per angle (0, 5, …, 60°), simulates clicks with 1.5 px noise
and a level-app error of ±2°, and runs the full evaluation. Open
`results\document_rectification\synthetic_angles\error_vs_angle.png` to see the plot.

**Step 2. Take the photos.** Print `test_sheet_A4.pdf` at 100 % (check the 150 mm line), lay it
flat on a desk darker than the paper, and photograph it at 0°, 5°, …, 60° using the level app,
3 to 5 shots per angle. Keep the whole page in the frame. Copy the photos to
`data\document_rectification\angle_photos\`.

**Step 3. Write down the angles:**

```powershell
python experiments/document_rectification/marker_error.py data/document_rectification/angle_photos --make-csv
```

Open `angles.csv` in that folder with Excel, type the level-app reading of each photo in the
`angle_deg` column, and save it as CSV. It looks like this:

```
file,angle_deg,note
IMG_0101.jpg,0,
IMG_0102.jpg,0,
IMG_0104.jpg,5,
```

**Step 4. Click the corners (manual method),** once per photo, in the order top-left, top-right,
bottom-right, bottom-left of the page (top = the edge with markers 0 and 1):

```powershell
Get-ChildItem data\document_rectification\angle_photos\*.jpg | ForEach-Object { python experiments/document_rectification/annotate_corners.py $_.FullName }
```

Each photo opens in a window; zoom in with the toolbar for accuracy, switch zoom off, click the
4 corners. The clicks are saved as `<photo>.corners.json`. You can skip this step to see the
automatic results first: photos without clicks get only the automatic method.

**Step 5. Evaluate:**

```powershell
python experiments/document_rectification/marker_error.py data/document_rectification/angle_photos --overlays
```

Results in `results\document_rectification\angle_photos\`:

| File | What is in it |
|---|---|
| `per_photo.csv` | one row per photo and method: mean and max error (mm), the same with OpenCV, the tilt measured from the markers, markers found |
| `by_angle.csv` | per angle and method: mean of the per-photo mean errors, their spread, mean and worst max error |
| `error_vs_angle.png` | the plot for the report: mean error (left) and max error (right) vs angle, manual and automatic |
| `overlays\` | each photo with the 4 corners used (green) and where H puts each marker point (red crosses) next to where it really is (blue circles) |

Check a few overlays: if the green outline is not on the page edge, the automatic detector failed
on that photo and its error is meaningless.

If you calibrated the camera (`calibrate.py`, which writes `camera.json`), lens distortion is
removed before anything is measured. Without it, the `measured_angle_deg` column uses a guessed
field of view and is only a rough check on the level app.

### Are 5° steps too small?

No. The level app reads to about 1° and the phone can be held within about ±2°, so neighbouring
angles do not overlap. 0° to 60° in 5° steps gives 13 angles; at 3 to 5 shots each that is 39 to
65 photos. On the synthetic photos the error barely changes up to about 50° and then rises
quickly, so the 5° steps are what show where that bend is.

## What is in the code

| File | What it does |
|---|---|
| [`src/cvgeom/homography.py`](../../src/cvgeom/homography.py) | Our own DLT with Hartley normalisation, our own inverse-mapping warp, reprojection error, and the plane pose / viewing angle from H and K. |
| [`src/cvgeom/document.py`](../../src/cvgeom/document.py) | Automatic corner detection (Otsu + Canny contours, `approxPolyDP`), sub-pixel corner refinement by fitting a line to each side and intersecting them, aspect ratio of the page (with K, or by estimating the focal length from the page), rectification with our DLT or with OpenCV. |
| [`src/cvgeom/marker_eval.py`](../../src/cvgeom/marker_eval.py) | The marker reprojection error: H from the 4 page corners, marker points mapped back with H⁻¹, error in mm, our DLT checked against OpenCV. |
| [`src/cvgeom/doc_synthetic.py`](../../src/cvgeom/doc_synthetic.py) | The A4 test sheet with 8 ArUco markers at known positions, synthetic photos of it from any angle with the exact homography, and marker detection for ground truth. |

## The scripts, in the order you use them

| Step | Script | What it does |
|---|---|---|
| 0 | `angle_sweep.py` | Synthetic experiment: 0 to 70 degrees in 5-degree steps, 8 photos each; manual (simulated clicks) vs automatic vs automatic without refinement. |
| 0 | `dlt_vs_opencv.py` | Shows our DLT gives the same H as `cv2.findHomography`, and our warp the same image as `cv2.warpPerspective`. |
| 1 | `make_test_sheet.py` | Writes `test_sheet_A4.pdf`. Print it at 100 %. |
| 2 | `calibrate.py folder/` | Camera matrix K from checkerboard photos (after the Dec 15 and 18 lectures). Without it, scripts accept `--hfov` as a guess. |
| 3 | `annotate_corners.py photo.jpg` | The manual method: click the 4 page corners. Saves `photo.corners.json` and how long it took. |
| 4 | `rectify.py photo.jpg` | Rectifies one photo; prints the viewing angle and the recovered aspect ratio. |
| 5 | `marker_error.py folder/` | **Main measure:** marker error (mm) per photo, by level-app angle from `angles.csv`, manual vs automatic, plot of error vs angle. `--synthetic` runs it without photos. |
| 6 | `evaluate_photos.py folder/` | Scores all real photos: ground truth from the markers, angle measured from the photo, errors per angle group. |

## How ground truth works for real photos

Each photo of the printed sheet shows up to 8 markers = 32 points with known millimetre
positions. Fitting a homography to those 32 points (our DLT) is far more precise than four
clicked corners, so it serves as the true homography H_gt. From H_gt we get the true page corners
and, with K, the real viewing angle of that photo. You do not have to guess the angle.

Caveat: printers can shift or scale the page slightly. Print at "actual size" and check the
150 mm line at the bottom with a ruler; write down any difference.

## Results so far (synthetic photos only)

| Angle | Corner error, manual (1.5 px clicks) | Corner error, automatic | Page error, manual | Page error, automatic |
|---|---|---|---|---|
| 0° | 1.9 px | 0.19 px | 0.76 mm | 0.05 mm |
| 40° | 1.8 px | 0.18 px | 0.70 mm | 0.05 mm |
| 60° | 1.7 px | 0.16 px | 0.94 mm | 0.05 mm |
| 70° | 1.7 px | 0.16 px | 1.42 mm | 0.06 mm |

* The same pixel error costs more millimetres on the page as the angle grows (about 2x from 0°
  to 70° for the manual corners): the far edge is squeezed into fewer pixels.
* Sub-pixel refinement matters: without it the automatic corners are 4 to 9 times worse.
* With K, the page's aspect ratio is recovered within 0.1 %; without K (focal length estimated
  from the page) within about 0.1 % too, except near 0°, where that estimate is impossible and the
  code falls back to side lengths.
* Our DLT and OpenCV agree to 1e-8 on exact data; our warp gives the same pixels as OpenCV but is
  about 100 to 200 times slower (pure NumPy).
* At 65 to 70 degrees the detector sometimes labels the corners starting from the wrong one (the
  page's orientation, not its geometry). The evaluation matches labels first and counts these cases.

**The synthetic photos are easy** (perfectly straight high-contrast edges, no lens distortion,
no shadows). Real photos will be worse, and finding out by how much is the point of the real-photo
experiment.

## Taking the photos

* Print the test sheet; put it flat on a plain desk that is darker than the paper.
* Phone main lens (1x), no zoom, no "document scan" mode, same settings as for calibration.
* About 10 to 15 photos in each group: frontal (0 to 10°), slight (10 to 30°), moderate (30 to 50°),
  strong (50 to 70°). Vary the direction you tilt from and the distance a little.
* Keep the whole page inside the frame. Consistent light first; shadows are an optional extension.
* Put the photos in `data/document_rectification/photos/` (not uploaded to GitHub).
