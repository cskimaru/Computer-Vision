# How camera viewing angle affects homography-based document rectification

Research question: how does the viewing angle affect the accuracy of rectifying a flat A4 page
with a homography, and how well do automatically detected corners compare with clicked ones?

## Quick start (no photos needed)

```powershell
pip install -r requirements.txt
python experiments/document_rectification/angle_sweep.py --quick     # synthetic experiment
python experiments/document_rectification/dlt_vs_opencv.py           # our DLT vs OpenCV
python experiments/document_rectification/make_test_sheet.py         # printable A4 test sheet
pytest
```

Figures and CSVs go to `results/document_rectification/`.

## What is in the code

| File | What it does |
|---|---|
| [`src/cvgeom/homography.py`](../../src/cvgeom/homography.py) | Our own DLT with Hartley normalisation, our own inverse-mapping warp, reprojection error, and the plane pose / viewing angle from H and K. |
| [`src/cvgeom/document.py`](../../src/cvgeom/document.py) | Automatic corner detection (Otsu + Canny contours, `approxPolyDP`), sub-pixel corner refinement by fitting a line to each side and intersecting them, aspect ratio of the page (with K, or by estimating the focal length from the page), rectification with our DLT or with OpenCV. |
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
| 5 | `evaluate_photos.py folder/` | Scores all real photos: ground truth from the markers, angle measured from the photo, errors per angle group. |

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
