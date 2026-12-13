# Evaluating Homography-Based Document Rectification

Computer Vision course project (KIT, 2026–2027).

## Research question
How does the camera's viewing angle affect the accuracy of homography-based document rectification, and how do automatically detected document corners compare with manually selected corners?

## Experimental workflow
1. Photograph a flat A4 sheet at several repeatable viewing conditions (near-frontal, moderate oblique, strongly oblique).
2. Select its four corners manually and detect them automatically.
3. Estimate a homography from image coordinates to a rectangular output using homogeneous coordinates and DLT.
4. Warp the page and evaluate geometric accuracy against independent reference marks/measurements.
5. Record failures as well as successful results; do not claim measured outcomes until experiments are run.

## Repository
- `src/cvgeom/`: general lecture geometry exercises retained for learning.
- `experiments/`: project-specific corner selection, homography, rectification and evaluation.
- `tests/`: mathematical and pipeline tests.
- `reports/`: report planning templates.
- `data/`: local photographs (excluded from Git).
- `results/`: generated outputs (excluded from Git).

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

## Important
A homography rectifies a planar page; it does not correct page curl. Four non-collinear point correspondences determine a homography (up to scale). For independent validation, do not evaluate only on the same four points used to fit the transformation: use internal reference marks or measured distances too.

Exercise Report 1 part ② must be independently developed without GenAI. Keep that section genuinely your own and record any GenAI assistance accurately in the designated section. Report 2 must use actual experimental results.
