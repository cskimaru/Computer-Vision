# Computer Vision (KIT, 2026–27): course project

Course project for **Computer Vision** (M_AR6422, Master's Program of Information Science,
KIT), taught by **DU Weiwei** and **FUKUZAWA Masayuki**, 4th quarter 2026.

The course covers scene geometry, camera models, epipolar geometry, stereo,
Structure from Motion (SfM) and SLAM. There is no single fixed project: every report is
built around **your own research topic**, which must involve at least one geometric
computer vision problem (spatial representation, coordinate transformation, depth
estimation, 3D reconstruction, or camera motion estimation).

> **Research topic (chosen Dec 6):** *Geometry-aware smart marketing*, with a vending machine as the
> case study. A camera on the display estimates the apparent age group and gender of an approaching person and shows
> products they are likely to buy. The geometric part, which the course requires: estimating the
> person's distance, position and walking direction on the floor (camera model + ground-plane
> homography), head orientation to tell if they are looking (3D rotation + PnP), and height from
> a single view (single-view metrology).

---

## What is required

Grading (Lecture 2 slides): **20%** mini-reports, **80%** two exercise reports. Everything is submitted on **Moodle**.

| Deliverable | Due | What it asks for |
|---|---|---|
| **Mini-report 1** | Fri **Dec 11, 2026** | (1) Topic and background, the research problem. (2) Input data and expected output; own or public data. (3) Approaches suggested by GenAI vs. your own, and their differences. (4) Post your topic in the Moodle news forum. |
| **Exercise report 1** | Tue **Dec 22, 2026** | ① A partner of a different nationality (mutual). ② **Your own approach, without any GenAI help**, using Scene Geometry I and II. ③ A GenAI approach: tool, model and version, prompts, suggested approach. ④ Your partner's idea and how it differs from yours and from GenAI's. |
| **Exercise report 2** | Tue **Feb 2, 2027** | ① Partner (same or new). ② Solve your problem with **only techniques from this course**: results, validation, conclusions, and which approach you picked (own, GenAI or partner's) and why. ③ A **3-minute talk** on Jan 22, 26 or 29 (book with Du in person on Jan 14 or 19, then post the slot and upload slides on Moodle). ⑤ Three strengths and three weaknesses of another student's topic. |

Outlines for each report are in [`reports/`](reports/).

**Integrity rules from the syllabus and slides:** cite every quotation and its source, don't
over-quote, never submit someone else's report as your own, and write Report 1 ② with no
generative AI.

## Lecture schedule

| # | Date | Topic | Code in this repo |
|---|---|---|---|
| 1 | Nov 27 | Introduction | – |
| 2–5 | Dec 1, 4, 8, 11 | Scene geometry I & II | `homogeneous.py`, `transforms2d.py`, `rotations3d.py`, `projection.py`, `vanishing.py` |
| 6–7 | Dec 15, 18 | Camera model and calibration | _next_ |
| 8 | Dec 22 | Epipolar geometry | _later_ |
| 9–10 | Jan 8, 12 | Stereo correspondence | _later_ |
| 11–12 | Jan 14, 19 | Structure from Motion I & II | _later_ |
| 13–14 | Jan 22, 26 | SLAM I & II | – |
| 15 | Jan 29 | Review | – |

## Plan

1. **By Dec 11:** confirm the topic, rewrite the draft in [`reports/mini_report_1.md`](reports/mini_report_1.md)
   in your own words, write section 3b yourself, submit, and post the topic on the Moodle forum.
2. **Dec 11 to 22:** find a partner, write your own approach (no GenAI), collect the GenAI
   approach with exact prompts, compare with your partner, submit Report 1.
3. **Dec 15 to Jan 12:** as the camera, epipolar and stereo lectures happen, add those tools to
   `src/cvgeom/` and try them on your own data in `data/`.
4. **Jan 14 or 19:** book the presentation slot with Du.
   Calibrate the camera after the Dec 15 and 18 lectures, and record test videos with floor
   markers over the winter break, so the data is ready. Read the 2025 PnP handout (8) early,
   because head pose uses it.
5. **Jan 14 to 29:** build the chosen approach in `experiments/`, measure how well it works,
   and prepare the 3-minute slides.
6. **By Feb 2:** write and submit Report 2, including the review of another student's topic.

## Repository layout

```
src/cvgeom/        geometry helpers, one file per lecture topic (heavily commented)
examples/          small runnable scripts that show each idea with a plot
tests/             quick checks that the maths is right (run with `pytest`)
experiments/       code for your research topic (Report 2)
reports/           outlines for Mini-report 1, Report 1 and Report 2
data/              your images or datasets (not uploaded to GitHub)
results/           figures the scripts save (not uploaded; re-run to recreate)
```

## Getting started (Windows)

You need **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/); tick
"Add Python to PATH" when installing).

```powershell
# 1. Get the code
git clone https://github.com/cskimaru/Computer-Vision.git
cd Computer-Vision

# 2. Make a private Python environment for this project (do this once)
python -m venv .venv
.venv\Scripts\activate          # on macOS/Linux: source .venv/bin/activate

# 3. Install the libraries
pip install -r requirements.txt

# 4. Check everything works
pytest

# 5. Run the examples (figures appear in results/)
python examples/01_homogeneous_lines.py
python examples/02_transforms_2d.py
python examples/03_projection_models.py
python examples/04_vanishing_points.py
```

Each example prints what it is doing. Open the `.py` files: every step is explained in comments.

## References

- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., 2022 (main textbook; the lectures follow its notation).
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., 2004.
- A. Criminisi, I. Reid and A. Zisserman, "Single View Metrology", 1999 (vanishing points and measurement from one image; Lecture 3 reading).
- A. Torralba, P. Isola and W. Freeman, *Foundations of Computer Vision*, 2024 (free online).

Course slides and handouts are on Moodle and are **not** included in this repository.
