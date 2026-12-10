# Mini-report 1: Computer vision in my research

**Course:** Computer Vision (M_AR6422), KIT, 2026. **Due:** Fri Dec 11, 2026, on Moodle.
**Student:** Noah Kimaru

> **Before you submit (delete this box).**
> - Sections 1 and 2 were drafted with GenAI from the proposal you chose. Rewrite them in your own
>   words: the syllabus says not to submit text prepared by someone else.
> - Section 3a is the GenAI suggestion on purpose, because the assignment asks for it. It is the
>   ChatGPT answer you pasted on Dec 10. **Fill in the model name and the exact prompt you typed.**
> - **Section 3b is yours alone.** It is left empty with guiding questions only.
> - Post the title and summary from section 4 in the Moodle news forum.

---

**Working title:** How Camera Viewing Angle Affects Homography-Based Document Rectification

## 1. Research topic, background and problem

_Draft (rewrite in your own words):_

When we photograph a flat rectangular document from the side, it no longer looks rectangular: its
parallel edges converge and the far side looks shorter. Because the page is a plane, the photo and a
straight-on view of the page are related by a single 3 × 3 projective transformation, the
**homography** H. In homogeneous coordinates a page point (x, y, 1) maps to the image point
(x', y', w') = H (x, y, 1), and the pixel position is (x'/w', y'/w'). H has nine entries but only
eight degrees of freedom, because its overall scale does not matter, so four corner
correspondences are enough to compute it. Inverting H "rectifies" the photo back into a
straight-on view of the page.

This is the geometry of the Scene Geometry I and II lectures (homogeneous coordinates, 2D projective
transformations, vanishing points), and it links to the camera model lectures, because the
homography of a plane is H = K [r1 r2 t].

Document scanning apps do this every day, but they rarely report **how accurate** the result is, or
**when** it stops working. Two things limit the accuracy: how well the four corners are found, and
how steeply the camera looks at the page. At steep angles the far edge covers only a few pixels, so
a one-pixel corner error turns into a large error on the page.

**Research question:** how does the camera's viewing angle affect the accuracy of homography-based
rectification of a planar document, and how well does automatic corner detection recover the
document's true rectangular geometry compared with carefully clicked corners?

**Scope:** one flat sheet (A4) on a flat surface, no folds or curl. Curved pages are out of scope.

## 2. Input data and expected output

_Draft (rewrite in your own words):_

**Input**
- Smartphone photos (RGB) of a printed A4 sheet on a desk, taken from controlled viewing angles:
  frontal (about 0°), slight (about 20°), moderate (about 40°) and strong (about 60°) tilt.
- The real size of the sheet (210 × 297 mm).
- The phone camera's intrinsic matrix K from checkerboard calibration (camera model lecture), used to
  measure each photo's real viewing angle and to recover the page's aspect ratio.

**Output**
- The four detected document corners and the estimated homography H.
- The rectified, straight-on image of the page.
- Error measures for every photo:
  - corner error (pixels) against reference corners;
  - reprojection error (pixels) of points mapped through H;
  - rectification error (millimetres on the page) at known positions;
  - aspect-ratio error of the recovered page;
  - whether automatic detection succeeded.
- Plots of each error against the viewing angle, for manual and automatic corners.

**Own data or public data?** Mainly my own. I will print a test sheet with small markers at known
positions, so the ground truth for every photo can be computed exactly instead of clicked by hand.
I plan 40 to 60 photos of one or two sheets, with consistent lighting first. I will also use
rendered synthetic images, where the true homography is known exactly, to test the code and to
sweep the angle finely from 0° to 70°. A public document dataset (for example SmartDoc 2015,
challenge 1, which has ground-truth page corners) can serve as an external check of the corner
detector.

## 3. Approaches: generative AI vs. mine

### 3a. Approach suggested by generative AI

- **Tool:** ChatGPT (OpenAI)
- **Model and version:** _fill in (shown in the ChatGPT model menu)_
- **Date:** Dec 10, 2026
- **Prompt used:** _paste the exact prompt you typed_

- **Approach suggested by GenAI (summary):**
  1. Treat the problem as estimating a homography between the photo and the flat page, using
     homogeneous coordinates; four corner correspondences give the eight degrees of freedom.
  2. Find the four document corners in two ways: by manual selection (the reference) and
     automatically from image contours.
  3. Compute H from the corners and warp the image to a rectangle (Python, OpenCV, NumPy,
     Matplotlib; OpenCV's `findHomography` and `warpPerspective` were named as an option).
  4. Run a controlled experiment with two factors: camera angle (frontal, slight, moderate, strong)
     and corner method (manual, automatic), using 40 to 60 photos of one or two printed documents.
  5. Measure the corner error (the Euclidean distance in pixels, averaged over the four corners),
     the reprojection error, the rectification error and the detection success rate.
- **Advice it gave on focus:** keep the experiment controlled instead of building a commercial
  scanner; the contribution is the measurement of geometric accuracy, not the app itself;
  epipolar geometry, stereo, SfM and SLAM are not needed.

### 3b. My own proposed approach

_Write this part yourself, without GenAI. Questions to guide you (they are questions, not answers):_
- _How will you know the "true" corners and the "true" page in a real photo?_
- _How will you measure the camera's viewing angle for each photo, rather than guessing it?_
- _How will you choose the size and shape of the output rectangle if you do not know the page size?_
- _Will you compute H yourself (the DLT from the lecture), use OpenCV, or compare both?_
- _What would make your approach better or different from 3a?_

### 3c. Differences between the GenAI approach and mine

_Compare 3a and 3b: what each assumes, what ground truth it uses, how the viewing angle is
obtained, and what it can and cannot measure._

## 4. Topic posted on the Moodle forum

- [ ] Posted: "How camera viewing angle affects homography-based document rectification. I
  photograph a printed page from 0° to 60° and measure how accurately a homography recovers its true
  rectangular shape, using manually clicked and automatically detected corners."

## Other topics I considered

- **Single-view metrology:** measuring object heights from one photo with vanishing points and one
  reference height (Criminisi et al., 1999). Kept as a backup; a working prototype exists.
- **Split-scene 3D reconstruction across several clouds:** needs Structure from Motion, which is
  taught only in mid-January, too late for a careful evaluation.

## References

- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge
  University Press, 2004 (ch. 2 and 4: projective transformations, DLT, normalisation).
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022.
- Z. Zhang, "A Flexible New Technique for Camera Calibration", IEEE TPAMI 22(11), 2000.
- Z. Zhang and L.-W. He, "Whiteboard Scanning and Image Enhancement", Digital Signal Processing
  17(2), 2007 (recovering a rectangle's aspect ratio from one photo).
- J.-C. Burie et al., "ICDAR 2015 Competition on Smartphone Document Capture and OCR (SmartDoc)",
  ICDAR 2015.
- S. Garrido-Jurado et al., "Automatic generation and detection of highly reliable fiducial markers
  under occlusion", Pattern Recognition 47(6), 2014 (ArUco markers).
