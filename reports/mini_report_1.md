# Mini-report 1: Computer vision in my research

**Course:** Computer Vision (M_AR6422), KIT, 2026. **Due:** Fri Dec 11, 2026, on Moodle.
**Student:** Noah Kimaru

> **Notes before you submit (delete this box).**
> - This report presents two proposals. **Proposal B (single-view metrology) is the main topic**
>   and is the one already being implemented in `experiments/single_view_metrology/`.
>   Proposal A (split-scene 3D reconstruction across clouds) is the alternative. If Moodle wants
>   one topic only, submit Proposal B and keep Proposal A as section 5 or drop it.
> - Sections 1 and 2 were drafted with GenAI from your own proposal text: rewrite them in your
>   own words. Section 3a is GenAI output on purpose and is labelled. Section 3b is the approach you
>   wrote yourself; keep it in your own words (the syllabus forbids submitting someone else's text).
> - Post the working title and a two-sentence summary in the Moodle news forum (section 4).

---

## Proposal B (main topic)

**Working title:** Single-view metrology for real-world object height estimation using vanishing
geometry and reference calibration

### 1. Research topic, background and problem

Measuring real 3D sizes from a single 2D photo is a classic problem in geometric computer vision,
with uses in forensic analysis, indoor planning and robotics. Multi-view methods recover depth by
triangulating the same feature in several photos. With only one photo, we have to rely on the rules
of perspective projection instead.

Lines that are parallel in 3D meet at a vanishing point in the image, and the vanishing points of all
directions within one plane lie on one line, the vanishing line (for the ground, this is the
horizon). Criminisi, Reid and Zisserman (1999) showed that the ground's vanishing line, the vertical
vanishing point and one known height in the scene are enough to measure other heights, without the
focal length or the camera's position. This follows directly from the Scene Geometry I and II
lectures (homogeneous coordinates, vanishing points, cross-ratio).

**Research problem.** Learned monocular depth models now exist that output depth in metres (for
example Depth Anything V2 Metric, Metric3D v2 and UniDepth), but they are trained on particular kinds
of scenes, need a known or guessed focal length to turn depth into 3D lengths, and cannot explain how
they reached an answer. Purely manual geometric measurement, on the other hand, needs the user to
draw many lines by hand and is sensitive to small clicking errors. This project asks:

> Can a semi-automatic pipeline, which detects straight edges automatically and then uses vanishing
> geometry, measure the real height of objects from one uncalibrated photo with an error below 5 %,
> and how does its accuracy depend on click noise, camera tilt and distance?

To be precise about what is automatic: the vanishing points and the horizon are found automatically
from detected edges. The base and top of the reference object and of each target are still clicked
by hand.

**Assumptions.** The ground is flat; the measured objects stand on it; at least two horizontal
directions are visible on the ground (tiles, floorboards, wall bases) along with some vertical edges;
the photo has little lens distortion.

### 2. Input data and expected output

**Input**
- One RGB photo (H × W × 3) from a smartphone, uncalibrated, showing a flat ground plane and vertical
  structures.
- Automatically detected edges, grouped into the vertical direction and two horizontal ground
  directions. These give the vertical vanishing point **v** and the ground vanishing line **l**.
- Image positions of the base and top of one reference object of known height Z_r (for example a
  door frame), and the base and top of each target object.

**Output**
- The real height Z_x of each target, in centimetres.
- An annotated image showing the detected edge groups, the horizon, the vertical rays and the
  measured heights.
- The relative error (%) of each measurement against a tape-measure value, and the camera's height
  above the ground, which the method gives at no extra cost.

**Data: own and public**
- **Own dataset (main evaluation):** 15 to 20 smartphone photos of corridors, classrooms and outdoor
  courtyards, each with 2 to 5 objects measured with a tape measure (door frames, chairs, boxes,
  cabinets, and people who agree to take part). Using each measured object in turn as the reference
  gives many more measurements from the same photos.
- **Public benchmark:** the York Urban Dataset (102 images with hand-labelled line segments grouped by
  direction), to test the automatic vanishing-point step on its own against ground truth.
- **Synthetic scenes:** rendered images with exactly known vanishing points and heights, used to
  check the code and to run the sensitivity study.

### 3. Approaches: generative AI vs. mine

#### 3a. Approach suggested by generative AI

- **Tool:** Claude (Anthropic), through Claude Code
- **Model and version:** Claude Opus 5.5 (`claude-opus-5-5`)
- **Date:** Dec 10, 2026
- **Prompt:**

  > I want to measure the real-world height of objects (in centimetres) from a single photo taken
  > with a smartphone, without calibrating the camera. Suggest an approach and how to evaluate it.

- **Suggested approach:** run a pretrained metric monocular depth model (for example Depth Anything
  V2 Metric or ZoeDepth) to get a depth map in metres; find the object with a detector or segmenter
  (YOLO or SAM); back-project the object's pixels to a 3D point cloud using estimated camera
  intrinsics; take the vertical extent of the object's points as its height.
- **Suggested evaluation:** compare predicted heights with tape-measure values (absolute and
  relative error), on several scene types.
- **Limitations noted:** the result depends on the guessed focal length; depth errors grow on scenes
  unlike the training data and on unusual camera angles; it needs a GPU-sized model; it gives no
  explanation of why an answer is wrong.

#### 3b. My own proposed approach

_(Your text from the proposal, lightly formatted. Keep it in your own words.)_

A classical projective-geometry pipeline with lightweight line detection:

1. **Line extraction and grouping.** Detect straight edges with Canny and the Hough transform (or the
   LSD detector), and group the segments into the vertical direction and two horizontal ground
   directions.
2. **Vanishing geometry.** Estimate each horizontal vanishing point by least-squares intersection of
   its group of lines; join the two to get the ground vanishing line **l**. Intersect the vertical
   edges to get the vertical vanishing point **v**.
3. **Cross-ratio height computation.** Using the invariance of the cross-ratio under perspective
   projection, compute the target height Z_x from the reference height Z_r, the base and top image
   points, **v** and **l**, with no camera calibration.

#### 3c. Differences

| | GenAI approach (metric depth network) | My approach (single-view metrology) |
|---|---|---|
| Camera calibration | Needs the focal length (known or guessed) to turn depth into 3D lengths | None: uses only projective invariants and one known height |
| Explainability | Low: the answer comes from learned weights | High: every step is a 2D projective-geometry equation |
| Compute | Large model, PyTorch, ideally a GPU | Runs in about one second on a CPU with OpenCV |
| What the user provides | Nothing per photo (fully automatic) | One known height and base/top clicks |
| Main failure modes | Scale errors on unfamiliar scenes or angles | Needs visible parallel lines and a visible contact point with the ground |

To make the comparison fair, I will run one metric depth model on the same photos with the same base
and top points and compare the error percentages, rather than only arguing the difference.

**Planned experiments beyond the basic pipeline**
- **Ablation:** vanishing points from a few hand-drawn lines vs. from automatically detected edges,
  and the effect on the height error.
- **Sensitivity:** add 1 to 6 px of noise to the clicked points and to the edges; vary camera tilt
  and target distance. Criminisi et al. identify these as the main sources of error.
- **Benchmark:** vanishing-point accuracy on York Urban.

**Early result (synthetic scenes, for information).** On rendered scenes with known geometry, the
automatic vanishing points were within 0.2° of the truth, and 60 height measurements had a mean error
of 0.23 %. Every extra pixel of click noise adds about 0.4 % error for a 170 cm object and 0.7 % for
a 45 cm box, so small objects need careful clicks. Real photos will be harder; that is what the own
dataset will show.

---

## Proposal A (alternative)

**Working title:** Split-scene 3D reconstruction across multiple clouds: recovering one metric 3D
model from photos that no single cloud provider sees in full

### 1. Topic, background and problem

My background is in keeping data private when it is stored across several cloud providers (for
example AWS, GCP and a self-hosted MinIO server), by splitting files with secret sharing so that no
single provider can rebuild the original. Photos of physical spaces such as laboratories, server
rooms or prototypes are sensitive in the same way, yet 3D models of them are useful for inspection
and digital twins. Building a 3D model normally needs every photo in one place, so one provider sees
the whole scene.

**Research problem:** can the photos of one scene be divided among several cloud providers, so that
each one sees only part of the scene, and still give one complete 3D model at real-world scale, with
the position and orientation of every camera? This needs camera pose estimation, 3D reconstruction
(Structure from Motion) and coordinate transformations to bring the partial models into one frame.

### 2. Input and output

- **Input:** 40 to 150 smartphone photos of one object or room; the phone's intrinsics from
  checkerboard calibration; one tape-measured distance for scale; a public multi-view dataset with
  ground truth (ETH3D or Tanks and Temples) for a fair accuracy check.
- **Output:** one point cloud in metres; the pose of every camera; measured vs. tape-measured
  distances; for each provider, how much of the scene it could reconstruct from its share alone.

### 3a. Approaches suggested by generative AI

- **Tool:** Claude (Anthropic), Claude Opus 5.5 (`claude-opus-5-5`), Dec 6, 2026.
- **Prompt:** "I am a master's student in a classical computer vision course (scene geometry, camera
  model, epipolar geometry, stereo, Structure from Motion, SLAM). My research topic: the photos of one
  scene are split across several cloud providers so that no single provider sees the whole scene, but
  I still want one complete 3D model at real-world scale with every camera pose. Suggest computer
  vision approaches to solve this, using the techniques from the course where possible, and say how
  each could be evaluated."
- **Suggested approaches:** (1) each provider runs SfM on its own photos, and a coordinator aligns
  the partial models with a similarity transform estimated from shared 3D points, then runs a final
  bundle adjustment; (2) providers share only keypoints and descriptors, never the images; (3)
  control how many overlapping photos neighbouring providers share, and study the trade-off between
  overlap, accuracy and privacy; (4) learned 3D models (DUSt3R, VGGT) as a comparison only.
- **Suggested evaluation:** reprojection error, measured vs. tape-measured lengths, camera pose error
  on a public dataset, share of the scene each provider can rebuild alone, processing time.

### 3b and 3c

_Write your own approach for Proposal A here only if you submit it as your main topic._

**Why Proposal B is the main topic.** Everything Proposal B needs is taught by Dec 11 (Scene
Geometry I and II), so it can be built and evaluated properly before the talks in late January.
Proposal A depends on Structure from Motion, which is taught only on Jan 14 and 19, leaving little
time before the Jan 22 to 29 talks.

---

## 4. Topic posted on the Moodle forum

- [ ] Posted: "Single-view metrology for object height estimation. I measure the real height of
  objects from one uncalibrated photo using the ground's vanishing line, the vertical vanishing point
  and one reference height, with automatic vanishing-point detection and an error analysis against
  tape-measure values."

## References

- A. Criminisi, I. Reid and A. Zisserman, "Single View Metrology", ICCV 1999 (journal version: IJCV 40(2), 2000).
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022.
- R. Grompone von Gioi et al., "LSD: A Fast Line Segment Detector with a False Detection Control", IEEE TPAMI, 2010.
- P. Denis, J. Elder and F. Estrada, "Efficient Edge-Based Methods for Estimating Manhattan Frames in Urban Imagery", ECCV 2008 (York Urban Dataset).
- L. Yang et al., "Depth Anything V2", NeurIPS 2024.
- J. L. Schönberger and J.-M. Frahm, "Structure-from-Motion Revisited", CVPR 2016.
