# Mini-report 1: Computer vision in your research

**Due:** Fri Dec 11, 2026, on Moodle. Also share your research topic in the Moodle news forum (ニュースフォーラム).

**Rule:** the topic must include at least one *geometric* computer vision problem:
spatial representation, coordinate transformation, depth estimation, 3D reconstruction,
or camera motion estimation.

> **How to use this draft.** Sections 1 and 2 are a starting draft written with GenAI (Claude).
> Rewrite them in your own words before you submit: the syllabus says not to submit a report
> prepared by someone else. Section 3a is GenAI output on purpose, because the assignment asks
> for it, and it is labelled with the tool, model and prompt. **Section 3b is yours alone.**
> Lines in _italics_ are notes for you, so delete them before you submit.

---

**Working title:** Split-scene 3D reconstruction across multiple clouds:
recovering one metric 3D model from photos that no single cloud provider sees in full

## 1. Research topic and background

_Draft (rewrite in your own words):_

My research looks at keeping data private when it is stored across several cloud providers
(for example AWS, GCP and a self-hosted MinIO server). In my previous work I split encrypted
files with secret sharing, so that no single provider holds enough to rebuild the original.

Photographs of physical spaces such as laboratories, server rooms or prototype products are
sensitive in the same way. At the same time, 3D models of those spaces are useful for
inspection, documentation and digital twins. Building a 3D model normally needs every photo in
one place, which means one provider sees the whole scene.

**Research problem:** can the photos of one scene be divided among several cloud providers,
so that each provider only sees part of the scene, and still produce one complete 3D model at
real-world scale, together with the position and orientation of every camera?

This is a geometric computer vision problem. It needs camera pose estimation, 3D
reconstruction (Structure from Motion), and coordinate transformations to bring the partial
results into one shared world frame.

_Notes for you: add one or two sentences on your own earlier research (title, what you found),
and one sentence on why it matters to you or to KIT._

## 2. Input data and expected output

_Draft (rewrite in your own words):_

**Input**
- 40 to 150 photos of one object or room, taken with my own smartphone while walking around it.
- The phone camera's intrinsic parameters, measured with a checkerboard (camera calibration lecture).
- At least one real distance in the scene measured with a tape measure, to fix the scale.
- A public multi-view dataset as a second test scene with ground truth, for example
  [ETH3D](https://www.eth3d.net/) or [Tanks and Temples](https://www.tanksandtemples.org/).

**Output**
- One 3D point cloud of the scene in metres.
- The pose (rotation and translation) of every camera.
- Measurements of real distances in the scene, compared with the tape measure.
- For each provider: how much of the scene it could reconstruct from its own share alone
  (this shows how much each provider "learns").

**Own data or public data?** Both. My own photos are the main case, because they represent the
private setting. A public dataset with ground truth lets me check accuracy fairly.

_Notes for you: say which phone you will use and which object or room. A small object on a
table is the safest first scene._

## 3. Approaches: generative AI vs. my own

### 3a. Approaches suggested by generative AI

- **Tool:** Claude (Anthropic), used through Claude Code
- **Model and version:** Claude Opus 5.5 (`claude-opus-5-5`)
- **Date:** Dec 6, 2026
- **Prompt used:**

  > I am a master's student in a classical computer vision course (scene geometry, camera
  > model, epipolar geometry, stereo, Structure from Motion, SLAM). My research topic: the
  > photos of one scene are split across several cloud providers so that no single provider
  > sees the whole scene, but I still want one complete 3D model at real-world scale with
  > every camera pose. Suggest computer vision approaches to solve this, using the techniques
  > from the course where possible, and say how each could be evaluated.

- **Approaches suggested by GenAI:**

  1. **Reconstruct per provider, then merge.** Each provider runs incremental SfM (SIFT
     features, RANSAC, PnP, triangulation, bundle adjustment) on its own photos and returns a
     partial point cloud with camera poses. Each partial model has its own coordinate frame
     and arbitrary scale. A coordinator estimates a similarity transform (rotation,
     translation, scale) between models from 3D points that appear in more than one model,
     then runs a final bundle adjustment. Real-world scale comes from the measured reference
     distance.
  2. **Share features, not photos.** Each provider only extracts keypoints and descriptors
     from its photos and sends those, never the images, to a coordinator that does the
     matching and the full SfM. This hides raw pixels but not the geometry, and descriptors
     can partly leak image content.
  3. **Control the overlap.** Assign photos to providers so neighbouring providers share a
     small number of overlapping views (just enough to link the partial models), and study
     the trade-off between overlap, accuracy, and how much each provider can rebuild alone.
  4. **Learned 3D models** (for example DUSt3R or VGGT) to predict point maps per share.
     GenAI noted this is outside the course's classical techniques, so it would only be a
     comparison, not the main method.

- **Evaluation suggested by GenAI:** reprojection error; measured vs tape-measured lengths;
  camera pose error against ground truth on a public dataset; percentage of the full scene
  each provider can reconstruct alone; processing time.

### 3b. My own proposed approach

_Write this part yourself, without GenAI. Questions to guide you (they are questions, not answers):_
- _Which lecture topics (scene geometry, camera model, epipolar, SfM) does your idea use?_
- _How will the separate pieces end up in one coordinate system?_
- _Where will the real-world scale come from?_
- _What would make your approach better or different from 3a?_

### 3c. Differences between the GenAI approaches and mine

_Compare 3a and 3b: what each one assumes, what it needs as input, its privacy level, its
expected accuracy, and how hard it is to build in the time available._

## 4. Topic posted on the Moodle forum
- [ ] Posted the working title and two-sentence summary in the Moodle news forum

## References

- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- J. L. Schönberger and J.-M. Frahm, "Structure-from-Motion Revisited", CVPR 2016.
- _Add your own earlier paper or report on multi-cloud secret sharing here._
