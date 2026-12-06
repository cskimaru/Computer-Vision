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

**Working title:** Geometry-aware smart marketing: measuring customer approach and attention
with a single camera to target in-store advertising (case study: a vending machine)

## 1. Research topic and background

_Draft (rewrite in your own words):_

My research is in **smart marketing**: using sensing to show the right advertisement to the
right person at the right moment in a physical shop. Online, advertisers know who is looking
and for how long. In the physical world, digital signage on shelves, kiosks and vending
machines mostly plays the same advertisement to everyone, whether or not anyone is nearby or
paying attention, so marketers cannot measure or target real attention.

A camera on the display can close that gap. It can estimate the apparent age group and gender
of a customer and pick relevant products. But marketing decisions also depend on *where* the
customer is and *what they are looking at*, and those are geometric questions:

1. **Is the customer approaching the display, and how far away are they?** From one fixed,
   calibrated camera, a person's position on the floor and their walking direction can be
   measured in metres. This separates real prospects from passers-by.
2. **Are they looking at the display?** The 3D orientation of the head (head pose) shows
   whether the customer is facing the screen. This is the physical equivalent of an online
   "impression", and it decides when to change the advertisement.
3. **How tall are they?** Real body height can be measured from a single image (single-view
   metrology), which gives a geometric cue for adult vs child that does not rely on the face alone.

I use a vending machine as the case study because it is a common, self-contained point of sale
with a screen and a clear purchase decision.

**Research problem:** can a single camera on a display measure a customer's distance, approach
direction, head orientation and height accurately enough to decide *when* and *to whom* to show
a targeted advertisement, and does adding this geometric information make targeting and
attention measurement more reliable than face recognition alone?

_Notes for you: add one or two sentences on why this interests you (for example vending
machines are everywhere in Japan), and on privacy: images should be processed on the device
and not stored. Estimating gender and age from faces is sensitive, and Lecture 1 (slide 28)
lists fairness and privacy as part of trustworthy vision, so saying how you handle it will
strengthen the report._

## 2. Input data and expected output

_Draft (rewrite in your own words):_

**Input**
- Video from one camera mounted on (or beside) a vending machine at a fixed height, looking at
  the approach area.
- The camera's intrinsic parameters from calibration with a checkerboard (camera model lecture).
- A few known measurements of the scene: camera height, and floor markers at known distances
  (for example tape at 1, 2, 3 and 4 metres) to check accuracy.
- Public datasets for the recognition part, for example
  [UTKFace](https://susanqq.github.io/UTKFace/) (faces labelled with age and gender) and
  [BIWI Kinect Head Pose](https://data.vision.ee.ethz.ch/cvl/gfanelli/head_pose/head_forest.html)
  (faces with ground-truth head orientation).

**Output**
- For each person: distance to the machine (metres), position on the floor, walking direction
  and speed, head orientation (yaw and pitch, in degrees), estimated height, age group and gender.
- A decision: "approaching and looking" or not, and which product advertisement to show.

**Own data or public data?** Both. My own recordings in front of a vending machine (or a
mock-up with a laptop screen) with volunteers who consent, measured against floor markers and
real heights. Public datasets for training and testing age, gender and head-pose estimation.

_Notes for you: decide where you can record (a real machine on campus, or a mock-up in a lab).
Ask people's consent before recording them._

## 3. Approaches: generative AI vs. my own

### 3a. Approaches suggested by generative AI

- **Tool:** Claude (Anthropic), used through Claude Code
- **Model and version:** Claude Opus 5.5 (`claude-opus-5-5`)
- **Date:** Dec 6, 2026
- **Prompt used:**

  > I am a master's student in a classical, geometry-focused computer vision course (scene
  > geometry, camera model, epipolar geometry, stereo, Structure from Motion, SLAM). My research
  > topic: a smart advertising vending machine whose camera analyses the gender and average age
  > of a person approaching and displays products they are likely to buy. The topic must
  > include at least one geometric computer vision problem. Suggest computer vision approaches
  > for this system, especially the geometric parts, and say how each could be evaluated.

- **Approaches suggested by GenAI:**

  1. **Recognition pipeline.** Detect faces (for example with OpenCV's DNN face detector),
     then classify age group and gender with a pretrained convolutional network fine-tuned on
     UTKFace. Map age group and gender to product categories with a simple rule table or with
     the machine's sales history.
  2. **Distance from a ground-plane homography.** With the camera fixed, compute the
     homography between the image and the floor from four or more floor markers at known
     positions. The point where a person's feet touch the floor maps directly to metres, and
     tracking it over frames gives walking direction and speed.
  3. **Distance from the pinhole model.** Using the calibrated focal length, distance follows
     from the size of the face or the distance between the eyes in pixels, compared with an
     average real size (about 6.3 cm between the eyes): Z = f × real size / pixel size.
  4. **Head pose with PnP.** Detect facial landmarks (eye corners, nose tip, mouth corners),
     match them to a generic 3D face model, and solve Perspective-n-Point (OpenCV `solvePnP`)
     for the head's rotation and translation. Small yaw and pitch angles mean the person is
     facing the screen.
  5. **Height from a single view.** Using the vanishing line of the floor and one reference
     height (Criminisi et al., 1999), measure each person's height from the head and foot
     points, and use it as an extra cue for adult vs child.
  6. **Stereo depth (optional).** Two cameras give depth by triangulation (Z = fB/d) without
     relying on average face size.

- **Evaluation suggested by GenAI:** distance error against floor markers (cm); head-pose
  error in degrees on BIWI; height error against measured heights; age-group and gender
  accuracy on a test set; a check of whether accuracy differs between groups (fairness);
  the false trigger rate (passers-by counted as approaching); speed in frames per second.

### 3b. My own proposed approach

_Write this part yourself, without GenAI. Questions to guide you (they are questions, not answers):_
- _Which lecture topics (scene geometry, camera model, epipolar, SfM) does your idea use?_
- _How will you tell someone approaching from someone walking past?_
- _What does the camera need to know about itself and the floor for distances in metres?_
- _What would make your approach better or different from 3a?_

### 3c. Differences between the GenAI approaches and mine

_Compare 3a and 3b: what each one assumes, what data it needs, how accurate it can be, how it
handles privacy, and how hard it is to build in the time available._

## 4. Topic posted on the Moodle forum
- [ ] Posted the working title and two-sentence summary in the Moodle news forum

## References

- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- A. Criminisi, I. Reid and A. Zisserman, "Single View Metrology", ICCV 1999.
- Z. Zhang, Y. Song and H. Qi, "Age Progression/Regression by Conditional Adversarial Autoencoder", CVPR 2017 (UTKFace dataset).
- G. Fanelli et al., "Random Forests for Real Time 3D Face Analysis", IJCV 2013 (BIWI head pose dataset).
