# Exercise report 1

**Due:** Dec 22, 2026, on Moodle. Based on Scene Geometry I and II (Lectures 2 to 5).

## ① Partner
- Partner name:
- Partner nationality:
- My nationality:

_Rules: exactly one partner, of a different nationality, and the partnership must be mutual._

## ② My own approach (NO generative AI)
_Write this part entirely yourself, using what you learned in Scene Geometry I and II. Do not
read part ③ or the project explainer doc first if you want your approach to be truly your own._

## ③ Approach suggested by generative AI

- **Tool:** Claude (Anthropic), used through Claude Code
- **Model and version:** Claude Opus 5.5 (`claude-opus-5-5`)
- **Date:** Dec 6, 2026
- **Prompt used:**

  > My research topic is a smart advertising vending machine: a camera on the machine estimates
  > the age group and gender of an approaching person and shows products they are likely to buy.
  > Using only the knowledge from Scene Geometry I (homogeneous coordinates, 2D transformations,
  > 3D rotation) and Scene Geometry II (projection models, vanishing points, single-view
  > metrology), propose an approach for the geometric parts of this system, and explain how each
  > step could be validated.

- **Approach suggested by GenAI:**

  1. **Locate the person on the floor with a homography (Scene Geometry I).** The floor is a
     plane, so the mapping from floor points to image points is a 2D projective transformation,
     a 3×3 matrix H in homogeneous coordinates. Mark at least four points on the floor at known
     positions (for example tape at 1 m intervals), find their pixel positions, and solve for H.
     For each person, take the image point where their feet touch the floor, apply H⁻¹, and divide
     by the third coordinate to get floor coordinates in metres. A similarity or affine transform
     is not enough, because a tilted camera does not keep parallel floor lines parallel.
  2. **Decide whether the person is approaching.** Track the floor position over a few frames.
     The change in position gives walking direction and speed; the person is "approaching" if the
     direction points towards the machine and the distance is falling.
  3. **Describe head orientation with 3D rotation (Scene Geometry I).** Represent the head's
     orientation as yaw, pitch and roll (Euler angles), because thresholds such as "yaw within
     ±20°" are easy to state. Gimbal lock is not a practical problem, since a head never pitches
     to ±90°. Quaternions would be better only for smoothing the angle over time.
  4. **Choose a projection model for the face (Scene Geometry II).** A face about 15 cm deep seen
     from 2 to 4 m away is small compared with its distance, so scaled orthography is a reasonable
     approximation for estimating head orientation; full perspective is more accurate close up.
  5. **Estimate distance from apparent face size (Scene Geometry II).** Under perspective
     projection, image size ≈ f × real size / distance, so an average real face width gives a
     rough distance as a cross-check of step 1.
  6. **Measure height from one image (Scene Geometry II, Criminisi et al. 1999).** Find the
     floor's vanishing line from two sets of parallel floor lines, and the vertical vanishing
     point. With one object of known height in the scene, the ratio of heights can be measured
     for each person, giving a cue for adult vs child.

- **Validation suggested by GenAI:** floor position error against tape marks (cm); approach
  detection tested with people walking past vs towards the machine; head angle against targets
  at known angles; height against measured heights.

_Note: PnP and camera calibration, which turn step 3 into numbers, come in later lectures
(camera model, SfM handout 8). Report 1 only needs the Scene Geometry I and II parts._

## ④ My partner's approach and how it differs
_Explain your partner's idea, and compare it with your approach (②) and the GenAI approach (③)._

## Also in the Lecture 3 slides: choosing a projection model
Select orthography, scaled orthography, perspective or para-perspective for each case, and explain why:
1. Real-time detection of camera posture while taking a distant view.
2. Real-time detection of many small objects of the same size at different distances.
3. Retrospective detection of the 3D shape of a small object in a close-up image.

_Check on Moodle whether this is part of Report 1 this year. `examples/03_projection_models.py` lets you compare the models visually._
