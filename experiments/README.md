# experiments/

Code for the research topic (Report 2): **a geometry-aware smart vending machine.**

Nothing here yet on purpose. The method comes from your Report 1 approach (written without
GenAI), so the pipeline is built after Dec 22. What can be prepared now does not depend on
the method:

1. **Pick the recording spot.** A real vending machine on campus, or a mock-up (a laptop screen
   on a table). Fix the camera at a known height.
2. **Mark the floor** with tape at known distances (for example 1, 2, 3 and 4 m from the machine).
   These give ground truth for distance.
3. **Calibrate the camera** after the camera-model lecture (Dec 15 and 18): print a checkerboard,
   take about 15 photos of it, and store them in `data/calibration/`.
4. **Record short clips** of volunteers (with their consent) walking past and walking towards the
   machine. Write down each person's real height. Store clips in `data/recordings/`.
5. **Download public data** for the recognition part (UTKFace for age and gender, BIWI for head pose).

Planned layout once the approach is chosen:

```
experiments/
  calibrate.py         # camera intrinsics from the checkerboard photos
  locate_person.py     # where the person is on the floor, distance, direction
  head_pose.py         # is the person facing the screen?
  age_gender.py        # recognition part (pretrained model)
  choose_ad.py         # rules from (age group, gender, approaching, looking) to products
  evaluate.py          # distance error (cm), head-pose error (degrees), accuracy per group
```
