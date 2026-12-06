# experiments/

Code for the research topic (Report 2): **split-scene 3D reconstruction across multiple clouds.**

Nothing here yet on purpose. The method comes from your Report 1 approach (written without
GenAI), so the pipeline is built after Dec 22. What can be prepared now does not depend on
the method:

1. **Collect the data.** 40 to 150 overlapping photos of one small object on a table, all from
   the same phone, plus one tape-measured distance in the scene. Put them in `data/scene01/`.
2. **Calibrate the phone** after the camera-model lecture (Dec 15 and 18): print a checkerboard,
   take about 15 photos of it, and store them in `data/calibration/`.
3. **Set up the "clouds".** The smallest version is two or three MinIO buckets on your own
   machine, each standing in for one provider.

Planned layout once the approach is chosen:

```
experiments/
  split_photos.py      # decide which provider gets which photos
  run_provider.py      # what each provider computes on its own share
  merge.py             # bring the partial results into one world frame
  evaluate.py          # reprojection error, measured vs real lengths, per-provider coverage
```
