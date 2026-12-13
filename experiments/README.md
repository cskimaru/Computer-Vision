# Document rectification experiments

Project: **Evaluating Homography-Based Document Rectification**.

The intended pipeline is: load a photograph; obtain four page corners manually or automatically; estimate a 3×3 homography; warp the page to a rectangular output; save the output and measurements.

## Manual selection
The program displays the photograph. Click the corners in this order: top-left, top-right, bottom-right, bottom-left. Press Enter to accept, R to reset, and Esc to cancel.

## Automatic baseline
Use grayscale conversion, blur, Canny edges, contour extraction and polygon approximation to identify a four-corner page contour. This baseline can fail under shadows, clutter, low contrast, blur, cropping or page curvature. It is not a trained detector.

## Evaluation
Compare the methods on the same photographs. Use independent internal reference marks or known printed distances to measure geometric error. Report corner localization error, independent reprojection/layout error, success rate and failure cases. Do not report only the fitting error on the same four points used to estimate H.

Record capture conditions. A homography assumes a planar document; it cannot flatten a curled page. Camera viewing angle must be recorded with a repeatable physical setup or measured tilt fixture; it cannot simply be inferred as an exact angle from the photograph without additional assumptions.
