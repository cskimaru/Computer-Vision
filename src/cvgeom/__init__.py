"""cvgeom: small, well-commented geometry helpers for the Computer Vision course.

Each file matches a lecture:
    homogeneous.py   -> Scene Geometry I  (homogeneous coordinates, points and lines)
    transforms2d.py  -> Scene Geometry I  (translation, rotation, similarity, affine, projective)
    rotations3d.py   -> Scene Geometry I  (3D rotation: Euler angles, axis/angle, quaternions)
    projection.py    -> Scene Geometry II (orthography, scaled orthography, para-perspective, perspective)
    vanishing.py     -> Scene Geometry II (vanishing points and the vanishing line)

Research project (document rectification):
    homography.py    -> our own DLT, warp, and the plane pose / viewing angle from H and K
    document.py      -> page corner detection, sub-pixel refinement, aspect ratio, rectification
    doc_synthetic.py -> the A4 test sheet with ArUco markers and synthetic photos of it
    marker_eval.py   -> marker reprojection error (mm): H from 4 corners, markers mapped back with H^-1

Backup project (single-view metrology):
    metrology.py     -> heights from the horizon, the vertical VP and one reference height
    vp_detect.py     -> automatic line segments and vanishing points (LSD + RANSAC)
    synthetic.py     -> a rendered test scene with an exactly known answer
    overlay.py       -> the annotated diagnostic image
    svm.py           -> the full pipeline for one annotated photo

Import it from a script in this repo like this:
    import sys; sys.path.insert(0, "src")
    from cvgeom import homogeneous as hg
"""
