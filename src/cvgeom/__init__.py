"""cvgeom: small, well-commented geometry helpers for the Computer Vision course.

Each file matches a lecture:
    homogeneous.py   -> Scene Geometry I  (homogeneous coordinates, points and lines)
    transforms2d.py  -> Scene Geometry I  (translation, rotation, similarity, affine, projective)
    rotations3d.py   -> Scene Geometry I  (3D rotation: Euler angles, axis/angle, quaternions)
    projection.py    -> Scene Geometry II (orthography, scaled orthography, para-perspective, perspective)
    vanishing.py     -> Scene Geometry II (vanishing points and the vanishing line)

Import it from a script in this repo like this:
    import sys; sys.path.insert(0, "src")
    from cvgeom import homogeneous as hg
"""
