"""Step 0: draw a synthetic photo with a known answer and save it with its annotation.

    python experiments/single_view_metrology/make_synthetic.py

Writes data/single_view_metrology/synthetic/scene_00.png and scene_00.json (same format as
your real photos), so every other script can be tried before you have taken any photos.
"""
import json

import cv2
import numpy as np

from _paths import DATA
from cvgeom import synthetic as sy


def simulated_hand_lines(scene, per_group=3, click_sigma=1.5, seed=0):
    """Imitate a person drawing 3 edges per direction by hand (with ~1.5 px click error).

    A careful person picks long edges, so we take the longest visible ones in each direction.
    """
    rng = np.random.default_rng(100 + seed)
    cam = scene.camera
    groups = {"x": [], "y": [], "z": []}
    for lab, A, B in sy.scene_segments_3d(scene):
        p = cam.project(np.array([A, B]))
        inside = np.all((p[:, 0] > 0) & (p[:, 0] < cam.width) & (p[:, 1] > 0) & (p[:, 1] < cam.height))
        if inside and min(cam.depth(A)[0], cam.depth(B)[0]) > 50:
            groups[lab].append(p)
    pick = {}
    for lab, segs in groups.items():
        idx = np.argsort([-np.linalg.norm(q[1] - q[0]) for q in segs])[:per_group]
        pick[lab] = [(segs[i] + rng.normal(0, click_sigma, (2, 2))).round(1).tolist() for i in idx]
    return {"vertical": pick["z"], "ground_1": pick["y"], "ground_2": pick["x"]}


def main(n_scenes=3):
    out = DATA / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    # a few camera set-ups: different tilt, turn and height, like different photos
    setups = [dict(), dict(yaw_deg=25, pitch_deg=-18, cam_height=165),
              dict(yaw_deg=45, pitch_deg=-8, cam_height=120)]
    for k, cam in enumerate(setups[:n_scenes]):
        scene = sy.default_scene(**cam)
        img, gt = sy.render(scene, seed=k)
        name = f"scene_{k:02d}"
        cv2.imwrite(str(out / f"{name}.png"), img)
        objs = gt["objects"]
        ann = {
            "image": f"{name}.png",
            "unit": "cm",
            "reference": {"name": "door_frame", **{k2: objs["door_frame"][k2] for k2 in ("base", "top")},
                          "height": objs["door_frame"]["height"]},
            "targets": [{"name": n, "base": o["base"], "top": o["top"], "true_height": o["height"]}
                        for n, o in objs.items() if n != "door_frame"],
            "ground_truth": {k2: gt[k2] for k2 in ("vp_x", "vp_y", "vp_z", "horizon", "camera_height")},
            "K": scene.camera.K.tolist(),
            "lines": simulated_hand_lines(scene, seed=k),
        }
        (out / f"{name}.json").write_text(json.dumps(ann, indent=2))
        print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
