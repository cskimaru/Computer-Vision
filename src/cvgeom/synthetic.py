"""A synthetic test scene with a perfectly known answer.

Before trusting the pipeline on phone photos, we test it on an image we drew ourselves,
where every vanishing point and every height is known exactly. The scene is a tiled floor
with a few boxes and a door frame on it, seen by a pinhole camera that looks slightly
down and to the side (so all three vanishing points are finite, like in a real photo).

World frame: X and Y lie on the floor, Z points up. Units: centimetres.
"""
from dataclasses import dataclass, field

import numpy as np


def look_at(C, target, up=(0.0, 0.0, 1.0)):
    """Rotation R (world -> camera) for a camera at C looking at `target`.

    Camera axes: x to the right, y down in the image, z forward (out of the lens).
    """
    C, target, up = (np.asarray(a, float) for a in (C, target, up))
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.vstack([r, d, f])


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray            # camera centre in world coordinates
    width: int
    height: int

    @property
    def P(self):
        """3x4 projection matrix P = K [R | -R C]."""
        return self.K @ np.hstack([self.R, (-self.R @ self.C)[:, None]])

    def project(self, X):
        """Project 3D world points (N x 3) to pixels (N x 2)."""
        X = np.atleast_2d(np.asarray(X, float))
        x = (self.P @ np.hstack([X, np.ones((len(X), 1))]).T).T
        return x[:, :2] / x[:, 2:3]

    def depth(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return (self.R @ (X - self.C).T)[2]

    def vanishing_point(self, direction):
        """Image of the point at infinity in a 3D direction (homogeneous 3-vector)."""
        return self.P @ np.append(np.asarray(direction, float), 0.0)

    def horizon(self):
        """Vanishing line of the ground plane: the line through the X and Y vanishing points."""
        return np.cross(self.vanishing_point([1, 0, 0]), self.vanishing_point([0, 1, 0]))


def make_camera(width=1280, height=960, focal=1000.0, cam_height=150.0,
                yaw_deg=35.0, pitch_deg=-12.0, distance=500.0):
    """A camera `cam_height` cm above the floor, looking at a point `distance` cm away.

    yaw turns it to the side (so both floor directions converge), pitch tilts it down
    (so vertical lines converge below the image, like a real hand-held photo).
    """
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    C = np.array([0.0, 0.0, cam_height])
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    R = look_at(C, C + distance * fwd)
    return Camera(K, R, C, width, height)


@dataclass
class Box:
    name: str
    x: float          # front-left corner on the floor (cm)
    y: float
    w: float          # size along X, Y, Z (cm)
    d: float
    h: float

    def corners(self):
        x0, y0 = self.x, self.y
        x1, y1 = x0 + self.w, y0 + self.d
        bottom = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]
        top = [(x, y, self.h) for x, y, _ in bottom]
        return np.array(bottom, float), np.array(top, float)

    def edges(self):
        b, t = self.corners()
        e = [(b[i], b[(i + 1) % 4]) for i in range(4)]
        e += [(t[i], t[(i + 1) % 4]) for i in range(4)]
        e += [(b[i], t[i]) for i in range(4)]
        return e

    def measure_edge(self):
        """The vertical edge nearest the camera: its bottom and top in 3D."""
        b, t = self.corners()
        return b[0], t[0]


@dataclass
class Scene:
    camera: Camera
    objects: list = field(default_factory=list)
    floor_extent: tuple = (-300.0, 500.0, 150.0, 1100.0)   # x_min, x_max, y_min, y_max
    tile: float = 50.0


def default_scene(**camera_kwargs):
    cam = make_camera(**camera_kwargs)
    objects = [
        Box("door_frame", 60, 820, 90, 8, 200.0),      # the reference (known height)
        Box("box_small", 120, 380, 40, 40, 45.0),
        Box("chair_like", 250, 520, 45, 45, 88.0),
        Box("cabinet", 420, 380, 60, 40, 120.0),
        Box("person_like", 480, 700, 40, 30, 172.0),
    ]
    return Scene(cam, objects)


def _clip_segment_in_front(cam, A, B, near=10.0):
    """Cut a 3D segment so that it stays in front of the camera."""
    za, zb = cam.depth(A)[0], cam.depth(B)[0]
    if za < near and zb < near:
        return None
    if za < near:
        A = A + (near - za) / (zb - za) * (B - A)
    elif zb < near:
        B = A + (near - za) / (zb - za) * (B - A)
    return A, B


def scene_segments_3d(scene):
    """All 3D straight edges of the scene, labelled 'x', 'y' or 'z' by direction."""
    segs = []
    x0, x1, y0, y1 = scene.floor_extent
    for x in np.arange(x0, x1 + 1e-6, scene.tile):
        segs.append(("y", np.array([x, y0, 0.0]), np.array([x, y1, 0.0])))
    for y in np.arange(y0, y1 + 1e-6, scene.tile):
        segs.append(("x", np.array([x0, y, 0.0]), np.array([x1, y, 0.0])))
    for obj in scene.objects:
        for A, B in obj.edges():
            d = np.abs(B - A)
            segs.append(("xyz"[int(np.argmax(d))], A, B))
    return segs


def render(scene, noise_sigma=4.0, blur=1, seed=0):
    """Draw the scene as a grey image with OpenCV and return (image, ground_truth dict)."""
    import cv2

    cam = scene.camera
    rng = np.random.default_rng(seed)
    img = np.full((cam.height, cam.width), 200, np.uint8)

    # floor tiles: alternate shading so the image has real edges, not only thin lines
    x0, x1, y0, y1 = scene.floor_extent
    for i, x in enumerate(np.arange(x0, x1, scene.tile)):
        for j, y in enumerate(np.arange(y0, y1, scene.tile)):
            quad = np.array([[x, y, 0], [x + scene.tile, y, 0],
                             [x + scene.tile, y + scene.tile, 0], [x, y + scene.tile, 0]], float)
            if np.any(cam.depth(quad) < 10):
                continue
            pts = cam.project(quad).round().astype(np.int32)
            cv2.fillPoly(img, [pts], 150 if (i + j) % 2 else 120)

    # boxes: draw far ones first so near ones cover them (painter's algorithm)
    order = sorted(scene.objects, key=lambda o: -cam.depth(np.array([[o.x, o.y, 0]]))[0])
    for obj in order:
        b, t = obj.corners()
        faces = [[b[0], b[1], t[1], t[0]], [b[1], b[2], t[2], t[1]],
                 [b[2], b[3], t[3], t[2]], [b[3], b[0], t[0], t[3]], list(t)]
        shades = [70, 95, 80, 105, 230]
        for face, shade in sorted(zip(faces, shades),
                                  key=lambda fs: -cam.depth(np.array(fs[0])).mean()):
            pts = cam.project(np.array(face)).round().astype(np.int32)
            cv2.fillPoly(img, [pts], shade)
        for A, B in obj.edges():
            p = cam.project(np.array([A, B])).round().astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), 30, 2, cv2.LINE_AA)

    if blur:
        img = cv2.GaussianBlur(img, (2 * blur + 1, 2 * blur + 1), 0)
    if noise_sigma:
        img = np.clip(img + rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), ground_truth(scene)


def ground_truth(scene):
    """Exact vanishing geometry and the base/top pixels of every object."""
    cam = scene.camera
    gt = {
        "vp_x": cam.vanishing_point([1, 0, 0]).tolist(),
        "vp_y": cam.vanishing_point([0, 1, 0]).tolist(),
        "vp_z": cam.vanishing_point([0, 0, 1]).tolist(),
        "horizon": cam.horizon().tolist(),
        "camera_height": float(cam.C[2]),
        "objects": {},
    }
    for obj in scene.objects:
        B, T = obj.measure_edge()
        b, t = cam.project(np.array([B, T]))
        gt["objects"][obj.name] = {"base": b.tolist(), "top": t.tolist(), "height": obj.h}
    return gt
