"""Draw the diagnostic picture for the report: edges by group, horizon, vertical rays, heights."""
import numpy as np

# BGR colours (OpenCV order). Chosen to stay distinct for colour-blind readers.
COLOURS = {0: (60, 180, 75), 1: (230, 140, 30), 2: (200, 60, 200), -1: (160, 160, 160)}
HORIZON = (40, 40, 230)
REF = (0, 200, 255)
TARGET = (255, 200, 0)


def _line_in_image(line, w, h):
    """Two image-border points of a homogeneous line, or None if it misses the image."""
    a, b, c = line
    pts = []
    if abs(b) > 1e-12:
        for x in (0, w - 1):
            y = -(a * x + c) / b
            if 0 <= y <= h - 1:
                pts.append((x, y))
    if abs(a) > 1e-12:
        for y in (0, h - 1):
            x = -(b * y + c) / a
            if 0 <= x <= w - 1:
                pts.append((x, y))
    return pts[:2] if len(pts) >= 2 else None


def _p(x):
    return int(round(x[0])), int(round(x[1]))


def _fmt_vp(v):
    if abs(v[2]) < 1e-9 * np.linalg.norm(v[:2]):
        return "at infinity"
    return f"({v[0] / v[2]:.0f}, {v[1] / v[2]:.0f})"


def draw(image, geom, measurements=(), reference=None, unit="cm", show_segments=True):
    """Return a copy of `image` with the vanishing geometry and the measurements drawn on it.

    measurements: list of dicts with name, base, top, height (estimate), optional true_height.
    reference:    dict with base, top, height.
    """
    import cv2

    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    thick = max(1, int(round(max(h, w) / 700)))

    if show_segments and len(geom.segments):
        for s, lab in zip(geom.segments, geom.labels):
            cv2.line(out, _p(s[:2]), _p(s[2:]), COLOURS.get(int(lab), COLOURS[-1]), thick, cv2.LINE_AA)

    ends = _line_in_image(geom.horizon, w, h)
    if ends:
        cv2.line(out, _p(ends[0]), _p(ends[1]), HORIZON, thick + 1, cv2.LINE_AA)
        cv2.putText(out, "horizon (ground vanishing line)", (int(ends[0][0]) + 10, int(ends[0][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, HORIZON, thick, cv2.LINE_AA)

    items = []
    if reference is not None:
        items.append((reference, REF, f"REF {reference['height']:.0f} {unit}"))
    for m in measurements:
        label = f"{m['name']}: {m['height']:.1f} {unit}"
        if m.get("true_height"):
            err = 100 * (m["height"] - m["true_height"]) / m["true_height"]
            label += f" (true {m['true_height']:.0f}, {err:+.1f}%)"
        items.append((m, TARGET, label))

    vz = np.asarray(geom.vz, float)
    for m, col, label in items:
        b = np.asarray(m["base"], float)
        t = np.asarray(m["top"], float)
        # the ray from the top through the base towards the vertical vanishing point
        d = (vz[:2] / vz[2] - t) if abs(vz[2]) > 1e-12 else vz[:2] * np.sign(vz[:2] @ (b - t))
        d = d / np.linalg.norm(d)
        far = t + d * 4 * (w + h)
        ok, p1, p2 = cv2.clipLine((0, 0, w, h), _p(t), _p(far))
        if ok:
            cv2.line(out, p1, p2, col, 1, cv2.LINE_AA)
        cv2.line(out, _p(b), _p(t), col, thick + 1, cv2.LINE_AA)
        cv2.circle(out, _p(b), 4 * thick, col, -1, cv2.LINE_AA)
        cv2.circle(out, _p(t), 4 * thick, col, thick, cv2.LINE_AA)
        org = (int(t[0]) + 8, int(t[1]) - 8)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, col, thick, cv2.LINE_AA)

    legend = [
        (f"vertical VP {_fmt_vp(geom.vz)}", COLOURS[0]),
        (f"ground VP 1 {_fmt_vp(geom.vh1)}", COLOURS[1]),
        (f"ground VP 2 {_fmt_vp(geom.vh2)}", COLOURS[2]),
    ]
    for i, (txt, col) in enumerate(legend):
        y = 22 * thick * (i + 1)
        cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * thick, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * thick, col, thick, cv2.LINE_AA)
    return out
