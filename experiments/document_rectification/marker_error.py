"""Marker reprojection error (mm) vs viewing angle, for clicked and automatic page corners.

    # 1. Try it now, before you have photos: makes synthetic photos at 0, 5, ..., 60 degrees
    python experiments/document_rectification/marker_error.py --synthetic

    # 2. Real photos: list them in angles.csv first (this writes a template to fill in)
    python experiments/document_rectification/marker_error.py data/document_rectification/angle_photos --make-csv

    # 3. Evaluate the real photos
    python experiments/document_rectification/marker_error.py data/document_rectification/angle_photos

How the error is calculated (see src/cvgeom/marker_eval.py for the code):
  * H (page mm -> image px) is estimated from the 4 page corners ONLY, with our own DLT.
    Corner methods: "manual" = your clicks from annotate_corners.py (<photo>.corners.json),
                    "auto"   = the automatic detector (contours + sub-pixel line fit).
  * The 8 ArUco markers are found in the photo: 32 marker corners with pixel positions (u_i, v_i)
    and known page positions (X_i, Y_i) in mm.
  * Each marker point is mapped back to the page, (X^_i, Y^_i) = H^-1 (u_i, v_i) (divide by w),
    and its error is e_i = sqrt((X^_i - X_i)^2 + (Y^_i - Y_i)^2) in mm.
  * Per photo we report the mean and the max of e_i. The same is done with OpenCV's
    homography (cv2.getPerspectiveTransform) to check our DLT.

angles.csv has one row per photo:   file,angle_deg,note
  angle_deg is what the level app showed (0 = phone parallel to the desk / straight above).

Outputs (in results/document_rectification/<folder name>/):
  per_photo.csv        one row per photo and corner method
  by_angle.csv         mean and spread per angle and method
  error_vs_angle.png   the plot for the report
  overlays/            (with --overlays) each photo with the corners and the mapped markers drawn
"""
import argparse
import csv
import json
import pathlib

import cv2
import matplotlib.pyplot as plt
import numpy as np

from _camera import load_camera
from _paths import DATA, RESULTS
from cvgeom import doc_synthetic as ds
from cvgeom import document as dc
from cvgeom import homography as hm
from cvgeom import marker_eval as me

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
METHODS = {"manual": ("#257de0", "o", "manual (clicked corners)"),
           "auto": ("#f47230", "s", "automatic (detected corners)")}


# ---------------------------------------------------------------- synthetic photos
def make_synthetic(folder, angles, shots, click_sigma, level_err, seed=0):
    """Render photos of the test sheet like the real experiment, with known answers.

    For each nominal angle (what the level app would show) the true tilt differs by up to
    +-level_err degrees, the tilt direction and the phone's roll vary a little, and the
    "manual" corners are the true corners plus Gaussian click noise.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for ang in angles:
        for k in range(shots):
            true_ang = max(0.0, ang + rng.uniform(-level_err, level_err))
            yaw, roll = rng.uniform(-20, 20), rng.uniform(-10, 10)
            img, H, K = ds.render_photo(true_ang, yaw, roll, seed=1000 * ang + k)
            name = f"synth_{ang:02d}deg_{k + 1}.jpg"
            cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            clicks = hm.apply(H, ds.page_corners_mm()) + rng.normal(0, click_sigma, (4, 2))
            (folder / name).with_suffix(".corners.json").write_text(json.dumps(
                {"image": name, "corners": clicks.tolist(), "seconds": None,
                 "note": f"simulated clicks, sigma {click_sigma} px"}, indent=2))
            rows.append({"file": name, "angle_deg": ang, "note": f"true angle {true_ang:.2f}"})
        print(f"rendered {ang:2d} deg x {shots}")
    write_csv(folder / "angles.csv", rows, ["file", "angle_deg", "note"])
    # the synthetic camera's K, so the measured-angle column works too
    (folder / "camera_synthetic.json").write_text(json.dumps({"K": K.tolist()}))
    return folder


# ---------------------------------------------------------------- helpers
def write_csv(path, rows, keys):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_angles(folder):
    f = folder / "angles.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found. Run again with --make-csv to write a template, "
                         "then fill in the angle of every photo.")
    out = {}
    with open(f, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            name, a = (r.get("file") or "").strip(), (r.get("angle_deg") or "").strip()
            if not name:
                continue
            if not a:
                print(f"  {name}: no angle in angles.csv, skipped")
                continue
            out[name] = float(a)
    return out


def make_csv_template(folder):
    f = folder / "angles.csv"
    if f.exists():
        raise SystemExit(f"{f} already exists; not overwriting it.")
    photos = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not photos:
        raise SystemExit(f"no photos in {folder}")
    write_csv(f, [{"file": p, "angle_deg": "", "note": ""} for p in photos], ["file", "angle_deg", "note"])
    print(f"wrote {f} with {len(photos)} photos. Open it in Excel, fill in angle_deg, save as CSV.")


def draw_overlay(img, corners, markers, H, path):
    """Photo with the 4 corners used (green) and where H puts each marker point (red)."""
    out = img.copy()
    cv2.polylines(out, [np.round(corners).astype(np.int32)], True, (0, 200, 0), 2)
    for i, c in enumerate(corners):
        cv2.putText(out, "TL TR BR BL".split()[i], tuple(int(v) for v in c + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 0), 2)
    known = ds.marker_corners_mm()
    for mid, px in markers.items():
        pred = hm.apply(H, known[mid])          # where the page model says the marker should be
        for p, q in zip(px, pred):
            cv2.circle(out, tuple(int(round(v)) for v in p), 4, (255, 0, 0), 1)
            cv2.drawMarker(out, tuple(int(round(v)) for v in q), (0, 0, 255), cv2.MARKER_CROSS, 8, 1)
    cv2.imwrite(str(path), out)


# ---------------------------------------------------------------- evaluation
def evaluate_folder(folder, out_dir, use_auto=True, hfov=None, overlays=False):
    angles = read_angles(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    if overlays:
        (out_dir / "overlays").mkdir(exist_ok=True)
    synth_cam = folder / "camera_synthetic.json"
    rows = []
    for name, angle in sorted(angles.items(), key=lambda kv: (kv[1], kv[0])):
        f = folder / name
        img = cv2.imread(str(f))
        if img is None:
            print(f"  {name}: could not read, skipped")
            continue
        size = (img.shape[1], img.shape[0])
        if synth_cam.exists():
            K, dist = np.array(json.loads(synth_cam.read_text())["K"]), None
        else:
            K, dist, _ = load_camera(size, hfov)
        if dist is not None and np.any(dist):
            img = cv2.undistort(img, K, dist)  # remove lens distortion first (a homography can't model it)

        markers = me.detect_markers_by_id(img)
        if len(markers) < 2:
            print(f"  {name}: only {len(markers)} markers found, skipped")
            continue
        # the real tilt, measured from the markers (needs K): a check on the level app reading
        page_pts = np.vstack([ds.marker_corners_mm()[m] for m in sorted(markers)])
        img_pts = np.vstack([markers[m] for m in sorted(markers)])
        measured = hm.viewing_angle_deg(hm.dlt(page_pts, img_pts), K) if len(markers) >= 3 else float("nan")

        methods = {}
        cj = f.with_suffix(".corners.json")
        if cj.exists():
            methods["manual"] = dc.order_corners(json.loads(cj.read_text())["corners"])
        if use_auto:
            methods["auto"] = dc.detect_corners(img)
        for m, corners in methods.items():
            row = {"file": name, "angle_deg": angle, "method": m, "measured_angle_deg": round(measured, 1),
                   "n_markers": len(markers)}
            if corners is None:
                row["found"] = False
                print(f"  {name} [{m}]: no page found")
            else:
                r = me.evaluate_photo(corners, markers)
                row["found"] = True
                row.update({k: (v if k == "dlt_vs_opencv_mm" else round(v, 4)) if isinstance(v, float) else v
                            for k, v in r.items()
                            if k not in ("corners", "H")})
                if overlays:
                    draw_overlay(img, r["corners"], markers, r["H"], out_dir / "overlays" / f"{f.stem}_{m}.jpg")
            rows.append(row)
        done = [r for r in rows if r["file"] == name and r.get("found")]
        print(f"  {name}: angle {angle:g} (measured {measured:.1f}) " +
              ", ".join(f"{r['method']} mean {r['mean_err_mm']:.2f} / max {r['max_err_mm']:.2f} mm" for r in done))
    if not rows:
        raise SystemExit("no usable photos")

    keys = ["file", "angle_deg", "method", "found", "measured_angle_deg", "n_markers", "n_points",
            "mean_err_mm", "max_err_mm", "mean_err_mm_opencv", "max_err_mm_opencv", "dlt_vs_opencv_mm", "label_shift"]
    write_csv(out_dir / "per_photo.csv", rows, keys)

    summary = summarise(rows)
    write_csv(out_dir / "by_angle.csv", summary, list(summary[0].keys()))
    print_table(summary)
    worst = max((r["dlt_vs_opencv_mm"] for r in rows if r.get("found")), default=0.0)
    print(f"\nOur DLT vs OpenCV: marker positions differ by at most {worst:.2e} mm over all photos.")
    plot(rows, summary, out_dir / "error_vs_angle.png", folder.name)
    print("saved", out_dir)
    return rows, summary


def summarise(rows):
    out = []
    for a in sorted({r["angle_deg"] for r in rows}):
        for m in METHODS:
            sel = [r for r in rows if r["angle_deg"] == a and r["method"] == m]
            if not sel:
                continue
            ok = [r for r in sel if r["found"]]
            mean = np.array([r["mean_err_mm"] for r in ok]) if ok else np.array([np.nan])
            mx = np.array([r["max_err_mm"] for r in ok]) if ok else np.array([np.nan])
            out.append({"angle_deg": a, "method": m, "photos": len(sel), "found": len(ok),
                        "mean_err_mm": round(float(np.mean(mean)), 3),
                        "mean_err_sd_mm": round(float(np.std(mean, ddof=1)), 3) if len(ok) > 1 else "",
                        "max_err_mm": round(float(np.mean(mx)), 3),
                        "worst_max_err_mm": round(float(np.max(mx)), 3)})
    return out


def print_table(summary):
    print(f"\n{'angle':>5} {'method':>7} {'found':>6} {'mean err mm':>12} {'sd':>6} {'max err mm':>11} {'worst':>6}")
    for s in summary:
        sd = f"{s['mean_err_sd_mm']:.2f}" if s["mean_err_sd_mm"] != "" else "-"
        print(f"{s['angle_deg']:5g} {s['method']:>7} {s['found']:>2}/{s['photos']:<3} {s['mean_err_mm']:12.2f} "
              f"{sd:>6} {s['max_err_mm']:11.2f} {s['worst_max_err_mm']:6.2f}")


def plot(rows, summary, path, label):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    jitter = {"manual": -0.6, "auto": 0.6}            # side by side, so the dots don't overlap
    for ax, key, title in ((axes[0], "mean_err_mm", "Mean marker error per photo"),
                           (axes[1], "max_err_mm", "Max marker error per photo")):
        for m, (color, mk, lab) in METHODS.items():
            pts = [r for r in rows if r["method"] == m and r.get("found")]
            if not pts:
                continue
            ax.scatter([r["angle_deg"] + jitter[m] for r in pts], [r[key] for r in pts], s=22, color=color,
                       marker=mk, alpha=0.35, linewidths=0)
            s = [x for x in summary if x["method"] == m and x["found"]]
            ax.plot([x["angle_deg"] + jitter[m] for x in s], [x[key] for x in s], "-", marker=mk, ms=7,
                    lw=2, color=color, label=lab)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("viewing angle from the level app (degrees)")
        ax.set_ylabel("error on the page (mm)")
        ax.set_ylim(bottom=0)
        ax.grid(color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    angles = sorted({r["angle_deg"] for r in rows})
    if len(angles) > 1 and all(float(a).is_integer() for a in angles):
        step = 5 if len(angles) > 6 else 1
        axes[0].set_xticks([a for a in angles if a % step == 0])
    axes[0].legend(fontsize=8, frameon=False, loc="upper left", title="dots = single photos, line = mean",
                   title_fontsize=8)
    fig.suptitle(f"Rectification error at the 32 printed marker points ({label})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="folder with the photos and angles.csv")
    ap.add_argument("--synthetic", action="store_true", help="render synthetic photos first, then evaluate them")
    ap.add_argument("--make-csv", action="store_true", help="write an angles.csv template for the folder and stop")
    ap.add_argument("--max-angle", type=int, default=60)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--shots", type=int, default=3, help="synthetic photos per angle")
    ap.add_argument("--click-sigma", type=float, default=1.5, help="simulated click noise (px)")
    ap.add_argument("--level-error", type=float, default=2.0, help="simulated level-app error (+- degrees)")
    ap.add_argument("--no-auto", action="store_true", help="skip the automatic corner detector")
    ap.add_argument("--hfov", type=float, default=None, help="guess of the horizontal field of view if no camera.json")
    ap.add_argument("--overlays", action="store_true", help="save each photo with corners and markers drawn")
    args = ap.parse_args()

    if args.synthetic:
        folder = pathlib.Path(args.folder) if args.folder else DATA / "synthetic_angles"
        make_synthetic(folder, list(range(0, args.max_angle + 1, args.step)), args.shots,
                       args.click_sigma, args.level_error)
    elif args.folder:
        folder = pathlib.Path(args.folder)
    else:
        ap.error("give a photo folder, or --synthetic")
    if args.make_csv:
        make_csv_template(folder)
        return
    evaluate_folder(folder, RESULTS / folder.name, use_auto=not args.no_auto, hfov=args.hfov,
                    overlays=args.overlays)


if __name__ == "__main__":
    main()
