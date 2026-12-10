"""Make the printable A4 test sheet (PDF and PNG) with ArUco markers at known positions.

    python experiments/document_rectification/make_test_sheet.py

Print test_sheet_A4.pdf at 100 % ("actual size", NOT "fit to page"), then check with a ruler
that the line at the bottom is 150 mm long. The markers give the ground-truth homography of
every photo, so you never have to click corners to know the right answer.
"""
import matplotlib.pyplot as plt

from _paths import RESULTS
from cvgeom import doc_synthetic as ds


def main():
    dpi = 300
    img = ds.make_sheet(px_per_mm=dpi / 25.4)
    png = RESULTS / "test_sheet_A4.png"
    plt.imsave(png, img, cmap="gray", vmin=0, vmax=255)
    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.axis("off")
    pdf = RESULTS / "test_sheet_A4.pdf"
    fig.savefig(pdf, dpi=dpi)
    print("saved", pdf, "and", png)
    print("Print at 100 % (actual size). Check: the bottom line must measure 150 mm.")


if __name__ == "__main__":
    main()
