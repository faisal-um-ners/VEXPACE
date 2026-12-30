"""Draw docs/images/conformal_corners.png: the corner cells of a groove in VEXPACE and in WarpX."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METAL, LINE = "#C9CDD3", "#8A9099"
with plt.rc_context({"font.size": 9}):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    for ax, title in zip(axes, ("VEXPACE conformal", "WarpX conformal (ect)")):
        for x, y, w, h in ((-3, -1, 12, 1), (-3, 0, 3, 6), (6, 0, 3, 6)):
            ax.add_patch(plt.Rectangle((x, y), w, h, color=METAL, lw=0))
        for k in range(-3, 10):
            ax.plot([k, k], [-1, 9], color=LINE, lw=.4)
        for k in range(-1, 10):
            ax.plot([-3, 9], [k, k], color=LINE, lw=.4)
        if title.startswith("WarpX"):
            for x, s in ((0, 1), (6, -1)):
                ax.add_patch(plt.Polygon([(x, 0), (x + s, 0), (x, 1)], color="#D55E00", lw=0))
            ax.annotate("half of the corner\ncell becomes metal", (.4, .5), (3, 3), ha="center", va="center",
                        arrowprops=dict(arrowstyle="->", lw=.8), bbox=dict(fc="white", ec="none", pad=2))
        else:
            for x in (0, 6):
                ax.add_patch(plt.Rectangle((x - 2, 4), 4, 4, fc="#0072B2", alpha=.25, lw=0))
                ax.plot(x, 6, "o", color="#0072B2", ms=5)
            ax.text(3, 2, "corner cells\nstay whole", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=2))
            ax.text(3, 8.5, "blue: field at the sharp edge corrected", ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=1))
        ax.set(title=title, xlim=(-3, 9), ylim=(-1, 9), aspect="equal", xticks=[], yticks=[])
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", "conformal_corners.png"), dpi=200)
