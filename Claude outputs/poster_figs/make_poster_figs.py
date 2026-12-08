"""Re-render the report's robustness and augmentation-tradeoff figures with larger text for the poster.
Uses src.report's own plotting code; only font sizes, the legend layout and the figure titles change.
Run from the repo root: python3 "Claude outputs/poster_figs/make_poster_figs.py" """
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
import matplotlib.figure
F = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
_orig = FontProperties.set_size
def _scaled(self, size):
    if isinstance(size, (int, float)):
        size = size * F
    return _orig(self, size)
FontProperties.set_size = _scaled
matplotlib.rcParams["font.size"] *= F
sys.path.insert(0, ".")
import src.report as R

NAMES = {"faceswap": "face swap", "text2img": "generated", "combined": "combined"}


def _poster_label(label):
    for code, name in NAMES.items():
        label = label.replace(code, name)
    return label


def _legend_only(fig, title, handles, labels, top):  # no suptitle: the poster header says it
    labels = [_poster_label(l) for l in labels]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8,
               labelcolor=R.INK_2, bbox_to_anchor=(0.5, 1.0), handlelength=4.5)
R._title_and_legend = _legend_only
_orig_tl = matplotlib.figure.Figure.tight_layout
def _tl(self, *a, rect=None, **k):
    if rect is not None and rect[3] >= 0.9:
        rect = (rect[0], rect[1], rect[2], 0.88 if len(self.axes) > 1 else 1.0)
    return _orig_tl(self, *a, rect=rect, **k)
matplotlib.figure.Figure.tight_layout = _tl
_orig_sup = matplotlib.figure.Figure.suptitle
matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
SHORT = {"JPEG quality": "JPEG quality", "Downscale factor": "Downscale factor",
         "Center crop (kept fraction)": "Center crop (kept)", "Gaussian blur sigma (px @512)": "Blur σ (px)",
         "Brightness factor": "Brightness factor", "Gaussian noise sigma (0-255 @512)": "Noise σ (0–255)"}
_orig_style = R._style_axis
R._style_axis = lambda ax, title: _orig_style(ax, SHORT.get(title, title))


def poster_tradeoff(table, path):
    """Poster version of plot_tradeoff: same data, colors and markers; a legend instead of
    direct labels so the larger text does not collide."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(9.0, 7.4))
    fig.patch.set_facecolor(R.SURFACE)
    ax.set_facecolor(R.SURFACE)
    for (task, harm), g in table.groupby(["train_task", "harmonized"], sort=False):
        color, marker = R.TASK_COLORS.get(task, R.INK_2), R.TASK_MARKER[bool(harm)]
        pts = {bool(a): (r["clean_auroc"], r["mean_corrupted_auroc"]) for a, r in
               zip(g["augmented"], g.to_dict("records"))}
        if False in pts and True in pts:
            ax.annotate("", xy=pts[True], xytext=pts[False],
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=3, mutation_scale=28, shrinkA=9, shrinkB=11), zorder=2)
        for aug, (x, y) in pts.items():
            ax.plot(x, y, marker=marker, ms=15, ls="none", color=color,
                    markerfacecolor=R.SURFACE if aug else color, markeredgecolor=color if aug else R.SURFACE,
                    markeredgewidth=3, zorder=3)
    ax.set_xlabel("Clean AUROC", color=R.INK_2, fontsize=10)
    ax.set_ylabel("Corrupted AUROC (mean of 30)", color=R.INK_2, fontsize=10)
    _orig_style(ax, "")
    ax.grid(axis="x", color=R.GRID, lw=0.8, zorder=0)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(R.AXIS)
    ax.set_xticks([0.97, 0.98, 0.99, 1.00])
    ax.tick_params(labelsize=9)
    names = {"faceswap": "face swap", "text2img": "generated", "combined": "combined"}
    h = [Line2D([], [], color=R.TASK_COLORS[t], lw=5) for t in names]
    def m(marker, hollow):
        return Line2D([], [], marker=marker, ms=13, ls="none", color=R.INK_2,
                      markerfacecolor=R.SURFACE if hollow else R.INK_2, markeredgewidth=3)
    h += [m("o", False), m("o", True), m("s", False), m("s", True)]
    lab = list(names.values()) + ["plain, baseline", "plain, augmented",
                                  "harmonized, baseline", "harmonized, augmented"]
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.2, labelcolor=R.INK_2,
               handlelength=1.4, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    fig.savefig(path, dpi=200, facecolor=R.SURFACE)
    plt.close(fig)


R.plot_tradeoff = poster_tradeoff
# Duke brand palette (brand.duke.edu): Royal Blue, Copper, Eno; Duke grays for text and rules.
R.TASK_COLORS.update({"faceswap": "#00539B", "text2img": "#C84E00", "combined": "#339898"})
R.INK, R.INK_2, R.MUTED, R.GRID, R.AXIS, R.SURFACE = "#262626", "#666666", "#8C8C8C", "#E5E5E5", "#B5B5B5", "#FFFFFF"
out = Path("Claude outputs/poster_figs/out")
R.main(["--out", str(out)])
