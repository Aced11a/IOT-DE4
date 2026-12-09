"""System overview figure for the report (Section II). Draws only; reads no data.
Read from top (sensors) to bottom (dashboard).

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.architecture_figure
Writes validation/figures/system_overview.png and .pdf (single-column width, 3.5 in).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIGURES = Path(__file__).with_name("figures")
W, H = 3.5, 5.30        # inches; positions below are measured from the top-left corner
TITLE, BODY = 8.5, 7.5    # font sizes (pt)
PILL_H, PILL_GAP = 0.25, 0.05
HEAD = 0.30               # space taken by a block's title

# muted colours (low saturation) so the black text and the white pills stay readable
COLOURS = {"sensors": "#c9e6e8", "collector": "#f2cdc9", "labels": "#d9e9c8", "storage": "#c6dbee",
           "processing": "#e0d3ea", "training": "#dedede", "dashboard": "#f6dfc0"}
ARROW = "#333333"


def block(ax, x, top, w, h, colour, title):
    ax.add_patch(FancyBboxPatch((x, H - top - h), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=colour, ec="none"))
    ax.text(x + w / 2, H - top - 0.15, title, ha="center", va="center", fontsize=TITLE, fontweight="bold")


def pill(ax, x, top, w, text, colour="white"):
    ax.add_patch(FancyBboxPatch((x, H - top - PILL_H), w, PILL_H,
                                boxstyle=f"round,pad=0,rounding_size={PILL_H / 2.2}", fc=colour, ec="none"))
    ax.text(x + w / 2, H - top - PILL_H / 2, text, ha="center", va="center", fontsize=BODY)


def note(ax, x, top, text):
    ax.text(x, H - top, text, ha="center", va="center", fontsize=BODY, style="italic")


def arrow(ax, x, top_from, top_to, both=False):
    ax.add_patch(FancyArrowPatch((x, H - top_from), (x, H - top_to), arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=9, lw=1.2, color=ARROW, shrinkA=0, shrinkB=0))


def stack(ax, x, top, w, texts):
    """Pills one under another, starting below the block title."""
    for i, text in enumerate(texts):
        pill(ax, x, top + HEAD + i * (PILL_H + PILL_GAP), w, text)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    m, gap = 0.04, 0.22          # outer margin, vertical gap between rows (room for the arrows)
    full = W - 2 * m

    # Row 1: sensors
    t1, h1 = m, 0.62
    block(ax, m, t1, full, h1, COLOURS["sensors"], "Sensors on the PC (USB HID / UVC)")
    x = m + 0.1
    for text, width in (("Keyboard: events", 1.0), ("Mouse: 10 Hz + events", 1.3), ("Camera: 1/min", 0.82)):
        pill(ax, x, t1 + HEAD, width, text)
        x += width + 0.05

    # Row 2: collector | labels
    t2, h2 = t1 + h1 + gap, 1.18
    wc = 2.08
    block(ax, m, t2, wc, h2, COLOURS["collector"], "Collector (Python)")
    stack(ax, m + 0.1, t2, wc - 0.2, ("Face detection + HSEmotion", "One session clock (100 ns)",
                                      "Queue → single writer thread"))
    xl, wl = m + wc + 0.08, full - wc - 0.08
    block(ax, xl, t2, wl, h2, COLOURS["labels"], "Labels")
    stack(ax, xl + 0.08, t2, wl - 0.16, ("Manual declaration", "Foreground process"))
    note(ax, xl + wl / 2, t2 + h2 - 0.16, "ground truth only")

    # Row 3: storage
    t3, h3 = t2 + h2 + gap, 0.62
    block(ax, m, t3, full, h3, COLOURS["storage"], "SQLite database (local, WAL)")
    quarter = (full - 0.5) / 4
    for i, text in enumerate(("Raw events", "Features", "Labels", "Predictions")):
        pill(ax, m + 0.1 + i * (quarter + 0.1), t3 + HEAD, quarter, text)

    # Row 4: processing | dashboard
    t4 = t3 + h3 + gap
    h4 = H - m - t4
    wp = 1.98
    block(ax, m, t4, wp, h4, COLOURS["processing"], "Processing")
    stack(ax, m + 0.1, t4, wp - 0.2, ("1-min features (29 → 14)", "3-min windows (fusion)",
                                      "MLP: study / play", "Rules: other / away"))
    pill(ax, m + 0.1, t4 + h4 - PILL_H - 0.08, wp - 0.2, "Offline training (70/30 split)",
         colour=COLOURS["training"])
    xd, wd = m + wp + 0.08, full - wp - 0.08
    block(ax, xd, t4, wd, h4, COLOURS["dashboard"], "Dashboard")
    stack(ax, xd + 0.08, t4, wd - 0.16, ("Sense", "Store", "Features", "Model",
                                         "Act (reminder)"))  # the five pages of the interface
    note(ax, xd + wd / 2, t4 + h4 - 0.2, "local web page")

    # arrows (data flow downwards)
    arrow(ax, m + wc / 2, t1 + h1, t2)      # all three sensors feed the collector
    arrow(ax, m + wc / 2, t2 + h2, t3)
    arrow(ax, xl + wl / 2, t2 + h2, t3)
    arrow(ax, m + wp / 2, t3 + h3, t4, both=True)
    arrow(ax, xd + wd / 2, t3 + h3, t4)

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "system_overview.png", dpi=300)
    fig.savefig(FIGURES / "system_overview.pdf")
    plt.close(fig)
    print(f"已写入 {FIGURES / 'system_overview.png'} 和 .pdf")


if __name__ == "__main__":
    main()
