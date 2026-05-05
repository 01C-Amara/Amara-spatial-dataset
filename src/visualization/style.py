import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "bg":          "#ffffff",
    "fg":          "#0e0e0e",
    "grid":        "#bfbfbf",
    "muted":       "#6a6a6a",
    "gold":        "#e7d99f",
    "purple":      "#800293",
    "blue":        "#02409e",
    "objaverse":   "#1E88E5",
}

CLIP_PAIR_COLORS = {
    "text_seed":   PALETTE["gold"],
    "text_render": PALETTE["purple"],
    "seed_render": PALETTE["blue"],
}

FONT_STACK = ["DejaVu Sans", "Arial"]


def apply_theme():
    mpl.rcParams.update({
        "font.family":      FONT_STACK,
        "font.size":        11,
        "text.color":       PALETTE["fg"],
        "axes.facecolor":   PALETTE["bg"],
        "figure.facecolor": PALETTE["bg"],
        "axes.edgecolor":   PALETTE["fg"],
        "axes.labelcolor":  PALETTE["fg"],
        "xtick.color":      PALETTE["fg"],
        "ytick.color":      PALETTE["fg"],
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "savefig.facecolor": PALETTE["bg"],
        "savefig.dpi":       160,
    })


def hide_minor_spines(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(PALETTE["grid"])
    ax.tick_params(axis="both", length=0, pad=4)
