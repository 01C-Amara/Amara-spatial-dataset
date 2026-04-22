import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# Brand colour palette
COLOR_BG        = "#ffffff"   # Plain White
COLOR_FG        = "#0e0e0e"   # Paper Black
COLOR_GOLD      = "#e7d99f"   # Heavenly Gold
COLOR_PURPLE    = "#800293"   # Purple accent
COLOR_BLUE      = "#02409e"   # Blue accent
COLOR_GRID      = "#cccccc"   # subtle grid lines on light bg

sns.set_theme(style="ticks",
              rc={
                  "axes.facecolor":   COLOR_BG,
                  "figure.facecolor": COLOR_BG,
                  "axes.edgecolor":   COLOR_FG,
                  "xtick.color":      COLOR_FG,
                  "ytick.color":      COLOR_FG,
                  "text.color":       COLOR_FG,
                  "axes.labelcolor":  COLOR_FG,
                  "xtick.bottom":     True,
                  "ytick.left":       True,
              })

def sps(x, l, u):
    h = (u - l) / 2.0
    if h <= 0:
        return np.zeros_like(x)
    d = np.where(x < l, l - x, np.where(x > u, x - u, 0.0))
    return np.exp(-((d / h) ** 2))

COLOR_GOLD_TEXT = "#5a4200"   # Dark amber – readable on white for gold panel

# Three representative subcategories with very different interval widths
categories = [
    {"name": "Tea Cup",      "l": 0.07, "u": 0.12,  "color": COLOR_PURPLE, "text_color": COLOR_PURPLE,   "x_range": (-0.05, 0.30)},
    {"name": "Dining Chair", "l": 0.80, "u": 1.00,  "color": COLOR_BLUE,   "text_color": COLOR_BLUE,     "x_range": (0.30,  1.80)},
    {"name": "Building",     "l": 3.0,  "u": 100.0, "color": COLOR_GOLD,   "text_color": COLOR_GOLD_TEXT, "x_range": (0.0,   160.0)},
]

fig, axes = plt.subplots(1, 3, figsize=(16, 6), dpi=300)

for ax, cat in zip(axes, categories):
    tc = cat["text_color"]  # readable text colour for this panel
    l, u = cat["l"], cat["u"]
    h = (u - l) / 2.0
    x = np.linspace(cat["x_range"][0], cat["x_range"][1], 2000)
    y = sps(x, l, u)

    # Shade inside the plausible interval
    ax.fill_between(x, y,
                    where=(x >= l) & (x <= u),
                    color=cat["color"], alpha=0.20, label="SPS = 1.0 zone")
    # Shade outside
    ax.fill_between(x, y,
                    where=(x < l) | (x > u),
                    color=cat["color"], alpha=0.08)

    # Main curve
    ax.plot(x, y, color=cat["color"], linewidth=2.5)

    # Flat-top region markers
    ax.axvline(l, color=tc, linestyle="--", linewidth=1.5, alpha=0.8)
    ax.axvline(u, color=tc, linestyle="--", linewidth=1.5, alpha=0.8)

    # Annotate interval bracket
    y_bracket = 1.06
    ax.annotate("", xy=(u, y_bracket), xytext=(l, y_bracket),
                arrowprops=dict(arrowstyle="<->", color=tc, lw=2.0))
    mid = (l + u) / 2
    ax.text(mid, y_bracket + 0.03, f"$[{l}, {u}]$ m",
            ha="center", va="bottom", fontsize=12, color=tc, fontweight="bold")

    # Annotate one-sigma decay points
    for side, xpt in [("left", l - h), ("right", u + h)]:
        if cat["x_range"][0] < xpt < cat["x_range"][1]:
            yval = np.exp(-1)
            ax.plot(xpt, yval, "o", color=tc, markersize=7, zorder=5)
            ax.text(xpt, yval - 0.08, f"SPS≈0.37\n($d$=$h$)",
                    ha="center", va="top", fontsize=10, color=tc, fontweight="semibold")

    ax.set_ylim(-0.05, 1.25)
    ax.set_xlim(cat["x_range"])
    ax.set_xlabel("Measured Height (m)", fontsize=14)
    ax.set_ylabel("Scale Plausibility Score (SPS)", fontsize=13)
    ax.set_title(cat["name"], fontsize=16, fontweight="bold", color=tc, pad=12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", labelsize=12)
    ax.axhline(1.0, color=COLOR_GRID, linestyle=":", linewidth=1, alpha=0.8)
    ax.axhline(0.0, color=COLOR_GRID, linestyle=":", linewidth=1, alpha=0.6)

    # Small explainer inside plot
    ax.text(0.02, 0.12, f"$h$ = {h:.3g} m", transform=ax.transAxes,
            fontsize=11, color=tc, alpha=0.75, va="bottom", fontweight="semibold")

plt.tight_layout()
out_path = 'C:/Users/sadeg/Dataset_analysis/results/figure4_sps_curve.png'
plt.savefig(out_path, bbox_inches='tight')
print(f"Saved: {out_path}")
