"""Figure 7: CLIP coherence histograms (Amara three pairs + Objaverse Text↔Render)."""

import matplotlib.pyplot as plt
import numpy as np

from data import io, paths
from visualization import style


def main():
    style.apply_theme()
    paths.ensure_output_dirs()

    amara = io.filter_to_final_release(io.load_clip_coherence("amara"))
    obj = io.load_clip_coherence("objaverse")

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = np.linspace(0.0, 1.0, 100)

    series = [
        ("text_seed",   "gold",      "Amara Text ↔ Ref. Image"),
        ("text_render", "purple",    "Amara Text ↔ 3D Render"),
        ("seed_render", "blue",      "Amara Ref. Image ↔ 3D Render"),
    ]
    for col, color_key, label in series:
        ax.hist(amara[col].dropna(), bins=bins,
                color=style.PALETTE[color_key], alpha=0.72,
                edgecolor=style.PALETTE["fg"], linewidth=0.5, label=label)

    ax.hist(obj["text_render"].dropna(), bins=bins,
            color=style.PALETTE["objaverse"], alpha=0.72,
            edgecolor=style.PALETTE["fg"], linewidth=0.5,
            label="Objaverse Text ↔ 3D Render")

    ax.set_xlabel("CLIP cosine similarity", labelpad=8)
    ax.set_ylabel("Assets", labelpad=8)
    ax.set_xlim(0.0, 1.0)
    style.hide_minor_spines(ax)

    legend = ax.legend(loc="upper right", frameon=True, fancybox=False,
                       facecolor=style.PALETTE["bg"], edgecolor="black",
                       framealpha=1.0, fontsize=9)
    legend.get_frame().set_linewidth(0.9)

    out = paths.FIGURES_DIR / "CLIP_histogram.png"
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
