"""Figure 2: subcategory occurrence frequency for AmaraSpatial-10K."""

from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

from data import io, paths
from visualization import style


def main():
    style.apply_theme()
    paths.ensure_output_dirs()

    m = io.load_manifest()
    groups = defaultdict(list)
    for _, row in m.iterrows():
        groups[(row["top_category"], row["sub_category"])].append(row["asset_basename"])
    sizes = [len(v) for v in groups.values()]

    counter = Counter(sizes)
    max_x = max(sizes)
    xs = np.arange(1, max_x + 1)
    ys = np.array([counter.get(x, 0) for x in xs])

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(xs, ys, width=0.86,
           color=style.PALETTE["gold"], edgecolor=style.PALETTE["fg"],
           linewidth=0.6, zorder=3)

    ax.set_xlabel("Assets per subcategory", fontsize=12, labelpad=10)
    ax.set_ylabel("Subcategories", fontsize=12, labelpad=10)
    style.hide_minor_spines(ax)

    ax.set_xlim(0.2, max_x + 1.2)
    ax.set_ylim(0, ys.max() * 1.12)
    ax.set_xticks([1, 10, 20, 30, 40, 50])

    out_png = paths.FIGURES_DIR / "category_histogram.png"
    out_pdf = paths.FIGURES_DIR / "category_histogram.pdf"
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")


if __name__ == "__main__":
    main()
