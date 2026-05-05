"""Table 13: text-metadata retrieval ablations on AmaraSpatial-10K."""

import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd

from analysis import clip_search
from data import io, paths

KS = (1, 5, 10, 25)
MODE_LABELS = {
    "full":  "Rich descriptions (brief + full description)",
    "brief": "Brief description only",
    "label": "Label only (top + sub category)",
}
OBJAVERSE_REFERENCE = {
    "name": "Objaverse (title + description + tags)",
    "N": 9264, "R@1": 0.090, "R@5": 0.181, "R@10": 0.223, "R@25": 0.288, "median_rank": 267.0,
}


def text_for_mode(rows, mode):
    if mode == "full":
        return [f"{r.brief_description}. {r.asset_description}" for r in rows.itertuples(index=False)]
    if mode == "brief":
        return [str(r.brief_description) for r in rows.itertuples(index=False)]
    if mode == "label":
        return [f"{r.top_category}. {r.sub_category}" for r in rows.itertuples(index=False)]
    raise ValueError(mode)


def merge_index_with_manifest():
    idx = io.load_index().reset_index(drop=True)
    idx["local_idx"] = np.arange(len(idx))
    manifest = io.load_manifest()
    cols = ["asset_name", "local_idx", "brief_description", "asset_description"]
    merged = manifest.merge(idx[cols], left_on="asset_id", right_on="asset_name", how="inner")
    if len(merged) != len(manifest):
        raise RuntimeError(f"merge lost rows: {len(merged)} vs {len(manifest)}")
    return merged


def rank_stats(sims):
    target = np.diag(sims)
    ranks = (sims > target[:, None]).sum(axis=1) + 1
    stats = {f"R@{k}": float((ranks <= k).mean()) for k in KS}
    stats["median_rank"] = float(np.median(ranks))
    stats["N"] = int(len(ranks))
    return stats


def label_ceiling_r5(rows):
    sizes = Counter(zip(rows["top_category"], rows["sub_category"]))
    per_q = np.array([sizes[(r.top_category, r.sub_category)] for r in rows.itertuples(index=False)])
    return float(np.mean(np.minimum(5, per_q) / per_q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=("full", "brief", "label"),
                    default=["full", "brief", "label"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    paths.ensure_output_dirs()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    rows = merge_index_with_manifest()
    n_cached = len(io.load_index())
    embs, valid = io.load_view_embeddings(n_cached)
    pooled, view_valid = clip_search.pool_views(embs, valid)
    rows["valid"] = view_valid[rows["local_idx"].to_numpy()]
    rows = rows[rows["valid"]].reset_index(drop=True)
    gallery = pooled[rows["local_idx"].to_numpy()]
    print(f"assets with all 4 views valid: {len(rows):,}")

    cached_text = clip_search.l2_normalize(io.load_text_embeddings(n_cached))

    model, preprocess, tokenizer, device = (None, None, None, args.device)

    results = {}
    for mode in args.modes:
        texts = text_for_mode(rows, mode)
        print(f"\n=== {mode} ===  unique={len(set(texts)):,} / {len(texts):,}")
        if mode == "full":
            text_emb = cached_text[rows["local_idx"].to_numpy()]
        else:
            if model is None:
                model, preprocess, tokenizer, device = clip_search.load_model(device=args.device)
            text_emb = clip_search.encode_text(texts, model, tokenizer, device, args.batch_size)
        sims = text_emb @ gallery.T
        stats = rank_stats(sims)
        results[mode] = stats
        for k in ("R@1", "R@5", "R@10", "R@25", "median_rank"):
            print(f"  {k}: {stats[k]:.4f}")

    out_rows = []
    for mode in ("full", "brief", "label"):
        if mode in results:
            s = results[mode]
            out_rows.append({
                "Query text":  MODE_LABELS[mode],
                "N":           f"{s['N']:,}",
                "R@1":         f"{s['R@1']:.3f}",
                "R@5":         f"{s['R@5']:.3f}",
                "R@10":        f"{s['R@10']:.3f}",
                "R@25":        f"{s['R@25']:.3f}",
                "Median rank": f"{s['median_rank']:.0f}",
            })
    out_rows.append({
        "Query text":  OBJAVERSE_REFERENCE["name"],
        "N":           f"{OBJAVERSE_REFERENCE['N']:,}",
        "R@1":         f"{OBJAVERSE_REFERENCE['R@1']:.3f}",
        "R@5":         f"{OBJAVERSE_REFERENCE['R@5']:.3f}",
        "R@10":        f"{OBJAVERSE_REFERENCE['R@10']:.3f}",
        "R@25":        f"{OBJAVERSE_REFERENCE['R@25']:.3f}",
        "Median rank": f"{OBJAVERSE_REFERENCE['median_rank']:.0f}",
    })

    df = pd.DataFrame(out_rows)
    csv = paths.TABLES_DIR / "ablation_label_only.csv"
    tex = paths.TABLES_DIR / "ablation_label_only.tex"
    df.to_csv(csv, index=False)
    df.to_latex(tex, index=False, escape=False)
    print(f"\nwrote {csv}")
    print(f"wrote {tex}")

    if "label" in results:
        ceiling = label_ceiling_r5(rows)
        print(f"theoretical label-only R@5 ceiling: {ceiling:.4f}")


if __name__ == "__main__":
    main()
