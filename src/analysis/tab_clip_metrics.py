"""CLIP coherence, retrieval Recall@k, and a lightweight text-richness proxy.

CLIP aggregates are computed directly from the published `.npy` embeddings.
"""

import numpy as np
import pandas as pd

from analysis import clip_search
from data import io, paths


def fmt_recall(x):
    return f"{x:.3f}"


def fmt_meanstd(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


def _cosine_meanstd(a, b, mask):
    if not mask.any():
        return None
    cos = np.einsum("nd,nd->n", a[mask], b[mask])
    return float(cos.mean()), float(cos.std())


def _asset_names(dataset):
    if dataset == "amara":
        idx = io.filter_to_final_release(io.load_index(), asset_col="asset_name")
        return idx["asset_name"].astype(str).tolist()
    obj = io.load_objaverse_manifest()
    col = "asset_name" if "asset_name" in obj.columns else obj.columns[0]
    return obj[col].astype(str).tolist()


def _coherence_frame_for_dataset(dataset, n_assets):
    view_embs, view_valid = io.load_view_embeddings(n_assets, dataset=dataset)
    render, render_mask = clip_search.pool_views(view_embs, view_valid)
    text = io.load_text_embeddings(n_assets, dataset=dataset)

    base = paths.EMBED_DIR if dataset == "amara" else paths.EMBED_DIR.parent / "embeddings_objaverse"
    seed_path = base / f"img_seed_{io.CLIP_TAG}_{n_assets}.npy"
    seed_valid_path = base / f"img_seed_{io.CLIP_TAG}_{n_assets}_valid.npy"
    has_seed = dataset == "amara" and seed_path.is_file() and seed_valid_path.is_file()

    names = _asset_names(dataset)
    if len(names) != n_assets:
        raise RuntimeError(f"{dataset} names={len(names)} but embeddings={n_assets}")

    rows = {"asset_name": names, "text_render": np.full(n_assets, np.nan, dtype=np.float32)}
    rows["text_render"][render_mask] = np.einsum("nd,nd->n", text[render_mask], render[render_mask])

    if has_seed:
        seed = np.load(seed_path)
        seed_mask = np.load(seed_valid_path)
        rows["text_seed"] = np.full(n_assets, np.nan, dtype=np.float32)
        rows["seed_render"] = np.full(n_assets, np.nan, dtype=np.float32)
        both = render_mask & seed_mask
        rows["text_seed"][seed_mask] = np.einsum("nd,nd->n", text[seed_mask], seed[seed_mask])
        rows["seed_render"][both] = np.einsum("nd,nd->n", seed[both], render[both])

    return pd.DataFrame(rows)


def _coherence_for_dataset(dataset, n_assets):
    df = _coherence_frame_for_dataset(dataset, n_assets)
    stats = {"text_seed": None, "text_render": None, "seed_render": None}
    for col in ("text_seed", "text_render", "seed_render"):
        if col in df.columns:
            vals = df[col].dropna().to_numpy(dtype=np.float32)
            if len(vals):
                stats[col] = (float(vals.mean()), float(vals.std()))
    return stats


def write_clip_coherence_caches():
    paths.CLIP_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("amara", len(io.load_manifest()), paths.CLIP_DIR / "coherence_per_asset.csv"),
        ("objaverse", len(io.load_objaverse_manifest()), paths.CLIP_DIR / "coherence_per_asset_objaverse.csv"),
    ]
    for dataset, n_assets, out in outputs:
        df = _coherence_frame_for_dataset(dataset, n_assets)
        df.to_csv(out, index=False)
        print(f"wrote {out}")


def tab_coherence():
    n_amara = len(io.load_manifest())
    n_obj = len(io.load_objaverse_manifest())

    amara = _coherence_for_dataset("amara", n_amara)
    obj = _coherence_for_dataset("objaverse", n_obj)

    rows = []
    for label, key in [("Text ↔ Ref. Image", "text_seed"),
                       ("Text ↔ 3D Render", "text_render"),
                       ("Ref. Image ↔ 3D Render", "seed_render")]:
        a = amara.get(key)
        b = obj.get(key)
        rows.append({
            "Pair": label,
            "AmaraSpatial-10K": fmt_meanstd(*a) if a else "—",
            "Objaverse": fmt_meanstd(*b) if b else "—",
        })
    return pd.DataFrame(rows)


def tab_semantic_richness_proxy():
    amara_idx = io.load_index()
    final = io.filter_to_final_release(amara_idx, asset_col="asset_name")
    descs = (final["brief_description"].fillna("") + ". " + final["asset_description"].fillna("")).tolist()
    a = clip_search.semantic_richness(descs)

    obj_path = paths.MANIFEST_OBJAVERSE
    if obj_path.exists():
        obj = io.load_objaverse_manifest()
        obj_descs = (obj["brief_description"].fillna("") if "brief_description" in obj.columns
                     else obj["asset_name"].astype(str)).tolist()
        b = clip_search.semantic_richness(obj_descs)
    else:
        b = None

    rows = [
        ("Assets",          str(a["n_descriptions"]),    str(b["n_descriptions"]) if b else "—"),
        ("Mean tokens",     f"{a['tokens_mean']:.1f}",   f"{b['tokens_mean']:.1f}" if b else "—"),
        ("Median tokens",   f"{a['tokens_median']:.0f}", f"{b['tokens_median']:.0f}" if b else "—"),
        ("Vocabulary size", f"{a['vocab_size']:,}",      f"{b['vocab_size']:,}" if b else "—"),
        ("Total tokens",    f"{a['tokens_total']:,}",    f"{b['tokens_total']:,}" if b else "—"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "AmaraSpatial-10K", "Objaverse"])


def _retrieval_for_dataset(dataset, n_assets):
    view_embs, view_valid = io.load_view_embeddings(n_assets, dataset=dataset)
    pooled, mask = clip_search.pool_views(view_embs, view_valid)
    text = io.load_text_embeddings(n_assets, dataset=dataset)
    stats, _ = clip_search.recall_at_k(text, pooled, mask)
    return stats


def tab_retrieval():
    n_amara = len(io.load_manifest())
    n_obj = len(io.load_objaverse_manifest())

    rows = []
    for label, dataset, n in [("AmaraSpatial-10K", "amara", n_amara),
                              ("Objaverse", "objaverse", n_obj)]:
        s = _retrieval_for_dataset(dataset, n)
        rows.append({
            "Dataset":     label,
            "N":           f"{s['N']:,}",
            "R@1":         fmt_recall(s["R@1"]),
            "R@5":         fmt_recall(s["R@5"]),
            "R@10":        fmt_recall(s["R@10"]),
            "Median rank": f"{int(s['median_rank'])}",
        })
    return pd.DataFrame(rows)


def write_csv_tex(df, name):
    csv = paths.TABLES_DIR / f"{name}.csv"
    tex = paths.TABLES_DIR / f"{name}.tex"
    df.to_csv(csv, index=False)
    df.to_latex(tex, index=False, escape=False)
    print(f"wrote {csv}")
    print(f"wrote {tex}")


def main():
    paths.ensure_output_dirs()
    write_clip_coherence_caches()
    write_csv_tex(tab_coherence(), "clip_coherence")
    write_csv_tex(tab_semantic_richness_proxy(), "semantic_richness_proxy")
    write_csv_tex(tab_retrieval(), "clip_retrieval")


if __name__ == "__main__":
    main()
