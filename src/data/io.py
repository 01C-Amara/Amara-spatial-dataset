import numpy as np
import pandas as pd

from data import paths

CLIP_TAG = "ViT-L-14-quickgelu_openai"
VIEWS = ("front", "right", "back", "left")
COHERENCE_CSV = {
    "amara": "coherence_per_asset.csv",
    "objaverse": "coherence_per_asset_objaverse.csv",
}


def _embedding_dir(dataset):
    dataset = dataset.lower()
    if dataset == "amara":
        return paths.EMBED_DIR
    if dataset == "objaverse":
        return paths.EMBED_DIR.parent / "embeddings_objaverse"
    raise ValueError(f"unknown dataset: {dataset}")


def load_manifest():
    return pd.read_parquet(paths.MANIFEST_AMARA)


def load_index():
    return pd.read_parquet(paths.INDEX_AMARA)


def load_objaverse_manifest():
    return pd.read_parquet(paths.MANIFEST_OBJAVERSE)


def load_view_embeddings(n_assets, dataset="amara"):
    base = _embedding_dir(dataset)
    embs = {v: np.load(base / f"img_{v}_{CLIP_TAG}_{n_assets}.npy") for v in VIEWS}
    valid = {v: np.load(base / f"img_{v}_{CLIP_TAG}_{n_assets}_valid.npy") for v in VIEWS}
    return embs, valid


def load_text_embeddings(n_assets, dataset="amara"):
    base = _embedding_dir(dataset)
    return np.load(base / f"text_{CLIP_TAG}_{n_assets}.npy")


def load_clip_coherence(dataset="amara"):
    dataset = dataset.lower()
    if dataset not in COHERENCE_CSV:
        raise ValueError(f"unknown dataset: {dataset}")
    return pd.read_csv(paths.CLIP_DIR / COHERENCE_CSV[dataset])


def filter_to_final_release(df, asset_col="asset_name"):
    keep = set(load_manifest()["asset_id"])
    return df[df[asset_col].isin(keep)].reset_index(drop=True)
