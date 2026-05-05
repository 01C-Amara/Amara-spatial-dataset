import numpy as np
import pandas as pd

DEFAULT_MODEL = "ViT-L-14-quickgelu"
DEFAULT_PRETRAINED = "openai"


def load_model(model_name=DEFAULT_MODEL, pretrained=DEFAULT_PRETRAINED, device="auto"):
    import open_clip
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer, device


def encode_text(texts, model, tokenizer, device, batch_size=64):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            tok = tokenizer(texts[i:i + batch_size]).to(device)
            feat = model.encode_text(tok).float()
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(feat.cpu().numpy())
    return np.concatenate(out, axis=0)


def encode_images(paths_list, model, preprocess, device, batch_size=32):
    import torch
    from pathlib import Path
    from PIL import Image

    feats = []
    valid = np.zeros(len(paths_list), dtype=bool)
    batch_imgs, batch_idx = [], []
    dim = None

    def flush():
        nonlocal dim
        if not batch_imgs:
            return
        with torch.no_grad():
            stack = torch.stack(batch_imgs).to(device)
            f = model.encode_image(stack).float()
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            f = f.cpu().numpy()
        if dim is None:
            dim = f.shape[1]
        for j, idx in enumerate(batch_idx):
            feats.append((idx, f[j]))
            valid[idx] = True
        batch_imgs.clear()
        batch_idx.clear()

    for i, p in enumerate(paths_list):
        if p is None or not Path(p).exists():
            continue
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        batch_imgs.append(preprocess(img))
        batch_idx.append(i)
        if len(batch_imgs) >= batch_size:
            flush()
    flush()

    if dim is None:
        return np.zeros((len(paths_list), 768), dtype=np.float32), valid
    result = np.zeros((len(paths_list), dim), dtype=np.float32)
    for idx, vec in feats:
        result[idx] = vec
    return result, valid


def l2_normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)


def pool_views(view_embs, view_valid):
    views = list(view_embs.keys())
    stack = np.stack([view_embs[v] for v in views], axis=0)
    masks = np.stack([view_valid[v] for v in views], axis=0)
    summed = (stack * masks[:, :, None]).sum(axis=0)
    denom = masks.sum(axis=0)[:, None].clip(min=1)
    pooled = l2_normalize(summed / denom)
    valid = masks.all(axis=0)
    return pooled, valid


def pairwise_coherence(asset_names, text, seed, render, valid):
    rows = []
    for i, name in enumerate(asset_names):
        if not valid[i]:
            continue
        rows.append({
            "asset_name":  name,
            "text_seed":   float(np.dot(text[i], seed[i])),
            "text_render": float(np.dot(text[i], render[i])),
            "seed_render": float(np.dot(seed[i], render[i])),
        })
    return pd.DataFrame(rows)


def coherence_stats(df):
    cols = ("text_seed", "text_render", "seed_render")
    return {c: (float(df[c].mean()), float(df[c].std())) for c in cols if c in df.columns}


def recall_at_k(query_emb, gallery_emb, valid, ks=(1, 5, 10, 25)):
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return {}, pd.DataFrame()

    q = query_emb[idx]
    g = gallery_emb[idx]
    sims = q @ g.T

    target = np.diag(sims)
    ranks = (sims > target[:, None]).sum(axis=1) + 1

    stats = {f"R@{k}": float((ranks <= k).mean()) for k in ks}
    stats["median_rank"] = float(np.median(ranks))
    stats["N"] = int(len(ranks))

    per_row = pd.DataFrame({
        "local_idx":  idx,
        "rank":       ranks,
        "target_sim": target,
    })
    return stats, per_row


def topk(query_vec, gallery, valid, k):
    sims = gallery @ query_vec
    sims = np.where(valid, sims, -np.inf)
    order = np.argpartition(-sims, k)[:k]
    order = order[np.argsort(-sims[order])]
    return [(int(i), float(sims[i])) for i in order]


def semantic_richness(descriptions):
    from collections import Counter

    tokens_per = [len(str(d).split()) for d in descriptions]
    vocab = Counter()
    for d in descriptions:
        vocab.update(str(d).lower().split())
    return {
        "n_descriptions":  len(descriptions),
        "tokens_mean":     float(np.mean(tokens_per)),
        "tokens_median":   float(np.median(tokens_per)),
        "vocab_size":      len(vocab),
        "tokens_total":    int(sum(tokens_per)),
    }
