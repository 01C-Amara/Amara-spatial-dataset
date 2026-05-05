"""Encode CLIP image + text embeddings from a render directory and a manifest.

Reads <render-dir>/<asset>/{front,right,back,left,perspective,seed}.png locally and writes one .npy per slot.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import clip_search


SLOTS = ("front", "right", "back", "left", "seed", "perspective")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="Parquet with asset rows.")
    ap.add_argument("--asset-col", default="asset_name")
    ap.add_argument("--text-cols", nargs="+", default=["brief_description", "asset_description"],
                    help="Concatenated with '. ' to form the per-asset text prompt.")
    ap.add_argument("--render-dir", required=True, help="Directory of <asset>/<view>.png files.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slots", nargs="+", default=list(SLOTS),
                    help=f"Which views to encode. Default: {' '.join(SLOTS)}")
    ap.add_argument("--model", default=clip_search.DEFAULT_MODEL)
    ap.add_argument("--pretrained", default=clip_search.DEFAULT_PRETRAINED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    df = pd.read_parquet(args.manifest)
    n = len(df)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_dir = Path(args.render_dir)

    model, preprocess, tokenizer, device = clip_search.load_model(
        args.model, args.pretrained, args.device
    )
    tag = f"{args.model}_{args.pretrained}_{n}"

    texts = (df[args.text_cols[0]].fillna("") if len(args.text_cols) == 1
             else df[args.text_cols].fillna("").agg(". ".join, axis=1)).tolist()
    text_emb = clip_search.encode_text(texts, model, tokenizer, device, args.batch_size)
    np.save(out_dir / f"text_{tag}.npy", text_emb)
    print(f"text: {text_emb.shape}")

    for slot in args.slots:
        paths = [str(render_dir / a / f"{slot}.png") for a in df[args.asset_col]]
        emb, valid = clip_search.encode_images(paths, model, preprocess, device, args.batch_size)
        np.save(out_dir / f"img_{slot}_{tag}.npy", emb)
        np.save(out_dir / f"img_{slot}_{tag}_valid.npy", valid)
        print(f"{slot}: {emb.shape}  valid={int(valid.sum())}")


if __name__ == "__main__":
    main()
