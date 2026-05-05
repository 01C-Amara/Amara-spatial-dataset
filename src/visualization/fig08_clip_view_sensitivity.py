"""Figure 8: CLIP zero-shot classification across 4 orthographic views per asset."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analysis import clip_search
from data import paths
from visualization import grid

ROWS = [
    {
        "asset":   "Animation-like Characters_Claymation-Style Figures_SM_MeshGen_GentleSpottedGiraffe",
        "aliases": {"giraffe"},
        "views":   ["left", "right", "left", "right"],
        "queries": ["Giraffe", "Giraffe", "Horse", "Zebra"],
        "fit_scale": 1.12,
    },
    {
        "asset":   "Bathroom_Neo-Classical Luxury Suite_SM_MeshGen_CrystalTableLamp",
        "aliases": {"table_lamp", "lamp"},
        "views":   ["left", "right", "left", "right"],
        "queries": ["table_lamp", "table_lamp", "chandelier", "lantern"],
    },
    {
        "asset":   "Animation-like Characters_Atomic Age Retro-Futurists_SM_MeshGen_TheZenithRocketShip",
        "aliases": {"rocket", "spacecraft", "space shuttle"},
        "views":   ["left", "right", "left", "right"],
        "queries": ["Rocket", "Rocket", "Airplane", "Tower"],
    },
]

FALLBACK_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "vase", "rocket", "spacecraft", "space shuttle",
    "missile", "aircraft", "helicopter", "tower", "table_lamp", "chandelier", "lantern",
    "lamp", "robot", "statue", "sculpture",
]
DEFAULT_LABEL_VOCAB = paths.DATA_DIR / "clip_lvis_plus_supplement_labels.txt"


def label_text(label):
    return " ".join(label.replace("_", " ").replace("-", " ").split())


def display_label(label):
    if label.casefold() == "tv":
        return "TV"
    return label_text(label).title()


def prompt(label):
    return f"a photo of a {label_text(label).lower()}"


def read_labels(label_vocab, labels_arg):
    labels = []
    if label_vocab and Path(label_vocab).is_file():
        labels.extend(
            line.split("#", 1)[0].strip()
            for line in Path(label_vocab).read_text(encoding="utf-8").splitlines()
        )
    if labels_arg:
        labels.extend(part.strip() for part in labels_arg.split(";"))
    if not labels:
        labels = list(FALLBACK_LABELS)
    out, seen = [], set()
    for label in labels:
        key = label.casefold()
        if label and key not in seen:
            out.append(label)
            seen.add(key)
    return out


def classify(rows, labels, model, preprocess, tokenizer, device, batch_size, render_dir):
    extra = []
    label_keys = {l.casefold() for l in labels}
    for row in rows:
        for q in row["queries"]:
            if q.casefold() not in label_keys and q.casefold() not in {l.casefold() for l in extra}:
                extra.append(q)
    labels = labels + extra
    label_index = {l.casefold(): i for i, l in enumerate(labels)}

    text_emb = clip_search.encode_text([prompt(l) for l in labels],
                                        model, tokenizer, device, batch_size)

    records = []
    for row in rows:
        view_paths = [str(render_dir / row["asset"] / f"{v}.png") for v in row["views"]]
        emb, valid = clip_search.encode_images(view_paths, model, preprocess, device, batch_size)
        sims = emb @ text_emb.T
        exp = np.exp((sims - sims.max(axis=1, keepdims=True)) * 100.0)
        probs = exp / exp.sum(axis=1, keepdims=True)
        recs = []
        for ci, (view, path, ok_v, p_row) in enumerate(zip(row["views"], view_paths, valid, probs)):
            if not ok_v:
                recs.append({"path": Path(path), "label": "Missing", "confidence": 0.0, "ok": False})
                continue
            top_idx = int(p_row.argmax())
            raw = row["queries"][ci % len(row["queries"])]
            pred_idx = label_index[raw.casefold()]
            recs.append({
                "path":       Path(path),
                "label":      display_label(raw),
                "confidence": float(p_row[pred_idx]),
                "ok":         raw.casefold() in {a.casefold() for a in row["aliases"]},
            })
        records.append((row, recs))
    return records


def draw(records, out_path, panel_w=220, panel_h=220):
    label_font = grid.font(22, bold=True)
    conf_font = grid.font(21)
    outer, col_gap, row_gap, caption_h = 24, 34, 30, 38
    cols, rows = 4, len(records)
    width = outer * 2 + cols * panel_w + (cols - 1) * col_gap
    height = outer * 2 + rows * (panel_h + caption_h) + (rows - 1) * row_gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw_obj = ImageDraw.Draw(canvas)

    for ri, (row, recs) in enumerate(records):
        y = outer + ri * (panel_h + caption_h + row_gap)
        for ci, rec in enumerate(recs):
            x = outer + ci * (panel_w + col_gap)
            if rec["path"].exists():
                img = Image.open(rec["path"]).convert("RGB")
                panel = grid.fit_panel(img, panel_w, panel_h, (255, 255, 255), row.get("fit_scale", 1.0))
                canvas.paste(panel, (x, y))

            label = rec["label"]
            conf = f"{rec['confidence'] * 100:.1f}%"
            label_bbox = draw_obj.textbbox((0, 0), label, font=label_font)
            conf_bbox = draw_obj.textbbox((0, 0), conf, font=conf_font)
            label_w = label_bbox[2] - label_bbox[0]
            conf_w = conf_bbox[2] - conf_bbox[0]
            badge_r, text_gap, conf_gap = 10, 7, 6
            group_w = badge_r * 2 + text_gap + label_w + conf_gap + conf_w
            group_x = x + max(0, (panel_w - group_w) // 2)
            cap_mid = y + panel_h + caption_h // 2

            grid.draw_badge(canvas, group_x + badge_r, cap_mid, badge_r, rec["ok"])

            text_x = group_x + badge_r * 2 + text_gap
            label_y = cap_mid - (label_bbox[1] + label_bbox[3]) / 2
            conf_x = text_x + label_w + conf_gap
            conf_y = cap_mid - (conf_bbox[1] + conf_bbox[3]) / 2
            draw_obj.text((text_x - label_bbox[0], label_y), label, fill=(35, 35, 35), font=label_font)
            draw_obj.text((conf_x - conf_bbox[0], conf_y), conf, fill=(45, 45, 45), font=conf_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(200, 200))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", default=str(paths.RENDER_DIR / "clip_cache_hdri"),
                    help="Per-asset directory containing <asset>/<view>.png files.")
    ap.add_argument("--model", default="ViT-B-32-quickgelu")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--label-vocab", default=str(DEFAULT_LABEL_VOCAB))
    ap.add_argument("--labels", default=None, help="Optional semicolon-separated labels to append.")
    args = ap.parse_args()

    paths.ensure_output_dirs()
    render_dir = Path(args.render_dir)
    labels = read_labels(args.label_vocab, args.labels)
    print(f"using {len(labels)} zero-shot labels")
    model, preprocess, tokenizer, device = clip_search.load_model(args.model, args.pretrained, args.device)
    records = classify(ROWS, labels, model, preprocess, tokenizer, device, args.batch_size, render_dir)
    out = paths.FIGURES_DIR / "CLIP_view_sensitivity.png"
    draw(records, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
