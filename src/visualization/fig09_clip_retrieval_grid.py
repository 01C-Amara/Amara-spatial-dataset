"""Figure 9: side-by-side top-k CLIP retrieval grids for AmaraSpatial-10K vs Objaverse."""

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analysis import clip_search
from data import io, paths
from visualization import grid

DEFAULT_QUERY = "An ornate Victorian writing desk with brass handles"


def load_gallery(manifest_df, dataset, n_assets):
    embs, valid = io.load_view_embeddings(n_assets, dataset=dataset)
    pooled, mask = clip_search.pool_views(embs, valid)
    return manifest_df, pooled, mask


def thumb_path(asset_name, base_dir, candidates):
    d = base_dir / asset_name
    for cand in candidates:
        p = d / cand
        if p.is_file():
            return p
    return d / candidates[-1]


def draw(query, amara_rows, obj_rows, out_path, panel_w=220, panel_h=220):
    header_font = grid.font(28, bold=True)
    row_font    = grid.font(23, bold=True)
    name_font   = grid.font(20, bold=True)
    sim_label_font = grid.font(16, bold=True)
    sim_value_font = grid.font(20, bold=True)
    outer, col_gap, row_gap, row_label_w = 28, 26, 24, 230
    header_h, name_line_h = 58, 26
    caption_h = name_line_h * 2 + 30
    cols, rows = 5, 2

    width = outer * 2 + row_label_w + cols * panel_w + (cols - 1) * col_gap
    height = outer * 2 + header_h + rows * (panel_h + caption_h) + (rows - 1) * row_gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw_obj = ImageDraw.Draw(canvas)

    header = f'Query: "{query[:1].upper() + query[1:]}"' if query else "Query"
    hbbox = draw_obj.textbbox((0, 0), header, font=header_font)
    draw_obj.text(((width - (hbbox[2] - hbbox[0])) // 2 - hbbox[0], outer - hbbox[1]),
                  header, fill=(25, 25, 25), font=header_font)

    def draw_centered_score(cx, y, sim):
        label = "cosine similarity"
        value = f"{sim:.3f}"
        gap = 8
        label_bbox = draw_obj.textbbox((0, 0), label, font=sim_label_font)
        value_bbox = draw_obj.textbbox((0, 0), value, font=sim_value_font)
        label_w = label_bbox[2] - label_bbox[0]
        value_w = value_bbox[2] - value_bbox[0]
        total_w = label_w + gap + value_w
        x = cx - total_w // 2
        value_ascent = sim_value_font.getmetrics()[0] if hasattr(sim_value_font, "getmetrics") else 20
        baseline_y = y + value_ascent
        try:
            draw_obj.text((x, baseline_y), label, fill=(105, 105, 105),
                          font=sim_label_font, anchor="ls")
            draw_obj.text((x + label_w + gap, baseline_y), value, fill=(55, 55, 55),
                          font=sim_value_font, anchor="ls")
        except TypeError:
            label_bbox = draw_obj.textbbox((0, 0), label, font=sim_label_font)
            value_bbox = draw_obj.textbbox((0, 0), value, font=sim_value_font)
            label_y = baseline_y - label_bbox[3]
            value_y = baseline_y - value_bbox[3]
            draw_obj.text((x - label_bbox[0], label_y),
                          label, fill=(105, 105, 105), font=sim_label_font)
            draw_obj.text((x + label_w + gap - value_bbox[0], value_y),
                          value, fill=(55, 55, 55), font=sim_value_font)

    def draw_row(ri, label, items):
        y = outer + header_h + ri * (panel_h + caption_h + row_gap)
        lbbox = draw_obj.textbbox((0, 0), label, font=row_font)
        draw_obj.text((outer, y + (panel_h - (lbbox[3] - lbbox[1])) // 2 - lbbox[1]),
                      label, fill=(35, 35, 35), font=row_font)
        for ci, (asset_label, thumb, sim) in enumerate(items):
            x = outer + row_label_w + ci * (panel_w + col_gap)
            try:
                img = Image.open(thumb).convert("RGB")
                panel = grid.fit_panel(img, panel_w, panel_h, (255, 255, 255), 1.0)
            except Exception:
                panel = Image.new("RGB", (panel_w, panel_h), (240, 240, 240))
            canvas.paste(panel, (x, y))
            cap_y = y + panel_h + 6
            for li, line in enumerate(grid.wrap_label(str(asset_label), name_font, panel_w, draw_obj, max_lines=2)):
                bbox = draw_obj.textbbox((0, 0), line, font=name_font)
                draw_obj.text((x + (panel_w - (bbox[2] - bbox[0])) // 2 - bbox[0],
                               cap_y + li * name_line_h - bbox[1]),
                              line, fill=(35, 35, 35), font=name_font)
            draw_centered_score(x + panel_w // 2, cap_y + 2 * name_line_h + 3, sim)

    draw_row(0, "Objaverse", obj_rows)
    draw_row(1, "AmaraSpatial-10K", amara_rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(200, 200))


def slugify(s, max_len=40):
    return (re.sub(r"[^a-zA-Z0-9]+", "_", s.lower()).strip("_") or "query")[:max_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", action="append", default=None)
    ap.add_argument("--queries-file", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    paths.ensure_output_dirs()

    queries = []
    if args.queries_file:
        queries.extend(line.strip() for line in Path(args.queries_file).read_text(encoding="utf-8").splitlines()
                       if line.strip() and not line.strip().startswith("#"))
    if args.query:
        queries.extend(args.query)
    if not queries:
        queries = [DEFAULT_QUERY]

    model, _, tokenizer, device = clip_search.load_model(device=args.device)

    amara_df = io.load_index()
    obj_df = io.load_objaverse_manifest()
    _, amara_g, amara_valid = load_gallery(amara_df, "amara", len(amara_df))
    _, obj_g, obj_valid = load_gallery(obj_df, "objaverse", len(obj_df))

    qvecs = clip_search.encode_text(queries, model, tokenizer, device, batch_size=max(1, len(queries)))

    amara_render = paths.RENDER_DIR / "amara"
    obj_render = paths.RENDER_DIR / "objaverse"

    for qi, query in enumerate(queries):
        amara_hits = clip_search.topk(qvecs[qi], amara_g, amara_valid, args.k)
        obj_hits = clip_search.topk(qvecs[qi], obj_g, obj_valid, args.k)

        amara_rows = [
            (str(amara_df.iloc[idx].get("brief_description") or amara_df.iloc[idx]["asset_name"]),
             thumb_path(amara_df.iloc[idx]["asset_name"], amara_render,
                        ["perspective.png", "front.png", "seed.png"]),
             sim)
            for idx, sim in amara_hits
        ]
        obj_rows = [
            (str(obj_df.iloc[idx].get("brief_description") or obj_df.iloc[idx]["asset_name"]),
             thumb_path(obj_df.iloc[idx]["asset_name"], obj_render,
                        ["perspective_hdri.png", "render_front.png"]),
             sim)
            for idx, sim in obj_hits
        ]

        out = paths.FIGURES_DIR / (
            "CLIP_retrieval_grid.png" if len(queries) == 1
            else f"CLIP_retrieval_grid_{slugify(query)}.png"
        )
        draw(query, amara_rows, obj_rows, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
