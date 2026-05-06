#!/usr/bin/env python3
"""
Generate a figure panel comparing top-down scene renders across asset packs.

Columns = asset packs, Rows = scenes.
Only includes scenes that have a topdown.png in ALL packs.

Usage:
  python make_final_panel.py --exp-dir experiments/exp_2026-04-27_112823

  # With custom labels and scenes filter:
  python make_final_panel.py --exp-dir experiments/exp_xxx --scenes 001,003,004

  # Custom column labels:
  python make_final_panel.py --exp-dir experiments/exp_xxx \
    --pack-labels default="AllenAI" spatial10k="Ours" objaverse_curated="Objaverse"
"""

import argparse
import os
import re
from PIL import Image, ImageDraw, ImageFont, ImageChops


DEFAULT_PACK_LABELS = {
    "default": "Default (AllenAI)",
    "spatial10k": "AmaraSpatial-10K",
    "objaverse_curated": "Objaverse Matched",
}


def autocrop(img, padding=10):
    """Crop whitespace from image edges."""
    bg = Image.new(img.mode, img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    if bbox:
        l, t, r, b = bbox
        l, t = max(0, l - padding), max(0, t - padding)
        r, b = min(img.width, r + padding), min(img.height, b + padding)
        return img.crop((l, t, r, b))
    return img


def get_label(dirname):
    """Extract a short label from a scene directory name."""
    name = re.sub(r"^\d+_", "", dirname).replace("_", " ").strip()
    words = name.split()[:5]
    return " ".join(words).title()


def main():
    parser = argparse.ArgumentParser(description="Generate scene comparison panel")
    parser.add_argument("--exp-dir", required=True, help="Experiment directory with results/ subdirectory")
    parser.add_argument("--output", default=None, help="Output PNG path (default: <exp-dir>/panel.png)")
    parser.add_argument("--scenes", default=None, help="Comma-separated scene prefixes to include (e.g. 001,003,004)")
    parser.add_argument("--packs", default=None, help="Comma-separated pack names to include (default: all found)")
    parser.add_argument("--pack-labels", nargs="*", default=[], help="Pack label overrides as key=value pairs")
    parser.add_argument("--cell-size", type=int, default=250, help="Cell size in pixels")
    parser.add_argument("--label-width", type=int, default=180, help="Row label column width")
    parser.add_argument("--font-size", type=int, default=20, help="Label font size")
    parser.add_argument("--autocrop", action="store_true", default=True, help="Auto-crop whitespace from renders")
    parser.add_argument("--no-autocrop", dest="autocrop", action="store_false")
    args = parser.parse_args()

    results_dir = os.path.join(args.exp_dir, "results")

    # Discover packs
    all_packs = sorted(d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d)))
    packs = args.packs.split(",") if args.packs else all_packs

    # Parse label overrides
    pack_labels = dict(DEFAULT_PACK_LABELS)
    for pair in args.pack_labels:
        k, v = pair.split("=", 1)
        pack_labels[k] = v

    # Scene filter
    scene_filter = set(args.scenes.split(",")) if args.scenes else None

    # Discover scenes present in ALL packs
    scenes = []
    first_pack_dir = os.path.join(results_dir, packs[0])
    all_scenes = sorted(d for d in os.listdir(first_pack_dir) if os.path.isdir(os.path.join(first_pack_dir, d)))

    for scene_dir in all_scenes:
        prefix = scene_dir[:3]
        if scene_filter and not any(scene_dir.startswith(p) for p in scene_filter):
            continue

        # Check all packs have this scene with a topdown.png
        images = {}
        all_present = True
        for pack in packs:
            img_path = os.path.join(results_dir, pack, scene_dir, "topdown.png")
            if os.path.exists(img_path):
                images[pack] = img_path
            else:
                all_present = False
                break

        if all_present:
            scenes.append((scene_dir, prefix, images))

    print(f"Packs: {packs}")
    print(f"Scenes: {len(scenes)}")
    for s, p, _ in scenes:
        print(f"  {p}: {get_label(s)}")

    if not scenes:
        print("No scenes found with renders in all packs!")
        return

    # Build panel
    cell = args.cell_size
    label_w = args.label_width
    header_h = 45

    cols = len(packs)
    rows = len(scenes)

    panel_w = label_w + cols * cell
    panel_h = header_h + rows * cell

    panel = Image.new("RGB", (panel_w, panel_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)

    # Load fonts
    font_size = args.font_size
    header_size = font_size + 2
    for font_paths in [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ]:
        try:
            font = ImageFont.truetype(font_paths[0], font_size)
            font_h = ImageFont.truetype(font_paths[1], header_size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()
        font_h = font

    # Column headers
    for j, pack in enumerate(packs):
        x = label_w + j * cell + cell // 2
        label = pack_labels.get(pack, pack)
        bbox = draw.textbbox((0, 0), label, font=font_h)
        tw = bbox[2] - bbox[0]
        draw.text((x - tw // 2, 15), label, fill=(0, 0, 0), font=font_h)

    # Rows
    for i, (scene_dir, prefix, images) in enumerate(scenes):
        y = header_h + i * cell

        label = get_label(scene_dir)
        draw.text((10, y + cell // 2 - 8), label, fill=(0, 0, 0), font=font)

        for j, pack in enumerate(packs):
            x = label_w + j * cell
            img = Image.open(images[pack]).convert("RGB")
            if args.autocrop:
                img = autocrop(img)
            img = img.resize((cell - 6, cell - 6), Image.LANCZOS)
            panel.paste(img, (x + 3, y + 3))

        draw.line([(0, y), (panel_w, y)], fill=(200, 200, 200), width=1)

    # Column separators
    for j in range(cols + 1):
        x = label_w + j * cell
        draw.line([(x, 0), (x, panel_h)], fill=(200, 200, 200), width=1)

    draw.line([(0, panel_h - 1), (panel_w, panel_h - 1)], fill=(200, 200, 200), width=1)

    output = args.output or os.path.join(args.exp_dir, "panel.png")
    panel.save(output, quality=95)
    print(f"\nSaved: {output} ({panel_w}x{panel_h})")


if __name__ == "__main__":
    main()
