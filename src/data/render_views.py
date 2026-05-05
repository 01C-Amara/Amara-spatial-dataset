"""Render 4 orthographic + 1 perspective view for a GLB through the unified HDRI pipeline.

Same shader, HDRI, tonemap, and camera math used for both AmaraSpatial and Objaverse —
so CLIP embeddings comparing the two datasets are pipeline-symmetric.
"""

import argparse
from pathlib import Path

from data import render


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glb", required=True, help="Path to a single GLB file.")
    ap.add_argument("--out-dir", required=True, help="Directory for the 5 output PNGs.")
    ap.add_argument("--hdri", required=True, help="Path to studio.exr (or any equirectangular HDRI).")
    ap.add_argument("--ortho-size", type=int, default=256)
    ap.add_argument("--perspective-size", type=int, default=512)
    ap.add_argument("--ssaa", type=int, default=2, help="Supersample factor.")
    ap.add_argument("--exposure", type=float, default=1.15)
    ap.add_argument("--background", default="#ffffff")
    ap.add_argument("--pitch", type=float, default=35.0)
    ap.add_argument("--yaw", type=float, default=45.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bg_rgb = render.parse_color(args.background)
    paths = render.render_all_views(
        glb_path=Path(args.glb),
        out_dir=Path(args.out_dir),
        hdri_path=Path(args.hdri),
        ortho_size=args.ortho_size,
        perspective_size=args.perspective_size,
        bg_rgb=bg_rgb,
        exposure=args.exposure,
        ssaa=args.ssaa,
        pitch_deg=args.pitch,
        yaw_deg=args.yaw,
        force=args.force,
    )
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
