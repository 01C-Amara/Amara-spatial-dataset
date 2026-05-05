"""Batch-render every GLB referenced in a manifest through the unified HDRI pipeline.

Used to symmetrize the rendering between AmaraSpatial-10K and Objaverse for the CLIP
benchmark. Each asset gets 4 orthographic views (front/right/back/left). Perspective is
optional and adds ~2x runtime.

Idempotent: existing complete output dirs are skipped unless --force.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import pandas as pd

from data import render


def _worker(args):
    glb_path, out_dir, hdri, ortho_size, perspective_size, ssaa, exposure, bg_rgb, with_perspective, force = args
    out_dir = Path(out_dir)
    expected = [out_dir / f"{v}.png" for v in render.ORTHO_VIEWS]
    if with_perspective:
        expected.append(out_dir / "perspective.png")
    if not force and all(p.is_file() and p.stat().st_size > 0 for p in expected):
        return out_dir.name, "skip"
    try:
        if with_perspective:
            render.render_all_views(
                glb_path=glb_path, out_dir=out_dir, hdri_path=hdri,
                ortho_size=ortho_size, perspective_size=perspective_size,
                bg_rgb=bg_rgb, exposure=exposure, ssaa=ssaa, force=force,
            )
        else:
            env = render.load_hdri(hdri, exposure)
            mesh = render.load_mesh(glb_path)
            tex, uv_arr = render._extract_texture(mesh)
            vc = None if tex is not None else render._bake_vertex_colors(mesh)
            from PIL import Image
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
            out_dir.mkdir(parents=True, exist_ok=True)
            render_size = ortho_size * max(1, ssaa)
            for name, (view_dir, up) in render.ORTHO_VIEWS.items():
                out = out_dir / f"{name}.png"
                if out.is_file() and not force:
                    continue
                rgb = render.render_ortho(mesh, view_dir, up, env, render_size, bg_rgb,
                                          tex=tex, uv_arr=uv_arr, vertex_colors=vc)
                img = Image.fromarray(rgb)
                if render_size != ortho_size:
                    img = img.resize((ortho_size, ortho_size), resample)
                img.save(out)
        return out_dir.name, "ok"
    except Exception as e:
        return out_dir.name, f"fail:{type(e).__name__}:{e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="Parquet with one row per asset.")
    ap.add_argument("--asset-col", default="asset_name", help="Column with the asset identifier.")
    ap.add_argument("--glb-dir", required=True, help="Directory holding <asset>.glb files.")
    ap.add_argument("--out-dir", required=True, help="Directory to write <asset>/<view>.png.")
    ap.add_argument("--hdri", required=True)
    ap.add_argument("--ortho-size", type=int, default=256)
    ap.add_argument("--perspective-size", type=int, default=512)
    ap.add_argument("--ssaa", type=int, default=1)
    ap.add_argument("--exposure", type=float, default=1.15)
    ap.add_argument("--background", default="#ffffff")
    ap.add_argument("--with-perspective", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = pd.read_parquet(args.manifest)
    glb_dir = Path(args.glb_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    bg_rgb = render.parse_color(args.background)

    tasks = []
    for asset in df[args.asset_col]:
        glb = glb_dir / f"{asset}.glb"
        if not glb.is_file():
            continue
        tasks.append((str(glb), str(out_root / asset), str(args.hdri),
                      args.ortho_size, args.perspective_size, args.ssaa,
                      args.exposure, bg_rgb, args.with_perspective, args.force))
    if args.limit:
        tasks = tasks[:args.limit]

    print(f"{len(tasks):,} GLBs -> {out_root}  (workers={args.workers}, ortho={args.ortho_size}, ssaa={args.ssaa}, perspective={args.with_perspective})")
    start = time.time()
    ok = skip = fail = 0
    fails = []
    with mp.Pool(args.workers) as pool:
        for i, (name, status) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=2), 1):
            if status == "ok":     ok += 1
            elif status == "skip": skip += 1
            else:                  fail += 1; fails.append((name, status))
            if i % 100 == 0 or i == len(tasks):
                elapsed = time.time() - start
                rate = i / max(elapsed, 1e-6)
                eta = (len(tasks) - i) / max(rate, 1e-6)
                print(f"  {i:>5}/{len(tasks)}   ok={ok} skip={skip} fail={fail}   {rate:.2f}/s   ETA {eta/60:.1f} min")
    print(f"done in {(time.time()-start)/60:.1f} min   ok={ok} skip={skip} fail={fail}")
    if fails:
        log = out_root / "_render_failures.log"
        log.write_text("\n".join(f"{n}\t{s}" for n, s in fails), encoding="utf-8")
        print(f"failures logged to {log}")


if __name__ == "__main__":
    main()
