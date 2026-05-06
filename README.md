# AmaraSpatial-10K Dataset Analysis and Reproducibility

Code for analysis, benchmarking, visualization, and paper artifact reproduction for the AmaraSpatial-10K dataset and comparative 3D datasets including Objaverse, HSSD, GSO, and ABO.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## Fetch data

Manifests, benchmark metrics, CLIP embeddings, cached figure diagnostics, and selected renders are hosted on the project Hugging Face dataset.

```bash
python data/fetch.py              # manifests, metrics, embeddings, and selected renders
python data/fetch.py --minimal    # manifests, metrics, cached diagnostics, and label vocabulary
```

This populates `data/` with:

```text
data/
  manifest.parquet
  manifest_objaverse.parquet
  index.parquet
  metrics/
  clip/
    coherence_per_asset.csv
    coherence_per_asset_objaverse.csv
    retrieval_per_query.csv
    retrieval_per_query_objaverse.csv
    embeddings/
    embeddings_objaverse/
  renders/
    clip_cache_hdri/
    amara/
    objaverse/
```

## Reproduce Paper Artifacts

Figures land in `results/`, tables in `results/tables/` as CSV and LaTeX.

| Paper artifact | Run | Needs |
|---|---|---|
| Category histogram | `python src/visualization/fig02_category_histogram.py` | manifest |
| Triangle count histogram | `python src/visualization/fig06_triangle_count.py` | metrics JSONs |
| Scale plausibility figures | `python src/visualization/plot_sps.py` and `python src/visualization/plot_scale_boxplot.py` | metrics JSONs |
| Cross-dataset histograms | `python src/visualization/plot_histograms.py` | metrics JSONs |
| CLIP coherence histogram | `python src/visualization/fig07_clip_coherence.py` | CLIP coherence CSVs |
| CLIP view sensitivity grid | `python src/visualization/fig08_clip_view_sensitivity.py` | selected renders, label vocabulary, open_clip |
| CLIP retrieval grid | `python src/visualization/fig09_clip_retrieval_grid.py` | embeddings, selected renders, open_clip |
| Mesh-to-embodiment robotics figure | `python src/visualization/fig10_mesh_to_embodiment.py --robotics-root <AmaraRoboticsLab>` | AmaraRoboticsLab checkout, Blender, MuJoCo |
| CLIP coherence and retrieval tables | `python src/analysis/tab_clip_metrics.py` | embeddings |
| CLIP label ablation table | `python src/analysis/tab_ablation.py` | embeddings, open_clip |

`tab_clip_metrics.py` also regenerates the per-asset CLIP coherence CSV caches from the canonical 10,071-asset embeddings. Its `semantic_richness_proxy` output is a lightweight text-length diagnostic, not the paper's full concept-density table.

## Benchmark Analysis

The original mesh acquisition, metadata extraction, geometric analysis, and metric aggregation entry points are kept under `src/data/download.py`, `src/metadata/`, `src/analysis/geometry.py`, and `src/analysis/metrics.py`.

## Re-render and re-encode

The render code can regenerate paper-facing views and CLIP embeddings from local GLBs.

```bash
python src/data/render_dataset.py \
  --manifest data/manifest_objaverse.parquet \
  --glb-dir <path-to-objaverse-glbs> \
  --out-dir data/objaverse_unified \
  --hdri <path-to-studio.exr>

python src/analysis/encode_clip.py \
  --manifest data/manifest_objaverse.parquet \
  --render-dir data/objaverse_unified \
  --out-dir data/clip/embeddings_objaverse_unified

python src/analysis/compare_pipelines.py
```

Single-asset renders use `src/data/render_views.py`, which calls the same render module.

## Robotics and Embodied AI

The paper's robotics and embodied AI section (grasping, manipulation, and embodiment baselines on AmaraSpatial-10K assets) is reproduced from a bundled submodule:

- [benchmarks/amara-robotics-baselines](benchmarks/amara-robotics-baselines/)

That directory contains physics stability checks (Habitat-Sim drop tests), graspability analysis (ManiSkill/SAPIEN antipodal sampling), asset filtering and config generation scripts, and a browser-based results inspector. It carries its own dependencies (e.g. Habitat, ManiSkill, SAPIEN); see its own README for setup instructions.

## Holodeck Scene Generation Benchmark

The paper's scene composition benchmark (comparing AmaraSpatial-10K, Objaverse 01C Curated, and AllenAI's default pack in Holodeck) is reproduced from a bundled submodule:

- [benchmarks/holodeck-benchmark](benchmarks/holodeck-benchmark/)

That directory contains scripts for asset pack preparation, batch scene generation across packs, geometric and VLM-based quality scoring, and LaTeX table generation. It requires a GPU instance with AI2-THOR and an OpenAI API key; see its own README for setup instructions.

## Repository layout

```text
src/
  analysis/        geometry metrics, CLIP search, table generation, embedding encoder
  data/            acquisition, paths, IO, fetch helpers, render CLIs
  metadata/        metadata extraction helpers
  visualization/   paper figure scripts
data/              fetched artifacts, gitignored except fetch/docs
results/           generated figures and tables
docs/
```

## Dataset Information

For more details on the AmaraSpatial10k dataset itself, see [docs/dataset_card.md](docs/dataset_card.md).

## Citation

If you use this code or dataset, cite the AmaraSpatial-10K paper.

## License

CC BY 4.0. See `LICENSE`.
