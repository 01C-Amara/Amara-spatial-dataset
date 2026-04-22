---
license: cc-by-4.0
task_categories:
  - text-to-3d
  - image-to-3d
size_categories:
  - 10K<n<100K
tags:
  - 3d
  - mesh
  - glb
  - synthetic
  - spatial
  - webdataset
pretty_name: AmaraSpatial10k
configs:
  - config_name: default
    data_files: "metadata/*.parquet"
---

# AmaraSpatial10k

![AmaraSpatial10k Hero](figures/AmaraSpatialHero.png)

**Ten thousand AI-generated 3D meshes across 65 categories** — from basilisks to bassoons, cottages to cosmic stations — each shipped with rich metadata, five camera renders, a seed image, and a paired collision mesh. Built by **Zero One Creative** for the research, games, and creative-AI communities.

* PBR Textures
* High Fidelity Collision Meshes
* Consistant Anchor Origins
* Semantically Rich Descriptions
* High quality seed images + Renders

![Category Distribution](figures/category_donut.png)


## At a glance

| | |
|---|---|
| Assets | **10,071** |
| Total size | ~130 GB |
| Top categories | 65 (`ClassLabel`) |
| Sub-categories | 476 (`ClassLabel`) |
| Metadata format | Parquet (with HF `Image` features inline) |
| Mesh format | WebDataset tar shards (GLB binary) |
| Licence | CC BY 4.0 |




## What's in the box

Every asset ships with:

- **A seed image** — the text-conditioned synthesis prompt that generated the mesh
- **A main GLB mesh** — UV-unwrapped, ~10 MB typical, 2k-texture  
- **A collision GLB** — simplified convex-ish hull for physics
- **Five camera renders** — perspective isometric view plus four cardinal orthographic views
- **Rich metadata** — 28 geometric and quality metrics, two descriptions, structured category labels

Every column is filterable. Query "all animals with >80% watertightness and <50k vertices" with a single Parquet predicate.

## Repository layout

```
metadata/
  train-00000-of-00006.parquet   ~2.5 GB each, 6 shards
  …
meshes/
  shard-00000.tar                ~5 GB each, 21 shards
  shard-00001.tar                contains <asset_id>.glb + <asset_id>.collision.glb
  …
manifest.parquet                 asset_id → mesh_shard + category labels (small index)
top_categories.json              65 sorted ClassLabel names
sub_categories.json              476 sorted ClassLabel names
```

You don't need to download 130 GB just to poke around. The **metadata parquet** (~ 15 GB) has everything — descriptions, renders, quality scores — and downloads in minutes. The **mesh tars** (~115 GB) only matter when you actually want the 3D files.

## Schema

Every row in `metadata/*.parquet` has:

**Identity** — `asset_id` (primary key), `top_category`, `sub_category`, `asset_basename`  
**Prompt** — `brief_description`, `full_description`  
**Visual** (HF `Image` features) — `seed_image`, `render_perspective`, `render_front`, `render_back`, `render_left`, `render_right`  
**Mesh pointers** — `mesh_shard`, `mesh_path`, `collision_path` (join into the matching tar)  
**Geometry** — `vertices`, `decimation_faces`, `approx_islands`, `texture_size`, `aabb[3]`, `anchor_origin[3]`  
**Quality** — `watertight_percent`, `manifold_edge_ratio`, `degenerate_triangle_count`, `non_manifold_vertices`, `has_uv_coordinates`, `euler_number`, `unique_edges`  
**Collision mesh** — `collision_volume_ratio`, `collision_vertices`, `collision_faces`  
**Derived geometry** — `surface_area`, `mesh_volume`, `bounding_box_volume`, `average_edge_length`, `aspect_ratio`  

## Quickstart

### Browse and filter metadata (~15 GB)

```python
from datasets import load_dataset

ds = load_dataset("zero-one-creative/spatial-10k", split="train")
print(ds)

# High-quality animals only
animals = ds.filter(
    lambda r: r["top_category"] == "Animals" and r["watertight_percent"] > 80
)
print(f"{len(animals)} clean animal meshes")
animals[0]["render_perspective"].show()
```

### Stream meshes for training

```python
import webdataset as wds

url = "https://huggingface.co/datasets/zero-one-creative/spatial-10k/resolve/main/meshes/shard-{00000..00020}.tar"
pipeline = wds.WebDataset(url, shardshuffle=True).shuffle(1000)

for sample in pipeline:
    asset_id  = sample["__key__"]           # e.g. "Animals_Dragon_SM_MeshGen_FireDragon"
    glb_bytes = sample["glb"]               # main mesh
    coll_bytes = sample["collision.glb"]    # collision mesh
    # Join with metadata by asset_id for prompts + geometry fields
```

### Fetch a single asset by ID

```python
from huggingface_hub import hf_hub_download
import tarfile

row = next(r for r in ds if r["asset_id"] == "Animals_Dragon_SM_MeshGen_FireDragon")
shard = hf_hub_download(
    "zero-one-creative/spatial-10k",
    f"meshes/shard-{row['mesh_shard']:05d}.tar",
    repo_type="dataset",
)
with tarfile.open(shard) as t:
    glb_bytes = t.extractfile(row["mesh_path"]).read()
```

### Download the whole dataset (~130 GB)

```bash
hf download zero-one-creative/spatial-10k --repo-type dataset --local-dir ./spatial-10k
```

Resumable and parallel. Use `--include "metadata/*"` to grab only the metadata side.

## Generation and QC methodology

Every asset was produced through Zero One Creative's synthesis pipeline: **text-to-image seed → image-to-3D mesh → UV unwrap → mesh decimation → collision-hull simplification → multi-view render**. Every output was then quality-checked on both the main mesh and the collision mesh:

| Check | Metric | Column |
|---|---|---|
| Closed-surface completeness | Percentage of watertight triangulation | `watertight_percent` |
| Manifold geometry | Fraction of edges shared by exactly 2 faces | `manifold_edge_ratio` |
| Degenerate triangles | Zero-area / collinear triangle count | `degenerate_triangle_count` |
| Non-manifold vertices | Vertices where surface self-intersects | `non_manifold_vertices` |
| Topology | Euler characteristic | `euler_number` |
| Collision fit | Collision-hull volume / main-mesh volume | `collision_volume_ratio` |
| UV coverage | Whether UV coordinates are present | `has_uv_coordinates` |

Every metric is exposed as a top-level column rather than buried in a JSON blob — filter for your own quality bar rather than accepting ours. We deliberately kept borderline-watertight meshes (some as low as 22%) because the right threshold depends on downstream use.


## Licence

Released under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**. You are free to use, remix, redistribute, and build upon the assets for any purpose including commercial, provided you give appropriate credit.

## Citation

```bibtex
@dataset{zoc_amaraspatial10k_2026,
  title   = {AmaraSpatial10k: Ten Thousand Synthetic 3D Assets with Rich Metadata},
  author  = {Zero One Creative},
  year    = {2026},
  url     = {https://huggingface.co/datasets/zero-one-creative/spatial-10k},
  license = {CC BY 4.0}
}
```
