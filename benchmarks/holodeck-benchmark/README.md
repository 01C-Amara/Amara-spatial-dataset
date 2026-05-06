# Holodeck Scene Generation Benchmark

Benchmark for evaluating 3D asset packs in procedural scene generation using [Holodeck](https://github.com/allenai/Holodeck) (Allen AI). Compares scene quality when swapping the underlying asset bank while holding the generation pipeline constant.

Part of the [AmaraSpatial-10K](https://huggingface.co/datasets/ZeroOneCreative/amara-spatial-10k) paper.

## Asset Packs

| Pack | Assets | Description |
|---|---|---|
| Default (AllenAI) | 51K | Allen AI's preprocessed Objaverse 1.0 + THOR base objects |
| AmaraSpatial-10K | 10K | Our metric-scaled, semantically anchored 3D assets |
| Objaverse 01C Curated | 10.4K | Objaverse 1.0 filtered for indoor categories + scale plausibility |

## Quick Start

### Prerequisites

- EC2 instance with GPU (tested on g4dn.xlarge / g4dn.4xlarge)
- Deep Learning AMI (Ubuntu 22.04)
- OpenAI API key (for Holodeck's GPT-4o scene planning)
- Gemini API key (for VLM perceptual scoring)

### 1. Setup Holodeck

```bash
git clone https://github.com/allenai/Holodeck.git ~/Holodeck
cd ~/Holodeck && pip install -r requirements.txt && pip install -e .

# Install correct ai2thor build and fix moviepy
pip install --extra-index-url https://ai2thor-pypi.allenai.org \
  ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897
pip install moviepy==1.0.3

# Apply reproducibility patches
bash patch_holodeck.sh ~/Holodeck
```

### 2. Prepare Asset Packs

**AmaraSpatial-10K:**
```bash
pip install datasets
python build_spatial10k_assets.py
# Download mesh shards from HuggingFace, then:
find ~/spatial10k_meshes -name "*.glb" ! -name "*.collision.glb" -print0 | \
  xargs -0 -P4 -I{} python3 convert_one.py {} ~/.objathor-assets/spatial10k/assets/
python setup_empty_thor_base.py spatial10k
```

**Objaverse 01C Curated:**
```bash
python curate_objaverse.py --output-dir ~/objaverse_curated
python build_holodeck_pack.py --input-dir ~/objaverse_curated
cp -r ~/objaverse_curated/holodeck_pack/* ~/.objathor-assets/objaverse_curated/
python setup_empty_thor_base.py objaverse_curated
```

### 3. Run Experiments

```bash
export OPENAI_API_KEY=<key>
export DISPLAY=:99
Xvfb :99 -screen 0 2048x2048x24 +extension GLX &

# Generate scenes across all 3 packs
python run_experiment.py --prompts-file prompts.txt --packs all
```

### 4. Score and Summarise

```bash
# Geometric metrics (from scene JSON)
python score_scenes_json.py --exp-dir ~/experiments/<exp_id> --scenes 001,003,004,008,009,010

# Perceptual metrics (Gemini VLM)
export GEMINI_API_KEY=<key>
python score_scenes_vlm.py --exp-dir ~/experiments/<exp_id> --scenes 001,003,004,008,009,010

# Aggregate + LaTeX table
python summarize_scores.py --exp-dir ~/experiments/<exp_id>
```

## Scripts

| Script | Purpose |
|---|---|
| `patch_holodeck.sh` | Apply reproducibility patches to a Holodeck clone |
| `setup_empty_thor_base.py` | Create empty THOR base for custom asset packs |
| `build_spatial10k_assets.py` | Build Holodeck annotations + embeddings from AmaraSpatial-10K |
| `curate_objaverse.py` | Filter, sample, and download Objaverse indoor assets |
| `build_holodeck_pack.py` | Analyze, convert, and embed any GLB set for Holodeck |
| `convert_one.py` | Convert a single GLB to THOR pkl.gz format |
| `run_experiment.py` | Batch scene generation across asset packs |
| `score_scenes_json.py` | Compute geometric quality metrics from scene JSON |
| `score_scenes_vlm.py` | Compute perceptual quality metrics via Gemini VLM |
| `summarize_scores.py` | Aggregate scores into comparison table + LaTeX |
| `make_final_panel.py` | Generate figure panel for the paper |
| `prompts.txt` | Evaluation prompts (6 indoor scene types) |

## Evaluation Metrics

**Geometric** (deterministic, from scene JSON):
- Object Overlap, Containment, Floor Contact, Scale Consistency, Spacing Regularity

**Perceptual** (scored 1-10 by Gemini 2.5 Flash):
- Facing Relationships, Grouping Coherence, Compositional Harmony

See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for full methodology and results.

## Citation

```bibtex
@article{amaraspatial10k,
  title={AmaraSpatial-10K: A Semantically Anchored, Metric-Scale 3D Dataset},
  author={Salehi, Mohammad Sadegh and Perkins, Alex and Wong, Raymond},
  year={2026}
}
```

## License

CC-BY-4.0
