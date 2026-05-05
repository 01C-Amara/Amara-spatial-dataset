import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR     = Path(os.environ.get("AMARA_DATA_DIR", REPO_ROOT / "data"))
CLIP_DIR     = DATA_DIR / "clip"
EMBED_DIR    = CLIP_DIR / "embeddings"
RENDER_DIR   = DATA_DIR / "renders"

OUTPUTS_DIR  = Path(os.environ.get("AMARA_OUTPUTS_DIR", REPO_ROOT / "results"))
FIGURES_DIR  = OUTPUTS_DIR
TABLES_DIR   = OUTPUTS_DIR / "tables"

MANIFEST_AMARA     = DATA_DIR / "manifest.parquet"
MANIFEST_OBJAVERSE = DATA_DIR / "manifest_objaverse.parquet"
INDEX_AMARA        = DATA_DIR / "index.parquet"


def ensure_output_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
