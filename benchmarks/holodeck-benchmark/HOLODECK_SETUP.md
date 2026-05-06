# Holodeck EC2 Instance Setup

## Instance Details
- **Instance Name:** holodeck-dev
- **Type:** g4dn.xlarge (~$0.53/hr) -- 1x NVIDIA Tesla T4 (16GB VRAM), 4 vCPU, 16GB RAM
- **AMI:** ami-09d0a18beb02cc7d4 (Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7, Ubuntu 22.04, 2026-04-19)
- **Region:** us-east-1
- **Public IP:** 184.73.36.219 (changes on stop/start -- re-check with describe-instances)
- **Storage:** 200GB gp3 encrypted root volume
- **SSH Key:** mesh-gen (existing key pair)

## Networking (attached to existing datalake VPC)
- **VPC:** vpc-0299728a679df46d4
- **Subnet:** subnet-015551fa505d2ac37 (public, us-east-1a)
- **Security Group:** sg-0ca3783e2a23d5b76 (review-app-sg -- ports 22, 8501, egress all)
- **IAM Instance Profile:** datalake-prod-review-app (can assume admin role for S3 access)

## SSH Access
```bash
ssh -i /path/to/mesh-gen.pem ubuntu@184.73.36.219
```

## Reproducible Install (from scratch)

### 1. System Dependencies
```bash
sudo apt-get update && sudo apt-get install -y python3.10-venv xvfb xserver-xorg libxrender1 libxi6 libglib2.0-0 libsm6 libxext6
```

### 2. Python Virtual Environment
```bash
python3 -m venv ~/holodeck-env
source ~/holodeck-env/bin/activate
pip install --upgrade pip
```

### 3. Clone Holodeck (main branch)
```bash
cd ~
git clone https://github.com/allenai/Holodeck.git
cd Holodeck
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
pip install moviepy==1.0.3  # REQUIRED: v2 removed moviepy.editor
pip install --extra-index-url https://ai2thor-pypi.allenai.org ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897
pip install -e .
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install objaverse boto3
```

### 5. Download Holodeck Assets
```bash
python -m objathor.dataset.download_holodeck_base_data --version 2023_09_23
python -m objathor.dataset.download_annotations --version 2023_09_23
python -m objathor.dataset.download_features --version 2023_09_23

# Assets tarball -- use wget (Python downloader truncates at ~77%)
wget -c https://pub-daedd7738a984186a00f2ab264d06a07.r2.dev/2023_09_23/assets.tar \
  -O ~/.objathor-assets/2023_09_23/assets.tar

# Verify and extract
tar tf ~/.objathor-assets/2023_09_23/assets.tar > /dev/null 2>&1 && echo "OK" || echo "CORRUPT"
cd ~/.objathor-assets/2023_09_23/ && tar xf assets.tar
ls assets/ | wc -l  # expect 50,092
```

### 6. CRITICAL: Disable Multiprocessing
Holodeck hangs at "Selecting objects" due to multiprocessing deadlocks (GitHub issues #3, #65).
Two files need patching:

**object_selector.py** (line 63):
```bash
sed -i 's/self.multiprocessing = True/self.multiprocessing = False/' \
  ~/Holodeck/ai2holodeck/generation/object_selector.py
```

**small_objects.py** (line 170) -- replace Pool with sequential execution:
```bash
cd ~/Holodeck
python3 -c "
with open('ai2holodeck/generation/small_objects.py', 'r') as f:
    content = f.read()
content = content.replace(
    '''        pool = multiprocessing.Pool(processes=4)
        results = pool.map(self.select_small_objects_per_receptacle, packed_args)
        pool.close()
        pool.join()''',
    '        results = [self.select_small_objects_per_receptacle(args) for args in packed_args]'
)
with open('ai2holodeck/generation/small_objects.py', 'w') as f:
    f.write(content)
print('Done')
"
```

### 7. Start Virtual Display (for scene rendering)
```bash
Xvfb :99 -screen 0 2048x2048x24 +extension GLX &
export DISPLAY=:99
```

## Running Holodeck
```bash
source ~/holodeck-env/bin/activate
cd ~/Holodeck
export OPENAI_API_KEY=<key>
export DISPLAY=:99

python -u ai2holodeck/main.py --query "a small bedroom with a desk" 2>&1 | tee ~/holodeck_run.log
```

Output saved to `~/Holodeck/data/scenes/<scene_name>-<timestamp>/`.

Requires OpenAI API key with access to gpt-4o-2024-05-13.

### Useful Flags
```
--save_dir DIR              # Custom output directory
--single_room True          # Single room scene
--generate_image True       # Generate top-down image (default)
--generate_video True       # Generate video walkthrough
--use_constraint True       # Use spatial constraints (default)
--random_selection True     # More diverse object selection
```

## First Successful Run
```
Scene: "a small bedroom with a desk"
Output: ~/Holodeck/data/scenes/a_small_bedroom_with_a_desk-2026-04-21-13-44-45-467882/
```

## Directory Layout on Instance
```
~/Holodeck/                       # Holodeck source code (main branch)
~/holodeck-env/                   # Python venv
~/.objathor-assets/
  2023_09_23/                     # Default Holodeck assets
    assets/                       #   50K 3D assets (22GB)
    features/                     #   SBERT + CLIP feature embeddings
    annotations.json.gz           #   Asset annotations
  spatial10k/                     # Spatial10k assets (ASSETS_VERSION=spatial10k)
    assets/                       #   10K converted THOR assets
    features/                     #   CLIP + SBERT embeddings
    annotations.json.gz           #   Holodeck-format annotations
  holodeck/2023_09_23/            # THOR base objects (doors, windows, etc.)
~/.ai2thor/                       # AI2-THOR Unity runtime (auto-downloaded)
~/spatial10k/                     # HuggingFace dataset (metadata + renders)
~/spatial10k_meshes/              # Raw GLB files (115GB)
~/Holodeck/data/scenes/           # Generated scene output
~/build_spatial10k_assets.py      # Annotations + embeddings builder
~/convert_glb_to_thor.py          # GLB to THOR format converter
```

## Spatial10k Asset Mode

Holodeck can run with either the default 50K Objaverse assets or Spatial10k assets.

### Building Spatial10k assets (one-time)
```bash
# 1. Download dataset from HuggingFace
pip install datasets
python3 -c "
from datasets import load_dataset
ds = load_dataset('ZeroOneCreative/amara-spatial-10k', split='train')
ds.save_to_disk('/home/ubuntu/spatial10k')
"

# 2. Download mesh shards (~115GB)
python3 << 'DL'
from huggingface_hub import hf_hub_download, list_repo_tree
import os, subprocess
out = os.path.expanduser("~/spatial10k_meshes")
os.makedirs(out, exist_ok=True)
files = [f for f in list_repo_tree("ZeroOneCreative/amara-spatial-10k", repo_type="dataset", path_in_repo="meshes") if hasattr(f, "rfilename")]
for i, f in enumerate(files):
    print(f"[{i+1}/{len(files)}] {f.rfilename}")
    path = hf_hub_download("ZeroOneCreative/amara-spatial-10k", f.rfilename, repo_type="dataset", local_dir=out)
    subprocess.run(["tar", "xf", path, "-C", out], check=True)
    os.remove(path)
DL

# 3. Build Holodeck-compatible annotations + embeddings (~35 min)
python ~/build_spatial10k_assets.py

# 4. Convert GLBs to THOR format (~7 hrs, resumable)
python ~/convert_glb_to_thor.py
```

### Running with Spatial10k only (no default THOR objects)
```bash
export ASSETS_VERSION="spatial10k"
export HD_BASE_VERSION="spatial10k"
export DISPLAY=:99
export OPENAI_API_KEY=<key>
python -u ai2holodeck/main.py --query "a cozy coffee shop"
```
This uses only Spatial10k assets for furniture/objects. Doors/windows/doorframes are
still THOR built-ins (structural elements required by the room generator).

### Running with defaults (Objaverse 50K + THOR base)
```bash
unset ASSETS_VERSION
unset HD_BASE_VERSION
export DISPLAY=:99
export OPENAI_API_KEY=<key>
python -u ai2holodeck/main.py --query "a cozy coffee shop"
```

### Patches required (all modes)
```bash
# 1. Multiprocessing deadlock fix
sed -i 's/self.multiprocessing = True/self.multiprocessing = False/' \
  ~/Holodeck/ai2holodeck/generation/object_selector.py

# 2. Small objects multiprocessing fix (replace Pool with sequential)
# See setup_holodeck.sh Step 5 for the Python patch

# 3. THOR_COMMIT_ID fix for non-default ASSETS_VERSION strings
sed -i 's/if ASSETS_VERSION > "2023_09_23":/if ASSETS_VERSION == "2024_08_16":/' \
  ~/Holodeck/ai2holodeck/constants.py
```

### Spatial10k empty THOR base setup (one-time)
To prevent THOR base objects from mixing in, create an empty base:
```bash
mkdir -p ~/.objathor-assets/holodeck/spatial10k/thor_object_data

# Empty annotations
python3 -c "import compress_json, os; compress_json.dump({}, os.path.expanduser('~/.objathor-assets/holodeck/spatial10k/thor_object_data/annotations.json.gz'))"

# Empty features
python3 -c "
import pickle, os, numpy as np
base = os.path.expanduser('~/.objathor-assets/holodeck/spatial10k/thor_object_data')
for name, data in [('clip_features.pkl', {'uids':[],'img_features':np.zeros((0,3,768),dtype=np.float32)}),
                    ('sbert_features.pkl', {'uids':[],'text_features':np.zeros((0,768),dtype=np.float32)})]:
    with open(os.path.join(base, name), 'wb') as f: pickle.dump(data, f)
"

# Symlink shared data (materials, renders) from default base
for d in ~/.objathor-assets/holodeck/2023_09_23/*/; do
  name=\$(basename "\$d")
  [ "\$name" != "thor_object_data" ] && ln -sf "\$d" ~/.objathor-assets/holodeck/spatial10k/"\$name"
done
```

## Verified Working (2026-04-22)
- Default mode: "a small bedroom with a desk" -- generated successfully
- Spatial10k mode: "a cozy coffee shop" -- generated successfully with full THOR rendering
- Both modes produce scene JSON + top-down PNG

## TODO
- [ ] Download filtered Objaverse categories for additional asset variety

## Cost
- g4dn.xlarge: ~$0.53/hr ($12.72/day)
- 500GB gp3 EBS: ~$1.33/day (resized from 200GB for mesh storage)
- **Total: ~$13/day while running**
- **Remember to stop the instance when not in use**

## Cleanup
```bash
# Stop (preserves data, stops compute charges)
aws ec2 stop-instances --instance-ids <INSTANCE_ID> --region us-east-1

# Terminate (destroys everything)
aws ec2 terminate-instances --instance-ids <INSTANCE_ID> --region us-east-1
```

## Troubleshooting Notes
- **"Stuck at Selecting objects"** -- Multiprocessing deadlock. Disable in both object_selector.py AND small_objects.py (see Step 6)
- **ai2thor from PyPI does NOT work** -- must use custom build from ai2thor-pypi.allenai.org
- **moviepy must be v1.x** -- v2 removed moviepy.editor which Holodeck imports
- **PyTorch must be >= 2.4** -- upgrade after initial install for transformers/sentence-transformers compat
- **"No valid X display found"** -- start Xvfb with 2048x2048 resolution and GLX extension
- **Assets tarball download truncates** -- use `wget -c` instead of the Python downloader
- **AMI search pattern** -- use `*Deep Learning*Ubuntu 22.04*` to find DLAMI
- **v2 branch** -- exists but has additional dependency issues (langchain v2, different ai2thor commit); main branch is more reliable
