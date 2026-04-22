import os
import random
import shutil
import json
import gzip
import csv
from pathlib import Path
import objaverse

# ==========================================
# Configuration
# ==========================================
DOWNLOAD_DIR = "./dataset_benchmarks"
OBJAVERSE_CACHE_DIR = Path.home() / ".objaverse"
TARGET_CATEGORIES = ["chair", "table", "lamp"]
OBJAVERSE_SAMPLE_SIZE = 10000  # Target sample size for each dataset
HSSD_SAMPLE_SIZE = 10000       # Specific target for HSSD
ABO_SAMPLE_SIZE = 10000        # Specific target for ABO
MANIFEST_FILE = os.path.join(DOWNLOAD_DIR, "manifest.json")
METADATA_DIR = os.path.join(DOWNLOAD_DIR, "metadata")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(METADATA_DIR, exist_ok=True)

# ==========================================
# Helper Functions
# ==========================================
def clear_objaverse_cache():
    """Remove corrupted objaverse cache files."""
    if OBJAVERSE_CACHE_DIR.exists():
        print(f"Clearing corrupted cache at {OBJAVERSE_CACHE_DIR}...")
        shutil.rmtree(OBJAVERSE_CACHE_DIR)
        print("Cache cleared.\n")

def load_manifest():
    """Load manifest of downloaded files."""
    if os.path.exists(MANIFEST_FILE):
        with open(MANIFEST_FILE, 'r') as f:
            return json.load(f)
    return {"objaverse": {}, "hssd": {}, "gso": {}, "abo": {}}

def save_manifest(manifest):
    """Save manifest of downloaded files."""
    with open(MANIFEST_FILE, 'w') as f:
        json.dump(manifest, f, indent=2)

def init_manifest_from_existing():
    """Initialize manifest from existing downloaded files."""
    manifest = load_manifest()
    
    # Check objaverse directory
    objaverse_dir = os.path.join(DOWNLOAD_DIR, "objaverse")
    if os.path.exists(objaverse_dir):
        for f in os.listdir(objaverse_dir):
            if f.endswith('.glb'):
                uid = os.path.splitext(f)[0]
                if uid not in manifest.get("objaverse", {}):
                    manifest.setdefault("objaverse", {})[uid] = f
    
    # Check hssd directory
    hssd_dir = os.path.join(DOWNLOAD_DIR, "hssd")
    if os.path.exists(hssd_dir):
        for f in os.listdir(hssd_dir):
            if f.endswith(('.glb', '.obj')):
                model_id = os.path.splitext(f)[0]
                if model_id not in manifest.get("hssd", {}):
                    manifest.setdefault("hssd", {})[model_id] = f
    
    # Check gso directory
    gso_dir = os.path.join(DOWNLOAD_DIR, "gso")
    if os.path.exists(gso_dir):
        for f in os.listdir(gso_dir):
            if f.endswith(('.glb', '.obj')):
                model_id = os.path.splitext(f)[0]
                if model_id not in manifest.get("gso", {}):
                    manifest.setdefault("gso", {})[model_id] = f
    
    # Check abo directory
    abo_dir = os.path.join(DOWNLOAD_DIR, "abo")
    if os.path.exists(abo_dir):
        for f in os.listdir(abo_dir):
            if f.endswith(('.glb', '.obj')):
                model_id = os.path.splitext(f)[0]
                if model_id not in manifest.get("abo", {}):
                    manifest.setdefault("abo", {})[model_id] = f
    
    save_manifest(manifest)
    return manifest

# ==========================================
# Metadata Helper Functions
# ==========================================
def load_metadata(dataset_name):
    """Load metadata for a specific dataset."""
    metadata_file = os.path.join(METADATA_DIR, f"{dataset_name}_metadata.json")
    if os.path.exists(metadata_file):
        with open(metadata_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_metadata(dataset_name, metadata):
    """Save metadata for a specific dataset."""
    metadata_file = os.path.join(METADATA_DIR, f"{dataset_name}_metadata.json")
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"  Saved metadata to {metadata_file}")

def extract_objaverse_metadata(annotations, uids):
    """Extract and format Objaverse metadata for given UIDs."""
    metadata = {}
    for uid in uids:
        if uid in annotations:
            ann = annotations[uid]
            metadata[uid] = {
                "id": uid,
                "name": ann.get("name", ""),
                "description": ann.get("description", ""),
                "tags": [tag.get("name", "") for tag in ann.get("tags", [])],
                "categories": [cat.get("name", "") for cat in ann.get("categories", [])],
                "author": ann.get("user", {}).get("username", "") if ann.get("user") else "",
                "license": ann.get("license", ""),
                "source": "objaverse",
                "source_url": f"https://sketchfab.com/3d-models/{uid}"
            }
    return metadata

# ==========================================
# 1. Download a Fraction of Objaverse
# ==========================================
def download_objaverse_fraction():
    # Setup target directory
    objaverse_dir = os.path.join(DOWNLOAD_DIR, "objaverse")
    os.makedirs(objaverse_dir, exist_ok=True)
    
    print("Fetching Objaverse annotations...")
    
    try:
        annotations = objaverse.load_annotations()
    except EOFError:
        print("Detected corrupted cache file. Clearing and retrying...")
        clear_objaverse_cache()
        annotations = objaverse.load_annotations()
    
    # Load manifest to track downloads
    manifest = load_manifest()
    downloaded_uids = set(manifest.get("objaverse", {}).keys())
    
    # Load existing metadata
    existing_metadata = load_metadata("objaverse")
    
    # Filter UIDs based on target categories
    matched_uids = []
    for uid, metadata in annotations.items():
        tags = [tag['name'].lower() for tag in metadata.get('tags', [])]
        categories = [cat['name'].lower() for cat in metadata.get('categories', [])]
        combined_text = " ".join(tags + categories)
        
        if any(target in combined_text for target in TARGET_CATEGORIES):
            matched_uids.append(uid)
            
    print(f"Found {len(matched_uids)} matching items in Objaverse.")
    
    # Sort for reproducibility, then sample with fixed seed
    matched_uids.sort()
    random.seed(42)
    if len(matched_uids) > OBJAVERSE_SAMPLE_SIZE:
        sampled_uids = random.sample(matched_uids, OBJAVERSE_SAMPLE_SIZE)
    else:
        sampled_uids = matched_uids
    
    # Quick check: if we have >= OBJAVERSE_SAMPLE_SIZE .glb files, just update metadata
    existing_glb = [f for f in os.listdir(objaverse_dir) if f.endswith('.glb')]
    if len(existing_glb) >= OBJAVERSE_SAMPLE_SIZE:
        print(f"Objaverse: {len(existing_glb)} .glb files already exist in {objaverse_dir}")
        print(f"Updating metadata for existing files...")
        
        # Extract metadata for all existing files
        existing_uids = [os.path.splitext(f)[0] for f in existing_glb]
        new_metadata = extract_objaverse_metadata(annotations, existing_uids)
        existing_metadata.update(new_metadata)
        save_metadata("objaverse", existing_metadata)
        print(f"Skipping download (target: {OBJAVERSE_SAMPLE_SIZE})\n")
        return
    
    # Filter out already downloaded UIDs
    uids_to_download = [uid for uid in sampled_uids if uid not in downloaded_uids]
    skipped_count = len(sampled_uids) - len(uids_to_download)
    
    if skipped_count > 0:
        print(f"Skipping {skipped_count} already downloaded meshes.")
    
    if not uids_to_download:
        # Still update metadata for existing files
        new_metadata = extract_objaverse_metadata(annotations, sampled_uids)
        existing_metadata.update(new_metadata)
        save_metadata("objaverse", existing_metadata)
        print(f"All {len(sampled_uids)} Objaverse meshes already downloaded to {objaverse_dir}\n")
        return
        
    print(f"Downloading {len(uids_to_download)} Objaverse meshes...")
    objaverse_objects = objaverse.load_objects(uids=uids_to_download)
    
    # Copy downloaded files, naming by UID for consistent tracking
    copied_count = 0
    for uid, source_path in objaverse_objects.items():
        if source_path and os.path.exists(source_path):
            ext = os.path.splitext(source_path)[1]
            dest_filename = f"{uid}{ext}"
            dest_path = os.path.join(objaverse_dir, dest_filename)
            
            if not os.path.exists(dest_path):
                shutil.copy2(source_path, dest_path)
                manifest.setdefault("objaverse", {})[uid] = dest_filename
                copied_count += 1
    
    save_manifest(manifest)
    
    # Extract and save metadata for all sampled UIDs
    print("  Extracting Objaverse metadata...")
    new_metadata = extract_objaverse_metadata(annotations, sampled_uids)
    existing_metadata.update(new_metadata)
    save_metadata("objaverse", existing_metadata)
    
    print(f"Objaverse download complete. {copied_count} new files saved to {objaverse_dir}\n")

# ==========================================
# 2. Download HSSD (Habitat Synthetic Scenes Dataset)
# ==========================================
def extract_hssd_metadata_from_filename(filename):
    """
    Extract metadata from HSSD filename.
    HSSD files use various naming conventions:
    - Hash-based: "56729469c301c24738e425e052d52fa17a98099a.glb"
    - Semantic: "desk0012.glb", "Dresser0018_drawer04.glb", "Kitchen0008_door07.glb"
    """
    import re
    
    base_name = os.path.splitext(filename)[0]
    
    # Remove common suffixes like "_receptacle_mesh", ".collider"
    clean_name = re.sub(r'(_receptacle_mesh|\.collider|_collision)$', '', base_name)
    
    # Check if it's a hash (40 hex characters = SHA-1)
    if re.match(r'^[a-f0-9]{40}$', clean_name, re.IGNORECASE):
        return {
            "id": base_name,
            "name": base_name,
            "description": "HSSD asset (hash-identified)",
            "category": "unknown",
            "is_hash_named": True,
            "source": "hssd"
        }
    
    # Try to extract category from semantic name
    # Pattern: CategoryName0012 or CategoryName0012_part
    match = re.match(r'^([A-Za-z]+)(\d+)(?:_(.+))?$', clean_name)
    if match:
        category = match.group(1)
        instance_num = match.group(2)
        part = match.group(3)
        
        # Create description
        if part:
            description = f"{category} #{instance_num}, part: {part}"
            name = f"{category} {instance_num} - {part}"
        else:
            description = f"{category} #{instance_num}"
            name = f"{category} {instance_num}"
        
        return {
            "id": base_name,
            "name": name,
            "description": description,
            "category": category.lower(),
            "instance_number": instance_num,
            "part": part,
            "is_hash_named": False,
            "source": "hssd"
        }
    
    # Fallback: use the filename as-is
    return {
        "id": base_name,
        "name": clean_name.replace('_', ' ').replace('-', ' '),
        "description": f"HSSD asset: {clean_name}",
        "category": "unknown",
        "is_hash_named": False,
        "source": "hssd"
    }

def download_hssd():
    """
    Download HSSD from Hugging Face (hssd/hssd-hab).
    Contains high-quality 3D scenes and objects with textures.
    Downloads both main meshes and their collision meshes.
    """
    print("Loading HSSD data from Hugging Face (hssd/hssd-hab)...")
    
    hssd_dir = os.path.join(DOWNLOAD_DIR, "hssd")
    os.makedirs(hssd_dir, exist_ok=True)
    
    manifest = load_manifest()
    downloaded_ids = set(manifest.get("hssd", {}).keys())
    existing_metadata = load_metadata("hssd")
    
    # Count existing main meshes (not colliders)
    existing_meshes = [f for f in os.listdir(hssd_dir) if f.endswith('.glb') and '.collider' not in f]
    
    # Check if we need to download more
    if len(existing_meshes) >= HSSD_SAMPLE_SIZE:
        print(f"HSSD: {len(existing_meshes)} mesh files already exist in {hssd_dir}")
        print(f"Target reached ({HSSD_SAMPLE_SIZE}). Skipping download.\n")
        return
    
    try:
        from huggingface_hub import HfApi, hf_hub_download
        
        api = HfApi()
        print("Listing files in hssd/hssd-hab...")
        files = list(api.list_repo_files("hssd/hssd-hab", repo_type="dataset"))
        
        # Find main .glb files (excluding collision meshes)
        main_glb_files = [f for f in files if f.endswith('.glb') and '.collider' not in f]
        # Find collision meshes
        collider_files = [f for f in files if f.endswith('.collider.glb')]
        
        print(f"Found {len(main_glb_files)} main .glb files")
        print(f"Found {len(collider_files)} collision meshes")
        
        # Create a mapping of asset ID to collider path
        collider_map = {}
        for cf in collider_files:
            # Extract asset ID from collider filename (remove .collider.glb)
            base = os.path.basename(cf)
            asset_id = base.replace('.collider.glb', '')
            collider_map[asset_id] = cf
        
        if not main_glb_files:
            print("No .glb files found in HSSD dataset.\n")
            return
        
        # Sample if needed - select random assets up to target
        random.seed(42)
        target_count = HSSD_SAMPLE_SIZE - len(existing_meshes)
        
        # Filter out already downloaded
        available_files = [f for f in main_glb_files 
                         if os.path.splitext(os.path.basename(f))[0] not in downloaded_ids]
        
        if len(available_files) > target_count:
            files_to_download = random.sample(available_files, target_count)
        else:
            files_to_download = available_files
        
        print(f"Will download {len(files_to_download)} new meshes (target: {HSSD_SAMPLE_SIZE})")
        
        copied_count = 0
        collider_count = 0
        
        for i, glb_path in enumerate(files_to_download):
            model_id = os.path.splitext(os.path.basename(glb_path))[0]
            
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i+1}/{len(files_to_download)}")
            
            try:
                # Download main mesh
                local_path = hf_hub_download(
                    repo_id="hssd/hssd-hab",
                    filename=glb_path,
                    repo_type="dataset"
                )
                dest_path = os.path.join(hssd_dir, f"{model_id}.glb")
                shutil.copy2(local_path, dest_path)
                manifest.setdefault("hssd", {})[model_id] = f"{model_id}.glb"
                copied_count += 1
                
                # Download collision mesh if available
                has_collider = False
                if model_id in collider_map:
                    try:
                        collider_local = hf_hub_download(
                            repo_id="hssd/hssd-hab",
                            filename=collider_map[model_id],
                            repo_type="dataset"
                        )
                        collider_dest = os.path.join(hssd_dir, f"{model_id}.collider.glb")
                        shutil.copy2(collider_local, collider_dest)
                        has_collider = True
                        collider_count += 1
                    except Exception as e:
                        pass  # Collider download failed, continue
                
                # Record in metadata
                existing_metadata[model_id] = {
                    "id": model_id,
                    "filename": f"{model_id}.glb",
                    "has_collision_mesh": has_collider,
                    "collision_filename": f"{model_id}.collider.glb" if has_collider else None,
                    "source": "hssd"
                }
                
            except Exception as e:
                print(f"  Error downloading {glb_path}: {e}")
        
        save_manifest(manifest)
        save_metadata("hssd", existing_metadata)
        
        print(f"\nDownloaded {copied_count} HSSD meshes + {collider_count} collision meshes to {hssd_dir}")
        print(f"Total HSSD meshes now: {len(existing_meshes) + copied_count}\n")
        
    except Exception as e:
        print(f"Error loading HSSD: {e}")
        import traceback
        traceback.print_exc()
        print("\n")

# ==========================================
# 3. Download GSO (Google Scanned Objects)
# ==========================================
def download_gso():
    """
    Google Scanned Objects are included in Objaverse.
    This function extracts metadata for GSO files if present.
    """
    print("Loading GSO (Google Scanned Objects)...")
    print("Note: GSO models are included in Objaverse dataset.")
    print("Many of the Objaverse downloads above contain GSO objects.")
    print("For dedicated GSO access: https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research")
    
    gso_dir = os.path.join(DOWNLOAD_DIR, "gso")
    os.makedirs(gso_dir, exist_ok=True)
    
    existing_metadata = load_metadata("gso")
    existing_files = [f for f in os.listdir(gso_dir) if f.endswith(('.glb', '.obj'))]
    
    if existing_files:
        print(f"Found {len(existing_files)} existing GSO files, extracting metadata...")
        for f in existing_files:
            model_id = os.path.splitext(f)[0]
            if model_id not in existing_metadata:
                # GSO filenames are typically descriptive
                clean_name = model_id.replace('_', ' ').replace('-', ' ')
                existing_metadata[model_id] = {
                    "id": model_id,
                    "name": clean_name,
                    "description": f"Google Scanned Object: {clean_name}",
                    "category": "scanned_object",
                    "source": "gso"
                }
        save_metadata("gso", existing_metadata)
    
    print("")

# ==========================================
# 4. Download ABO (Amazon Berkeley Objects)
# ==========================================
def download_abo_metadata():
    """
    Download and parse ABO metadata (product listings with names/descriptions).
    Returns a dict mapping ASIN to product metadata.
    """
    import tarfile
    
    # ABO listings archive URL (contains product metadata)
    listings_url = "https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-listings.tar"
    listings_tar_path = os.path.join(DOWNLOAD_DIR, "abo-listings.tar")
    
    abo_metadata = {}
    
    # Download listings if not cached
    if not os.path.exists(listings_tar_path):
        print("  Downloading ABO product listings metadata (~200MB)...")
        try:
            import urllib.request
            def progress_hook(block_num, block_size, total_size):
                downloaded = block_num * block_size
                if total_size > 0:
                    percent = downloaded * 100 / total_size
                    mb_downloaded = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    print(f"\r    {mb_downloaded:.1f}/{mb_total:.1f} MB ({percent:.1f}%)", end="", flush=True)
            
            urllib.request.urlretrieve(listings_url, listings_tar_path, progress_hook)
            print("\n  Listings download complete.")
        except Exception as e:
            print(f"  Could not download ABO listings: {e}")
            return {}
    else:
        print(f"  Using cached listings: {listings_tar_path}")
    
    # Parse the listings tar to extract metadata
    print("  Parsing ABO product listings...")
    try:
        with tarfile.open(listings_tar_path, 'r') as tar:
            members = tar.getmembers()
            
            # Look for JSON files containing listings data
            json_members = [m for m in members if m.name.endswith('.json') or m.name.endswith('.json.gz')]
            csv_members = [m for m in members if m.name.endswith('.csv') or m.name.endswith('.csv.gz')]
            
            print(f"  Found {len(json_members)} JSON files, {len(csv_members)} CSV files in listings")
            
            # Process JSON files (typically contain item_id -> metadata mapping)
            for member in json_members:
                try:
                    with tar.extractfile(member) as f:
                        if f:
                            if member.name.endswith('.gz'):
                                content = gzip.decompress(f.read()).decode('utf-8')
                            else:
                                content = f.read().decode('utf-8')
                            
                            # Try to parse as JSON lines or JSON
                            try:
                                # Try JSON lines format first
                                for line in content.strip().split('\n'):
                                    if line.strip():
                                        item = json.loads(line)
                                        # ABO uses 'item_id' as the ASIN
                                        if 'item_id' in item:
                                            asin = item['item_id']
                                            abo_metadata[asin] = {
                                                "id": asin,
                                                "name": item.get('item_name', [{}])[0].get('value', '') if isinstance(item.get('item_name'), list) else item.get('item_name', ''),
                                                "description": item.get('product_description', [{}])[0].get('value', '') if isinstance(item.get('product_description'), list) else item.get('product_description', ''),
                                                "brand": item.get('brand', [{}])[0].get('value', '') if isinstance(item.get('brand'), list) else item.get('brand', ''),
                                                "category": item.get('product_type', [{}])[0].get('value', '') if isinstance(item.get('product_type'), list) else item.get('product_type', ''),
                                                "color": item.get('color', [{}])[0].get('value', '') if isinstance(item.get('color'), list) else item.get('color', ''),
                                                "material": item.get('material', [{}])[0].get('value', '') if isinstance(item.get('material'), list) else item.get('material', ''),
                                                "source": "abo"
                                            }
                            except json.JSONDecodeError:
                                # Try as single JSON object
                                data = json.loads(content)
                                if isinstance(data, dict):
                                    for asin, item in data.items():
                                        abo_metadata[asin] = {
                                            "id": asin,
                                            "name": item.get('item_name', '') or item.get('name', ''),
                                            "description": item.get('product_description', '') or item.get('description', ''),
                                            "brand": item.get('brand', ''),
                                            "category": item.get('product_type', '') or item.get('category', ''),
                                            "source": "abo"
                                        }
                except Exception as e:
                    print(f"    Error parsing {member.name}: {e}")
            
            # Process CSV files as fallback
            for member in csv_members:
                try:
                    with tar.extractfile(member) as f:
                        if f:
                            if member.name.endswith('.gz'):
                                content = gzip.decompress(f.read()).decode('utf-8')
                            else:
                                content = f.read().decode('utf-8')
                            
                            reader = csv.DictReader(content.splitlines())
                            for row in reader:
                                asin = row.get('item_id') or row.get('asin') or row.get('ASIN')
                                if asin and asin not in abo_metadata:
                                    abo_metadata[asin] = {
                                        "id": asin,
                                        "name": row.get('item_name', '') or row.get('title', '') or row.get('name', ''),
                                        "description": row.get('product_description', '') or row.get('description', ''),
                                        "brand": row.get('brand', ''),
                                        "category": row.get('product_type', '') or row.get('category', ''),
                                        "source": "abo"
                                    }
                except Exception as e:
                    print(f"    Error parsing {member.name}: {e}")
        
        print(f"  Extracted metadata for {len(abo_metadata)} ABO products")
        
    except Exception as e:
        print(f"  Error parsing ABO listings: {e}")
    
    return abo_metadata

def download_abo():
    """
    Download Amazon Berkeley Objects from AWS S3.
    Product catalog 3D models with textures in GLB format.
    https://amazon-berkeley-objects.s3.amazonaws.com/index.html
    """
    print("Loading ABO (Amazon Berkeley Objects)...")
    
    abo_dir = os.path.join(DOWNLOAD_DIR, "abo")
    os.makedirs(abo_dir, exist_ok=True)
    
    manifest = load_manifest()
    downloaded_ids = set(manifest.get("abo", {}).keys())
    existing_metadata = load_metadata("abo")
    
    # First, download and parse the product metadata
    print("Fetching ABO product metadata...")
    product_metadata = download_abo_metadata()
    
    existing_meshes = [f for f in os.listdir(abo_dir) if f.endswith(('.glb', '.obj'))]
    if len(existing_meshes) >= OBJAVERSE_SAMPLE_SIZE:
        print(f"ABO: {len(existing_meshes)} mesh files already exist in {abo_dir}")
        print(f"Updating metadata for existing files...")
        
        # Update metadata for existing files
        for f in existing_meshes:
            model_id = os.path.splitext(f)[0]
            if model_id in product_metadata:
                existing_metadata[model_id] = product_metadata[model_id]
            elif model_id not in existing_metadata:
                # Fallback: use ASIN as identifier
                existing_metadata[model_id] = {
                    "id": model_id,
                    "name": f"Amazon Product {model_id}",
                    "description": f"ABO product with ASIN: {model_id}",
                    "category": "unknown",
                    "source": "abo"
                }
        
        save_metadata("abo", existing_metadata)
        print(f"Skipping mesh download (target: {OBJAVERSE_SAMPLE_SIZE})\n")
        return
    
    try:
        import subprocess
        import tarfile
        
        # ABO 3D models archive URL
        s3_url = "s3://amazon-berkeley-objects/archives/abo-3dmodels.tar"
        https_url = "https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-3dmodels.tar"
        tar_path = os.path.join(DOWNLOAD_DIR, "abo-3dmodels.tar")
        
        # Download if not cached
        if not os.path.exists(tar_path):
            # Try AWS CLI first (faster with parallel downloads)
            print(f"Downloading ABO 3D models (~1.5GB) via AWS CLI...")
            try:
                result = subprocess.run(
                    ["aws", "s3", "cp", s3_url, tar_path, "--no-sign-request"],
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    raise Exception(f"AWS CLI failed: {result.stderr}")
                print("  Download complete via AWS CLI.")
            except Exception as e:
                print(f"  AWS CLI failed: {e}")
                print("  Falling back to urllib...")
                
                import urllib.request
                def progress_hook(block_num, block_size, total_size):
                    downloaded = block_num * block_size
                    if total_size > 0:
                        percent = downloaded * 100 / total_size
                        mb_downloaded = downloaded / (1024 * 1024)
                        mb_total = total_size / (1024 * 1024)
                        print(f"\r  {mb_downloaded:.1f}/{mb_total:.1f} MB ({percent:.1f}%)", end="", flush=True)
                
                urllib.request.urlretrieve(https_url, tar_path, progress_hook)
                print("\n  Download complete.")
        else:
            print(f"Using cached archive: {tar_path}")
        
        # Extract GLB files from tar
        print("Extracting GLB files from archive...")
        with tarfile.open(tar_path, 'r') as tar:
            members = tar.getmembers()
            glb_members = [m for m in members if m.name.endswith('.glb')]
            
            print(f"Found {len(glb_members)} .glb files in archive")
            
            # Sample if needed
            random.seed(42)
            if len(glb_members) > OBJAVERSE_SAMPLE_SIZE:
                glb_members = random.sample(glb_members, OBJAVERSE_SAMPLE_SIZE)
            
            copied_count = 0
            skipped_count = 0
            
            for member in glb_members:
                model_id = os.path.splitext(os.path.basename(member.name))[0]
                
                if model_id in downloaded_ids:
                    skipped_count += 1
                    # Still update metadata
                    if model_id in product_metadata:
                        existing_metadata[model_id] = product_metadata[model_id]
                    continue
                
                # Extract to abo directory
                dest_path = os.path.join(abo_dir, f"{model_id}.glb")
                
                try:
                    with tar.extractfile(member) as src:
                        if src:
                            with open(dest_path, 'wb') as dst:
                                dst.write(src.read())
                            manifest.setdefault("abo", {})[model_id] = f"{model_id}.glb"
                            
                            # Add metadata
                            if model_id in product_metadata:
                                existing_metadata[model_id] = product_metadata[model_id]
                            else:
                                existing_metadata[model_id] = {
                                    "id": model_id,
                                    "name": f"Amazon Product {model_id}",
                                    "description": f"ABO product with ASIN: {model_id}",
                                    "category": "unknown",
                                    "source": "abo"
                                }
                            
                            copied_count += 1
                except Exception as e:
                    print(f"  Error extracting {member.name}: {e}")
        
        save_manifest(manifest)
        save_metadata("abo", existing_metadata)
        
        if skipped_count > 0:
            print(f"Skipped {skipped_count} already downloaded meshes.")
        print(f"Extracted {copied_count} ABO .glb meshes to {abo_dir}\n")
        
    except Exception as e:
        print(f"Error loading ABO: {e}")
        import traceback
        traceback.print_exc()
        print("\nManual download: https://amazon-berkeley-objects.s3.amazonaws.com/index.html\n")

# ==========================================
# Execute Script
# ==========================================
if __name__ == "__main__":
    import sys
    
    # Parse command line args for selective download
    args = [a.lower() for a in sys.argv[1:]]
    download_all = len(args) == 0 or 'all' in args
    
    print("Starting dataset acquisition for benchmarking...\n")
    print("=" * 60)
    
    if not download_all:
        print(f"Selective download mode: {', '.join(args)}")
    
    # Initialize manifest from any existing files
    manifest = init_manifest_from_existing()
    existing_objaverse = len(manifest.get("objaverse", {}))
    existing_hssd = len(manifest.get("hssd", {}))
    existing_gso = len(manifest.get("gso", {}))
    existing_abo = len(manifest.get("abo", {}))
    
    total_existing = existing_objaverse + existing_hssd + existing_gso + existing_abo
    if total_existing > 0:
        print(f"Found existing files: {existing_objaverse} Objaverse, {existing_hssd} HSSD, {existing_gso} GSO, {existing_abo} ABO\n")
    
    if download_all or 'objaverse' in args:
        download_objaverse_fraction()
    if download_all or 'hssd' in args:
        download_hssd()
    if download_all or 'gso' in args:
        download_gso()
    if download_all or 'abo' in args:
        download_abo()
    
    print("=" * 60)
    print(f"All downloads routed to {DOWNLOAD_DIR}")
    print(f"Metadata saved to {METADATA_DIR}")
    
    # Print metadata summary
    print("\n" + "=" * 60)
    print("METADATA SUMMARY")
    print("=" * 60)
    
    for dataset in ["objaverse", "hssd", "gso", "abo"]:
        meta = load_metadata(dataset)
        if meta:
            # Count entries with actual names (not just IDs)
            with_names = sum(1 for v in meta.values() if v.get("name") and v.get("name") != v.get("id"))
            with_desc = sum(1 for v in meta.values() if v.get("description"))
            print(f"\n{dataset.upper()}:")
            print(f"  Total entries: {len(meta)}")
            print(f"  With names: {with_names}")
            print(f"  With descriptions: {with_desc}")
            
            # Show sample entry
            if meta:
                sample_id = list(meta.keys())[0]
                sample = meta[sample_id]
                print(f"  Sample entry ({sample_id}):")
                print(f"    Name: {sample.get('name', 'N/A')[:50]}...")
                print(f"    Description: {sample.get('description', 'N/A')[:50]}...")
        else:
            print(f"\n{dataset.upper()}: No metadata found")
