"""
Metadata Extraction Script for 3D Dataset Benchmarks

This script extracts and consolidates metadata for all downloaded 3D assets
from Objaverse, HSSD, GSO, and ABO datasets.

Features:
- Proper null/None handling for missing fields
- Collision mesh tracking for HSSD
- Unified schema across all datasets

Run this after downloading datasets to ensure all metadata is captured.
"""

import os
import json
import re
import gzip
import csv
import tarfile
from pathlib import Path

# ==========================================
# Configuration
# ==========================================
DOWNLOAD_DIR = "./dataset_benchmarks"
METADATA_DIR = os.path.join(DOWNLOAD_DIR, "metadata")
os.makedirs(METADATA_DIR, exist_ok=True)

# ==========================================
# Helper Functions
# ==========================================
def load_metadata(dataset_name):
    """Load existing metadata for a dataset."""
    metadata_file = os.path.join(METADATA_DIR, f"{dataset_name}_metadata.json")
    if os.path.exists(metadata_file):
        with open(metadata_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_metadata(dataset_name, metadata):
    """Save metadata for a dataset."""
    metadata_file = os.path.join(METADATA_DIR, f"{dataset_name}_metadata.json")
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"  Saved {len(metadata)} entries to {metadata_file}")

def normalize_string(value):
    """Normalize a string value - return None if empty/whitespace."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value if value else None
    return str(value) if value else None

def normalize_list(value):
    """Normalize a list value - filter out empty values, return None if empty."""
    if value is None:
        return None
    if isinstance(value, list):
        filtered = [v for v in value if v]
        return filtered if filtered else None
    return None

# ==========================================
# Objaverse Metadata Extraction
# ==========================================
def extract_objaverse_metadata():
    """Extract metadata for all downloaded Objaverse files."""
    print("\n" + "=" * 60)
    print("EXTRACTING OBJAVERSE METADATA")
    print("=" * 60)
    
    objaverse_dir = os.path.join(DOWNLOAD_DIR, "objaverse")
    if not os.path.exists(objaverse_dir):
        print("  Objaverse directory not found")
        return
    
    # Get list of downloaded files
    glb_files = [f for f in os.listdir(objaverse_dir) if f.endswith('.glb')]
    print(f"  Found {len(glb_files)} GLB files")
    
    if not glb_files:
        return
    
    # Load objaverse annotations
    try:
        import objaverse
        print("  Loading Objaverse annotations...")
        annotations = objaverse.load_annotations()
        print(f"  Loaded {len(annotations)} annotations")
    except ImportError:
        print("  ERROR: objaverse package not installed")
        return
    except Exception as e:
        print(f"  ERROR loading annotations: {e}")
        return
    
    # Extract metadata for each file - start fresh for consistency
    existing_metadata = {}
    matched_count = 0
    
    for filename in glb_files:
        uid = os.path.splitext(filename)[0]
        
        if uid in annotations:
            ann = annotations[uid]
            
            # Extract name - use None if empty
            name = normalize_string(ann.get("name"))
            
            # Extract description - use None if empty
            description = normalize_string(ann.get("description"))
            
            # Extract tags - filter out empty, return None if no tags
            tags = normalize_list([tag.get("name", "") for tag in ann.get("tags", [])])
            
            # Extract categories
            categories = normalize_list([cat.get("name", "") for cat in ann.get("categories", [])])
            
            # Extract author
            author = None
            if ann.get("user") and isinstance(ann["user"], dict):
                author = normalize_string(ann["user"].get("username"))
            
            existing_metadata[uid] = {
                "id": uid,
                "filename": filename,
                "name": name,
                "description": description,
                "tags": tags,
                "categories": categories,
                "author": author,
                "license": normalize_string(ann.get("license")),
                "source": "objaverse",
                "source_url": f"https://sketchfab.com/3d-models/{uid}"
            }
            matched_count += 1
        else:
            # No annotation found - use null for missing data
            existing_metadata[uid] = {
                "id": uid,
                "filename": filename,
                "name": None,
                "description": None,
                "tags": None,
                "categories": None,
                "author": None,
                "license": None,
                "source": "objaverse",
                "source_url": None
            }
    
    save_metadata("objaverse", existing_metadata)
    print(f"  Extracted metadata for {matched_count} files with annotations")

# ==========================================
# HSSD Metadata Extraction
# ==========================================
def extract_hssd_metadata():
    """Extract metadata for all downloaded HSSD files with collision mesh tracking."""
    print("\n" + "=" * 60)
    print("EXTRACTING HSSD METADATA")
    print("=" * 60)
    
    hssd_dir = os.path.join(DOWNLOAD_DIR, "hssd")
    if not os.path.exists(hssd_dir):
        print("  HSSD directory not found")
        return
    
    # Get list of all files
    all_files = os.listdir(hssd_dir)
    main_meshes = [f for f in all_files if f.endswith('.glb') and '.collider' not in f]
    collider_set = set(f.replace('.collider.glb', '') for f in all_files if '.collider.glb' in f)
    
    print(f"  Found {len(main_meshes)} main mesh files")
    print(f"  Found {len(collider_set)} collision meshes")
    
    if not main_meshes:
        return
    
    # Load source metadata files
    hssd_source_dir = os.path.join(METADATA_DIR, "hssd_source")
    
    # Load objects.json for names
    objects_data = {}
    objects_file = os.path.join(hssd_source_dir, "objects.json")
    if os.path.exists(objects_file):
        print("  Loading objects.json...")
        with open(objects_file, 'r', encoding='utf-8') as f:
            objects_data = json.load(f)
        print(f"    Loaded {len(objects_data)} objects")
    
    # Load semantics CSV for categories
    semantics_data = {}
    semantics_file = os.path.join(hssd_source_dir, "hssd_obj_semantics_condensed.csv")
    if os.path.exists(semantics_file):
        print("  Loading semantics CSV...")
        with open(semantics_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            headers = next(reader)
            for row in reader:
                if len(row) >= 5:
                    obj_hash = row[0].strip()
                    if obj_hash:
                        semantics_data[obj_hash] = {
                            'is_articulated': row[1].strip().lower() == 'yes' if len(row) > 1 and row[1].strip() else None,
                            'is_pickable': row[2].strip().lower() == 'yes' if len(row) > 2 and row[2].strip() else None,
                            'category_condensed': normalize_string(row[3]) if len(row) > 3 else None,
                            'category_primary': normalize_string(row[4]) if len(row) > 4 else None
                        }
        print(f"    Loaded {len(semantics_data)} semantic entries")
    
    # Load fpmodels CSV for additional metadata
    fpmodels_data = {}
    fpmodels_file = os.path.join(hssd_source_dir, "fpmodels-with-decomposed.csv")
    if os.path.exists(fpmodels_file):
        print("  Loading fpmodels CSV...")
        with open(fpmodels_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                obj_id = row.get('id', '').strip()
                if obj_id:
                    fpmodels_data[obj_id] = {
                        'fp_name': normalize_string(row.get('name')),
                        'wordnet_synset': normalize_string(row.get('wnsynsetkey')),
                        'main_category': normalize_string(row.get('main_category')),
                        'super_category': normalize_string(row.get('super_category')),
                        'notes': normalize_string(row.get('notes')),
                        'found_in': normalize_string(row.get('foundIn'))
                    }
        print(f"    Loaded {len(fpmodels_data)} fpmodel entries")
    
    # Build metadata for each asset - start fresh for consistency
    existing_metadata = {}
    
    for filename in main_meshes:
        model_id = os.path.splitext(filename)[0]
        
        # Check if collision mesh exists
        has_collider = model_id in collider_set
        
        # Get data from various sources
        obj_info = objects_data.get(model_id, {})
        sem_info = semantics_data.get(model_id, {})
        fp_info = fpmodels_data.get(model_id, {})
        
        # Determine name (priority: objects.json > fpmodels)
        name = normalize_string(obj_info.get('name'))
        if name is None:
            name = fp_info.get('fp_name')
        
        # Determine category
        category = sem_info.get('category_condensed') or sem_info.get('category_primary')
        
        # Build description from notes if available
        description = fp_info.get('notes')
        
        existing_metadata[model_id] = {
            "id": model_id,
            "filename": filename,
            "name": name,
            "description": description,
            "category": category,
            "category_primary": sem_info.get('category_primary'),
            "super_category": fp_info.get('super_category'),
            "wordnet_synset": fp_info.get('wordnet_synset'),
            "type": normalize_string(obj_info.get('type')),
            "is_articulated": sem_info.get('is_articulated'),
            "is_pickable": sem_info.get('is_pickable'),
            "has_collision_mesh": has_collider,
            "collision_filename": f"{model_id}.collider.glb" if has_collider else None,
            "found_in": fp_info.get('found_in'),
            "source": "hssd"
        }
    
    save_metadata("hssd", existing_metadata)
    
    # Summary stats
    with_names = sum(1 for v in existing_metadata.values() if v.get('name'))
    with_categories = sum(1 for v in existing_metadata.values() if v.get('category'))
    with_colliders = sum(1 for v in existing_metadata.values() if v.get('has_collision_mesh'))
    
    print(f"\n  Summary:")
    print(f"    Total assets: {len(existing_metadata)}")
    print(f"    With names: {with_names} ({with_names/len(existing_metadata)*100:.1f}%)")
    print(f"    With categories: {with_categories} ({with_categories/len(existing_metadata)*100:.1f}%)")
    print(f"    With collision meshes: {with_colliders} ({with_colliders/len(existing_metadata)*100:.1f}%)")

# ==========================================
# GSO Metadata Extraction
# ==========================================
def extract_gso_metadata():
    """Extract metadata for all downloaded GSO files.
    
    GSO has a nested folder structure:
    gso/gso-sym/{ObjectName}/meshes/model.glb (or model.obj)
    
    The folder name IS the object name/description.
    """
    print("\n" + "=" * 60)
    print("EXTRACTING GSO METADATA")
    print("=" * 60)
    
    gso_dir = os.path.join(DOWNLOAD_DIR, "gso")
    if not os.path.exists(gso_dir):
        print("  GSO directory not found")
        return
    
    # Check for nested structure (gso-sym folder)
    gso_sym_dir = os.path.join(gso_dir, "gso-sym")
    
    existing_metadata = {}
    
    if os.path.exists(gso_sym_dir):
        # Handle nested folder structure
        object_folders = [f for f in os.listdir(gso_sym_dir) 
                        if os.path.isdir(os.path.join(gso_sym_dir, f))]
        print(f"  Found {len(object_folders)} GSO objects in nested structure")
        
        for obj_name in object_folders:
            mesh_dir = os.path.join(gso_sym_dir, obj_name, "meshes")
            
            # Find the mesh file
            mesh_file = None
            mesh_path = None
            
            if os.path.exists(mesh_dir):
                # Prefer GLB over OBJ
                glb_path = os.path.join(mesh_dir, "model.glb")
                obj_path = os.path.join(mesh_dir, "model.obj")
                
                if os.path.exists(glb_path):
                    mesh_file = "model.glb"
                    mesh_path = glb_path
                elif os.path.exists(obj_path):
                    mesh_file = "model.obj"
                    mesh_path = obj_path
            
            if mesh_file:
                # Folder name is the descriptive name
                clean_name = obj_name.replace('_', ' ')
                
                existing_metadata[obj_name] = {
                    "id": obj_name,
                    "filename": mesh_file,
                    "mesh_path": f"gso-sym/{obj_name}/meshes/{mesh_file}",
                    "name": clean_name,
                    "description": clean_name,  # Use folder name as description too
                    "category": "scanned_object",
                    "source": "gso"
                }
    else:
        # Fallback: check for flat structure (GLB/OBJ in top-level folder)
        mesh_files = [f for f in os.listdir(gso_dir) if f.endswith(('.glb', '.obj'))]
        print(f"  Found {len(mesh_files)} mesh files (flat structure)")
        
        for filename in mesh_files:
            model_id = os.path.splitext(filename)[0]
            clean_name = model_id.replace('_', ' ').replace('-', ' ')
            
            existing_metadata[model_id] = {
                "id": model_id,
                "filename": filename,
                "name": clean_name if clean_name else None,
                "description": clean_name if clean_name else None,
                "category": "scanned_object",
                "source": "gso"
            }
    
    if existing_metadata:
        save_metadata("gso", existing_metadata)
        print(f"  Extracted metadata for {len(existing_metadata)} objects")
    else:
        print("  No GSO meshes found")

# ==========================================
# ABO Metadata Extraction
# ==========================================
def extract_abo_metadata():
    """Extract metadata for all downloaded ABO files."""
    print("\n" + "=" * 60)
    print("EXTRACTING ABO METADATA")
    print("=" * 60)
    
    abo_dir = os.path.join(DOWNLOAD_DIR, "abo")
    if not os.path.exists(abo_dir):
        print("  ABO directory not found")
        return
    
    mesh_files = [f for f in os.listdir(abo_dir) if f.endswith(('.glb', '.obj'))]
    print(f"  Found {len(mesh_files)} mesh files")
    
    if not mesh_files:
        return
    
    # Try to load product metadata from listings tar
    product_metadata = {}
    listings_tar = os.path.join(DOWNLOAD_DIR, "abo-listings.tar")
    
    if os.path.exists(listings_tar):
        print(f"  Parsing product listings from {listings_tar}...")
        try:
            with tarfile.open(listings_tar, 'r') as tar:
                members = tar.getmembers()
                json_members = [m for m in members if m.name.endswith('.json') or m.name.endswith('.json.gz')]
                
                for member in json_members:
                    try:
                        with tar.extractfile(member) as f:
                            if f:
                                if member.name.endswith('.gz'):
                                    content = gzip.decompress(f.read()).decode('utf-8')
                                else:
                                    content = f.read().decode('utf-8')
                                
                                # Parse JSON lines format
                                for line in content.strip().split('\n'):
                                    if line.strip():
                                        try:
                                            item = json.loads(line)
                                            if 'item_id' in item:
                                                asin = item['item_id']
                                                
                                                # Extract nested values using null handling
                                                def get_first_value(field):
                                                    if isinstance(field, list) and field:
                                                        if isinstance(field[0], dict):
                                                            return normalize_string(field[0].get('value'))
                                                        return normalize_string(field[0])
                                                    return normalize_string(field) if field else None
                                                
                                                product_title = get_first_value(item.get('item_name'))
                                                brand = get_first_value(item.get('brand'))
                                                category = get_first_value(item.get('product_type'))
                                                
                                                # Create brief_name from brand + category (or first part of title)
                                                brief_name = None
                                                if brand and category:
                                                    brief_name = f"{brand} {category.replace('_', ' ').title()}"
                                                elif category:
                                                    brief_name = category.replace('_', ' ').title()
                                                elif product_title:
                                                    # Extract first meaningful part of title (before comma or dash)
                                                    brief_name = product_title.split(',')[0].split(' - ')[0].strip()
                                                    if len(brief_name) > 50:
                                                        brief_name = ' '.join(brief_name.split()[:5])
                                                
                                                product_metadata[asin] = {
                                                    'product_title': product_title,  # Full Amazon title (descriptive)
                                                    'brief_name': brief_name,         # Short name for display
                                                    'description': product_title,     # Use title as description (since product_description is usually null)
                                                    'brand': brand,
                                                    'category': category,
                                                    'color': get_first_value(item.get('color')),
                                                    'material': get_first_value(item.get('material'))
                                                }
                                        except json.JSONDecodeError:
                                            continue
                    except Exception as e:
                        pass
            
            print(f"    Extracted metadata for {len(product_metadata)} products")
        except Exception as e:
            print(f"    Warning: Could not read listings tar: {e}")
    else:
        print("  Note: abo-listings.tar not found")
    
    # Start fresh for consistency
    existing_metadata = {}
    matched_count = 0
    
    for filename in mesh_files:
        model_id = os.path.splitext(filename)[0]  # This is the ASIN
        
        if model_id in product_metadata:
            pm = product_metadata[model_id]
            existing_metadata[model_id] = {
                "id": model_id,
                "filename": filename,
                "name": pm.get('brief_name'),           # Short name for display
                "product_title": pm.get('product_title'), # Full Amazon title
                "description": pm.get('description'),    # Full title as description
                "category": pm.get('category'),
                "brand": pm.get('brand'),
                "color": pm.get('color'),
                "material": pm.get('material'),
                "source": "abo"
            }
            matched_count += 1
        else:
            # No product listing found - use null for missing data
            existing_metadata[model_id] = {
                "id": model_id,
                "filename": filename,
                "name": None,
                "product_title": None,
                "description": None,
                "category": None,
                "brand": None,
                "color": None,
                "material": None,
                "source": "abo"
            }
    
    save_metadata("abo", existing_metadata)
    print(f"  Matched {matched_count}/{len(mesh_files)} files with product listings")

# ==========================================
# Create Unified Metadata File
# ==========================================
def create_unified_metadata():
    """Create a single unified metadata file combining all datasets."""
    print("\n" + "=" * 60)
    print("CREATING UNIFIED METADATA FILE")
    print("=" * 60)
    
    unified = {
        "schema_version": "2.0",
        "description": "Unified metadata for 3D dataset benchmarks",
        "null_handling": "null values indicate missing/unavailable data",
        "datasets": {},
        "summary": {}
    }
    
    total_assets = 0
    total_with_names = 0
    total_with_descriptions = 0
    total_with_colliders = 0
    
    for dataset in ["objaverse", "hssd", "gso", "abo"]:
        meta = load_metadata(dataset)
        
        if meta:
            unified["datasets"][dataset] = meta
            
            # Calculate stats - check for None explicitly
            count = len(meta)
            with_names = sum(1 for v in meta.values() if v.get("name") is not None)
            with_descriptions = sum(1 for v in meta.values() if v.get("description") is not None)
            with_colliders = sum(1 for v in meta.values() if v.get("has_collision_mesh") is True)
            
            unified["summary"][dataset] = {
                "total_assets": count,
                "with_names": with_names,
                "with_descriptions": with_descriptions,
                "with_collision_meshes": with_colliders,
                "name_coverage": f"{with_names/count*100:.1f}%" if count > 0 else "0%",
                "description_coverage": f"{with_descriptions/count*100:.1f}%" if count > 0 else "0%"
            }
            
            total_assets += count
            total_with_names += with_names
            total_with_descriptions += with_descriptions
            total_with_colliders += with_colliders
            
            print(f"  {dataset.upper()}: {count} assets, {with_names} with names, {with_descriptions} with descriptions")
    
    unified["summary"]["total"] = {
        "total_assets": total_assets,
        "with_names": total_with_names,
        "with_descriptions": total_with_descriptions,
        "with_collision_meshes": total_with_colliders
    }
    
    # Save unified file
    unified_file = os.path.join(METADATA_DIR, "unified_metadata.json")
    with open(unified_file, 'w', encoding='utf-8') as f:
        json.dump(unified, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved unified metadata to {unified_file}")
    
    # Create lightweight index file with collision mesh info
    index = {}
    for dataset, meta in unified["datasets"].items():
        for asset_id, info in meta.items():
            # Get category - handle both list and string formats
            category = info.get("category")
            if category is None and isinstance(info.get("categories"), list) and info.get("categories"):
                category = info["categories"][0]
            
            index[f"{dataset}/{asset_id}"] = {
                "name": info.get("name"),
                "category": category,
                "has_collision_mesh": info.get("has_collision_mesh"),
                "source": dataset
            }
    
    index_file = os.path.join(METADATA_DIR, "asset_index.json")
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print(f"  Saved asset index to {index_file}")

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    print("=" * 60)
    print("3D DATASET METADATA EXTRACTION")
    print("=" * 60)
    print(f"Download directory: {DOWNLOAD_DIR}")
    print(f"Metadata directory: {METADATA_DIR}")
    print("\nNote: null values indicate missing/unavailable data")
    
    # Extract metadata for each dataset
    extract_objaverse_metadata()
    extract_hssd_metadata()
    extract_gso_metadata()
    extract_abo_metadata()
    
    # Create unified file
    create_unified_metadata()
    
    print("\n" + "=" * 60)
    print("METADATA EXTRACTION COMPLETE")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  - {METADATA_DIR}/objaverse_metadata.json")
    print(f"  - {METADATA_DIR}/hssd_metadata.json")
    print(f"  - {METADATA_DIR}/gso_metadata.json")
    print(f"  - {METADATA_DIR}/abo_metadata.json")
    print(f"  - {METADATA_DIR}/unified_metadata.json")
    print(f"  - {METADATA_DIR}/asset_index.json")
    print("\nGenerated files:")
    print(f"  - {METADATA_DIR}/objaverse_metadata.json")
    print(f"  - {METADATA_DIR}/hssd_metadata.json")
    print(f"  - {METADATA_DIR}/gso_metadata.json")
    print(f"  - {METADATA_DIR}/abo_metadata.json")
    print(f"  - {METADATA_DIR}/unified_metadata.json")
    print(f"  - {METADATA_DIR}/asset_index.json")
