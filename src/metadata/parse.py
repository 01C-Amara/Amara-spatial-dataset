"""
Parse ABO and HSSD metadata files and update the metadata JSON files.
"""

import tarfile
import json
import gzip
import csv
import os

DOWNLOAD_DIR = "./dataset_benchmarks"
METADATA_DIR = os.path.join(DOWNLOAD_DIR, "metadata")

def parse_abo_listings():
    """Parse ABO listings tar and extract product metadata."""
    tar_path = os.path.join(DOWNLOAD_DIR, "abo-listings.tar")
    
    if not os.path.exists(tar_path):
        print("ABO listings tar not found")
        return {}
    
    print("Parsing ABO product listings...")
    abo_metadata = {}
    
    with tarfile.open(tar_path, 'r') as tar:
        members = tar.getmembers()
        json_files = [m for m in members if m.name.endswith('.json') or m.name.endswith('.json.gz')]
        
        print(f"  Found {len(json_files)} JSON files in tar")
        
        for member in json_files:
            try:
                with tar.extractfile(member) as f:
                    if member.name.endswith('.gz'):
                        content = gzip.decompress(f.read()).decode('utf-8')
                    else:
                        content = f.read().decode('utf-8')
                    
                    # Parse JSON lines
                    for line in content.strip().split('\n'):
                        if not line.strip():
                            continue
                        try:
                            item = json.loads(line)
                            asin = item.get('item_id')
                            if not asin:
                                continue
                            
                            # Extract values from multilingual fields
                            def get_value(field):
                                if isinstance(field, list) and field:
                                    if isinstance(field[0], dict):
                                        return field[0].get('value', '')
                                    return str(field[0])
                                return str(field) if field else ''
                            
                            abo_metadata[asin] = {
                                'id': asin,
                                'name': get_value(item.get('item_name', '')),
                                'description': get_value(item.get('product_description', '')),
                                'brand': get_value(item.get('brand', '')),
                                'category': get_value(item.get('product_type', '')),
                                'color': get_value(item.get('color', '')),
                                'material': get_value(item.get('material', '')),
                                'bullet_points': [get_value(bp) for bp in item.get('bullet_point', [])[:5]],
                                'source': 'abo'
                            }
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                print(f"    Error reading {member.name}: {e}")
    
    print(f"  Extracted metadata for {len(abo_metadata)} products")
    return abo_metadata


def parse_hssd_metadata():
    """Parse HSSD metadata files."""
    hssd_source_dir = os.path.join(METADATA_DIR, "hssd_source")
    
    if not os.path.exists(hssd_source_dir):
        print("HSSD source metadata not found")
        return {}
    
    print("Parsing HSSD metadata...")
    hssd_metadata = {}
    
    # Parse objects.json for names
    objects_file = os.path.join(hssd_source_dir, "objects.json")
    if os.path.exists(objects_file):
        print("  Loading objects.json...")
        with open(objects_file, 'r') as f:
            objects = json.load(f)
        
        for obj_id, obj_data in objects.items():
            hssd_metadata[obj_id] = {
                'id': obj_id,
                'name': obj_data.get('name', ''),
                'type': obj_data.get('type', ''),
                'tags': obj_data.get('tags', []),
                'source': 'hssd'
            }
        print(f"    Loaded {len(hssd_metadata)} objects with names")
    
    # Parse semantics CSV for categories
    semantics_file = os.path.join(hssd_source_dir, "hssd_obj_semantics_condensed.csv")
    if os.path.exists(semantics_file):
        print("  Loading semantics CSV...")
        matched = 0
        with open(semantics_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            headers = next(reader)
            
            # Find column indices
            hash_col = 0  # First column is Object Hash
            
            for row in reader:
                if len(row) < 5:
                    continue
                
                obj_hash = row[0].strip()
                is_articulated = row[1].strip() if len(row) > 1 else ''
                is_pickable = row[2].strip() if len(row) > 2 else ''
                category_condensed = row[3].strip() if len(row) > 3 else ''
                category_primary = row[4].strip() if len(row) > 4 else ''
                
                if obj_hash in hssd_metadata:
                    hssd_metadata[obj_hash]['category'] = category_condensed or category_primary
                    hssd_metadata[obj_hash]['category_primary'] = category_primary
                    hssd_metadata[obj_hash]['is_articulated'] = is_articulated == 'Yes'
                    hssd_metadata[obj_hash]['is_pickable'] = is_pickable == 'Yes'
                    matched += 1
                elif obj_hash:
                    # Object not in objects.json but has semantics
                    hssd_metadata[obj_hash] = {
                        'id': obj_hash,
                        'name': '',
                        'category': category_condensed or category_primary,
                        'category_primary': category_primary,
                        'is_articulated': is_articulated == 'Yes',
                        'is_pickable': is_pickable == 'Yes',
                        'source': 'hssd'
                    }
        
        print(f"    Added semantic categories to {matched} objects")
    
    return hssd_metadata


def update_metadata_files():
    """Update the metadata JSON files with parsed data."""
    
    # Parse ABO
    abo_data = parse_abo_listings()
    
    # Update ABO metadata file
    abo_file = os.path.join(METADATA_DIR, "abo_metadata.json")
    if os.path.exists(abo_file):
        with open(abo_file, 'r') as f:
            existing = json.load(f)
    else:
        existing = {}
    
    # Get list of downloaded ABO files
    abo_dir = os.path.join(DOWNLOAD_DIR, "abo")
    if os.path.exists(abo_dir):
        downloaded_asins = set(os.path.splitext(f)[0] for f in os.listdir(abo_dir) if f.endswith('.glb'))
        
        matched = 0
        for asin in downloaded_asins:
            if asin in abo_data:
                existing[asin] = abo_data[asin]
                existing[asin]['filename'] = f"{asin}.glb"
                matched += 1
            elif asin not in existing:
                existing[asin] = {
                    'id': asin,
                    'filename': f'{asin}.glb',
                    'name': f'Amazon Product {asin}',
                    'description': '',
                    'source': 'abo'
                }
        
        print(f"\nABO: Matched {matched}/{len(downloaded_asins)} downloaded files with product listings")
    
    with open(abo_file, 'w', encoding='utf-8') as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    print(f"  Saved to {abo_file}")
    
    # Parse HSSD
    hssd_data = parse_hssd_metadata()
    
    # Update HSSD metadata file
    hssd_file = os.path.join(METADATA_DIR, "hssd_metadata.json")
    if os.path.exists(hssd_file):
        with open(hssd_file, 'r') as f:
            existing_hssd = json.load(f)
    else:
        existing_hssd = {}
    
    # Get list of downloaded HSSD files
    hssd_dir = os.path.join(DOWNLOAD_DIR, "hssd")
    if os.path.exists(hssd_dir):
        downloaded_hashes = set(os.path.splitext(f)[0] for f in os.listdir(hssd_dir) 
                               if f.endswith('.glb') and '.collider' not in f)
        
        matched = 0
        for hash_id in downloaded_hashes:
            if hash_id in hssd_data:
                existing_hssd[hash_id] = hssd_data[hash_id]
                existing_hssd[hash_id]['filename'] = f"{hash_id}.glb"
                if hssd_data[hash_id].get('name'):
                    matched += 1
            elif hash_id not in existing_hssd:
                existing_hssd[hash_id] = {
                    'id': hash_id,
                    'filename': f'{hash_id}.glb',
                    'name': '',
                    'source': 'hssd'
                }
        
        print(f"\nHSSD: Matched {matched}/{len(downloaded_hashes)} downloaded files with object names")
    
    with open(hssd_file, 'w', encoding='utf-8') as f:
        json.dump(existing_hssd, f, indent=2, ensure_ascii=False)
    print(f"  Saved to {hssd_file}")
    
    # Show summary
    print("\n" + "=" * 60)
    print("METADATA UPDATE COMPLETE")
    print("=" * 60)
    
    # Count quality
    with open(abo_file, 'r', encoding='utf-8') as f:
        abo = json.load(f)
    abo_with_names = sum(1 for v in abo.values() 
                        if v.get('name') and not v['name'].startswith('Amazon Product'))
    
    with open(hssd_file, 'r', encoding='utf-8') as f:
        hssd = json.load(f)
    hssd_with_names = sum(1 for v in hssd.values() if v.get('name'))
    hssd_with_categories = sum(1 for v in hssd.values() if v.get('category'))
    
    print(f"\nABO:")
    print(f"  Total: {len(abo)}")
    print(f"  With product names: {abo_with_names} ({abo_with_names/len(abo)*100:.1f}%)")
    
    # Show sample ABO entries
    print("\n  Sample ABO entries with names:")
    samples = [v for v in abo.values() if v.get('name') and not v['name'].startswith('Amazon Product')][:5]
    for s in samples:
        print(f"    - {s.get('name', 'N/A')[:60]}")
        if s.get('category'):
            print(f"      Category: {s.get('category')}")
    
    print(f"\nHSSD:")
    print(f"  Total: {len(hssd)}")
    print(f"  With object names: {hssd_with_names} ({hssd_with_names/len(hssd)*100:.1f}%)")
    print(f"  With categories: {hssd_with_categories} ({hssd_with_categories/len(hssd)*100:.1f}%)")
    
    # Show sample HSSD entries
    print("\n  Sample HSSD entries with names:")
    samples = [v for v in hssd.values() if v.get('name')][:5]
    for s in samples:
        print(f"    - {s.get('name', 'N/A')[:60]}")
        if s.get('category'):
            print(f"      Category: {s.get('category')}")


if __name__ == "__main__":
    update_metadata_files()
