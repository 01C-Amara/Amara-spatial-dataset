import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sns.set_theme(style="ticks", rc={"axes.edgecolor": ".15", "xtick.bottom": True, "ytick.left": True})

results_dir = 'C:/Users/sadeg/Dataset_analysis/results'

names_map = {
    'amara_spatial_10k': 'AmaraSpatial-10K',
    'objaverse': 'Objaverse',
}

# Per-asset interval matching (same as calc_stats_final_v4.py)
specific_intervals = {
    "mug": (0.08, 0.12), "cup": (0.05, 0.15), "bowl": (0.05, 0.15), "plate": (0.01, 0.05),
    "teapot": (0.1, 0.3), "pitcher": (0.15, 0.3),
    "television": (0.4, 0.9), "monitor": (0.3, 0.6), "laptop": (0.01, 0.3),
    "smartphone": (0.12, 0.2), "phone": (0.1, 0.25), "camera": (0.05, 0.15),
    "dining chair": (0.8, 1.0), "armchair": (0.8, 1.1), "sofa": (0.7, 1.0),
    "couch": (0.7, 1.0), "stool": (0.6, 1.1), "chair": (0.7, 1.1),
    "coffee table": (0.4, 0.6), "dining table": (0.7, 0.8), "desk": (0.7, 0.85), "table": (0.4, 0.9),
    "wardrobe": (1.8, 2.4), "bookcase": (1.5, 2.4), "bookshelf": (1.2, 2.4),
    "cabinet": (0.8, 2.2), "shelf": (0.5, 2.0),
    "suv": (1.6, 2.0), "car": (1.3, 1.8), "truck": (1.8, 3.5), "bus": (2.5, 3.5),
    "vehicle": (1.0, 3.5), "aircraft": (2.0, 15.0),
    "cat": (0.2, 0.4), "dog": (0.3, 0.8), "horse": (1.5, 2.0), "elephant": (2.5, 3.5), "animal": (0.2, 3.0),
    "tree": (2.0, 20.0), "plant": (0.2, 2.0), "flower": (0.1, 0.5),
    "skyscraper": (50.0, 500.0), "tower": (10.0, 300.0), "castle": (10.0, 50.0),
    "monument": (2.0, 50.0), "building": (3.0, 100.0), "house": (3.0, 15.0),
}

groups = {
    "Architecture": ["skyscraper", "tower", "castle", "monument", "building", "house"],
    "Vehicle": ["suv", "car", "truck", "bus", "vehicle", "aircraft"],
    "Animal": ["cat", "dog", "horse", "elephant", "animal"],
    "Storage": ["wardrobe", "bookcase", "bookshelf", "cabinet", "shelf"],
    "Seating": ["dining chair", "armchair", "sofa", "couch", "stool", "chair"],
    "Table": ["coffee table", "dining table", "desk", "table"],
    "Electronics": ["television", "monitor", "laptop", "smartphone", "phone", "camera"],
    "Tableware": ["mug", "cup", "bowl", "plate", "teapot", "pitcher"],
    "Nature": ["tree", "plant", "flower"],
}

def get_asset_group(details):
    tags = details.get("tags", []) or []
    cats = details.get("categories", []) or []
    wordnet = details.get("wordnet_synset", "") or ""
    aname = details.get("asset_name", "") or ""
    bdesc = details.get("brief_description", "") or ""
    desc = details.get("asset_description", "") or ""
    full_str = " ".join([str(t).lower() for t in tags] + [str(c).lower() for c in cats] +
                        [str(wordnet).lower(), str(aname).lower(), str(bdesc).lower(), str(desc).lower()])
    for key in sorted(specific_intervals.keys(), key=len, reverse=True):
        if key in full_str:
            for g, items in groups.items():
                if key in items:
                    return g, key
    return None, None

# Collect heights per group per dataset
group_heights = {g: {"AmaraSpatial-10K": [], "Objaverse": []} for g in groups.keys()}

for fname in ['amara_spatial_10k_metrics.json', 'objaverse_metrics.json']:
    dsname_key = fname.replace('_metrics.json', '')
    dsname = names_map.get(dsname_key)
    if not dsname: continue
    path = os.path.join(results_dir, fname)
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for val in data.values():
        details = val.get("details", {})
        aabb = val.get("metrics", {}).get("aabb", [0,0,0])
        height = aabb[2] if len(aabb) > 2 and aabb[2] > 0 else (aabb[1] if len(aabb) > 1 else 0)
        if height <= 0: continue
        grp, _ = get_asset_group(details)
        if grp:
            group_heights[grp][dsname].append(height)

# ── PLOT ─────────────────────────────────────────────────────────────────────
category_labels = list(groups.keys())
n_cats = len(category_labels)

amara_color = '#E7D99F'
obj_color   = '#1E88E5'

fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

positions_amara = np.arange(n_cats) * 3        # 0, 3, 6, ...
positions_obj   = np.arange(n_cats) * 3 + 1.1  # 1.1, 4.1, 7.1, ...

def make_box_data(grp, ds):
    vals = group_heights[grp][ds]
    return np.clip(vals, 1e-4, 1e4) if vals else [np.nan]

bp_amara = ax.boxplot(
    [make_box_data(g, "AmaraSpatial-10K") for g in category_labels],
    positions=positions_amara, widths=0.9, patch_artist=True, showfliers=True,
    flierprops=dict(marker='o', markersize=2, linestyle='none', alpha=0.3, markerfacecolor=amara_color, markeredgecolor=amara_color),
    medianprops=dict(color='#8B6914', linewidth=2.5),
    boxprops=dict(facecolor=amara_color, linewidth=1.2, edgecolor='gray'),
    whiskerprops=dict(linewidth=1.2, color='gray'),
    capprops=dict(linewidth=1.5, color='gray'),
)

bp_obj = ax.boxplot(
    [make_box_data(g, "Objaverse") for g in category_labels],
    positions=positions_obj, widths=0.9, patch_artist=True, showfliers=True,
    flierprops=dict(marker='o', markersize=2, linestyle='none', alpha=0.3, markerfacecolor=obj_color, markeredgecolor=obj_color),
    medianprops=dict(color='#0d3d72', linewidth=2.5),
    boxprops=dict(facecolor=obj_color, linewidth=1.2, edgecolor='gray', alpha=0.85),
    whiskerprops=dict(linewidth=1.2, color='gray'),
    capprops=dict(linewidth=1.5, color='gray'),
)

# Y-axis log scale for readability  
ax.set_yscale('log')
ax.set_ylabel('Bounding Box Height (m, log scale)', fontsize=16, labelpad=10)
ax.set_xlabel('Object Category', fontsize=16, labelpad=10)
ax.set_title('Intra-Category Scale Distribution: AmaraSpatial-10K vs. Objaverse', fontsize=18, pad=15, fontweight='bold')

tick_positions = (positions_amara + positions_obj) / 2
ax.set_xticks(tick_positions)
ax.set_xticklabels(category_labels, fontsize=13, rotation=20, ha='right')
ax.tick_params(axis='y', labelsize=12)

legend_patches = [
    mpatches.Patch(facecolor=amara_color, edgecolor='gray', label='AmaraSpatial-10K'),
    mpatches.Patch(facecolor=obj_color, edgecolor='gray', alpha=0.85, label='Objaverse'),
]
ax.legend(handles=legend_patches, fontsize=14, frameon=True, shadow=True, loc='upper right')

sns.despine()
plt.tight_layout()

out_path = os.path.join(results_dir, 'figure5_scale_boxplot.png')
plt.savefig(out_path, bbox_inches='tight')
print(f"Saved: {out_path}")
