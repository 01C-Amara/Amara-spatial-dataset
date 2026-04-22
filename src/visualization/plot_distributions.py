import json, os, numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

sns.set_theme(style="ticks", rc={"axes.edgecolor": ".15", "xtick.bottom": True, "ytick.left": True})

results_dir = 'C:/Users/sadeg/Dataset_analysis/results'

# Chair-type keywords (inclusive: seating)
seating_keys = ['dining chair', 'armchair', 'sofa', 'couch', 'stool', 'chair']

def is_seating(details):
    tags = details.get('tags', []) or []
    cats = details.get('categories', []) or []
    name = details.get('asset_name', '') or ''
    desc = details.get('brief_description', '') or ''
    full = ' '.join([str(t).lower() for t in tags + cats] +
                    [name.lower(), desc.lower()])
    return any(k in full for k in seating_keys)

def get_heights(fname):
    data = json.load(open(os.path.join(results_dir, fname), encoding='utf-8'))
    heights = []
    for val in data.values():
        if not is_seating(val.get('details', {})):
            continue
        aabb = val.get('metrics', {}).get('aabb', [0, 0, 0])
        h = aabb[2] if len(aabb) > 2 and aabb[2] > 0 else (aabb[1] if len(aabb) > 1 else 0)
        if h > 0:
            heights.append(h)
    return np.array(heights)

amara_h = get_heights('amara_spatial_10k_metrics.json')
obj_h   = get_heights('objaverse_metrics.json')

print(f"Amara seating N={len(amara_h)}  median={np.median(amara_h):.2f}m  mean={np.mean(amara_h):.2f}m")
print(f"Objaverse seating N={len(obj_h)}  median={np.median(obj_h):.2f}m  mean={np.mean(obj_h):.2f}m")
print(f"Objaverse: min={obj_h.min():.3f}m  max={obj_h.max():.1f}m")
print(f"Amara:     min={amara_h.min():.3f}m  max={amara_h.max():.1f}m")

# ── PLOT ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=300)

amara_color = '#E7D99F'
obj_color   = '#1E88E5'
plausible_l, plausible_u = 0.6, 1.1  # seating interval

# ----- LEFT: Objaverse -----
ax = axes[0]
# Clip extreme for visibility; log-scale x
obj_clipped = obj_h[(obj_h >= 0.01) & (obj_h <= 200)]
bins = np.logspace(np.log10(0.01), np.log10(200), 60)
ax.hist(obj_clipped, bins=bins, color=obj_color, edgecolor='gray', linewidth=0.4, alpha=0.9)
ax.set_xscale('log')
ax.axvspan(plausible_l, plausible_u, alpha=0.18, color='green', zorder=0)
ax.axvline(plausible_l, color='green', linestyle='--', linewidth=1.6, alpha=0.8)
ax.axvline(plausible_u, color='green', linestyle='--', linewidth=1.6, alpha=0.8)
ax.set_title('Objaverse — Seating Category', fontsize=15, fontweight='bold', pad=10)
ax.set_xlabel('Bounding Box Height (m, log scale)', fontsize=13, labelpad=8)
ax.set_ylabel('Number of Assets', fontsize=13, labelpad=8)
ax.tick_params(labelsize=11)
pct_plausible = np.mean((obj_h >= plausible_l) & (obj_h <= plausible_u)) * 100
ax.text(0.97, 0.96, f'$N={len(obj_h)}$\nPlausible: {pct_plausible:.1f}%',
        ha='right', va='top', transform=ax.transAxes, fontsize=11,
        bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.4'))
ax.text(0.015, 0.87, 'Plausible\nrange', ha='left', va='top',
        transform=ax.transAxes, fontsize=9.5, color='green')

# ----- RIGHT: AmaraSpatial-10K -----
ax = axes[1]
amara_clip = amara_h[(amara_h >= 0.01) & (amara_h <= 200)]
bins_amara = np.logspace(np.log10(0.01), np.log10(200), 60)
ax.hist(amara_clip, bins=bins_amara, color=amara_color, edgecolor='gray', linewidth=0.4, alpha=1.0)
ax.set_xscale('log')
ax.axvspan(plausible_l, plausible_u, alpha=0.25, color='green', zorder=0)
ax.axvline(plausible_l, color='green', linestyle='--', linewidth=1.6, alpha=0.8)
ax.axvline(plausible_u, color='green', linestyle='--', linewidth=1.6, alpha=0.8)
ax.set_title('AmaraSpatial-10K — Seating Category', fontsize=15, fontweight='bold', pad=10)
ax.set_xlabel('Bounding Box Height (m, log scale)', fontsize=13, labelpad=8)
ax.set_ylabel('Number of Assets', fontsize=13, labelpad=8)
ax.tick_params(labelsize=11)
pct_plausible_am = np.mean((amara_h >= plausible_l) & (amara_h <= plausible_u)) * 100
ax.text(0.97, 0.96, f'$N={len(amara_h)}$\nPlausible: {pct_plausible_am:.1f}%',
        ha='right', va='top', transform=ax.transAxes, fontsize=11,
        bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.4'))
ax.text(0.015, 0.87, 'Plausible\nrange', ha='left', va='top',
        transform=ax.transAxes, fontsize=9.5, color='green')

plt.suptitle('Scale Distribution Comparison: Seating Category',
             fontsize=17, fontweight='bold', y=1.02)
sns.despine()
plt.tight_layout()

out = 'C:/Users/sadeg/Dataset_analysis/results/figure3_scale_distribution.png'
plt.savefig(out, bbox_inches='tight')
print(f"Saved: {out}")
