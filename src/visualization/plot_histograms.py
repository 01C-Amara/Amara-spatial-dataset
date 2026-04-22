import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set_theme(style="ticks", rc={"axes.edgecolor": ".15", "xtick.bottom": True, "ytick.left": True})

results_dir = 'C:/Users/sadeg/Dataset_analysis/results'
files = [f for f in os.listdir(results_dir) if f.endswith('.json')]

names_map = {
    'amara_spatial_10k': 'AmaraSpatial-10K',
    'objaverse': 'Objaverse',
    'hssd': 'HSSD',
    'abo': 'ABO'
}

colors = {
    'AmaraSpatial-10K': '#E7D99F', # heavenly gold
    'Objaverse': '#1E88E5',        # standard blue
    'HSSD': '#004D40',             # deep green
    'ABO': '#D81B60'               # pinkish red
}

# The order datasets are drawn in the stack (bottom to top in legend)
stack_order = ['AmaraSpatial-10K', 'Objaverse', 'HSSD', 'ABO']

all_data = []

for f in files:
    key = f.replace('_metrics.json', '')
    if key not in names_map: continue
    dataset_name = names_map[key]
    
    path = os.path.join(results_dir, f)
    with open(path, 'r', encoding='utf-8') as file:
        ds_data = json.load(file)
        
    for val in ds_data.values():
        metrics = val.get("metrics", {})
        f_count = metrics.get("decimation_faces", 0)
        if f_count == 0:
            f_count = metrics.get("vertices", 0)
        
        if f_count > 0:
            all_data.append({'Dataset': dataset_name, 'Triangles': f_count})

df = pd.DataFrame(all_data)

plt.figure(figsize=(12, 7), dpi=300)

sns.histplot(
    data=df, 
    x='Triangles', 
    hue='Dataset', 
    hue_order=stack_order,
    palette=colors, 
    log_scale=True, 
    element='bars', 
    multiple='stack', 
    bins=140,
    alpha=1.0,
    edgecolor="lightgray",
    linewidth=0.4
)

plt.axvline(x=50000, color='#B71C1C', linestyle='--', linewidth=3, alpha=1.0)

max_y = plt.gca().get_ylim()[1]
plt.text(50000, max_y * 0.95, ' 50K Target ', rotation=0, va='center', ha='center', 
         fontsize=16, fontweight='heavy', color='#B71C1C',
         bbox=dict(facecolor='white', alpha=0.95, edgecolor='#B71C1C', boxstyle='round,pad=0.4', linewidth=1.5))

plt.title('Triangle Count per Object (Stacked Distribution)', fontsize=22, pad=20, fontweight='bold')
plt.xlabel('Number of Triangles (Logarithmic Binning)', fontsize=18, labelpad=12, fontweight='500')
plt.ylabel('Total Object Count', fontsize=18, labelpad=12, fontweight='500')
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

from matplotlib.ticker import LogLocator
plt.gca().xaxis.set_major_locator(LogLocator(base=10.0, numticks=10))

sns.move_legend(plt.gca(), "upper left", title=None, fontsize=16, frameon=True, shadow=True, borderpad=1)

sns.despine()

plt.tight_layout()

out_path = os.path.join(results_dir, 'triangle_count_histogram_stacked_purified.png')
plt.savefig(out_path, bbox_inches='tight')
print(f'Histogram saved successfully to {out_path}')
