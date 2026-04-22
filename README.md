# AmaraSpatial10k - Dataset Analysis & Benchmarking

Repository for the analysis, benchmarking, and visualization of the **AmaraSpatial10k** dataset and comparative 3D datasets (Objaverse, HSSD, GSO, ABO).

## Project Structure

```
├── docs/                 # Documentation and dataset cards
├── results/              # Final analysis results (figures and tables)
├── src/
│   ├── data/             # Dataset downloading and acquisition
│   ├── metadata/         # Metadata extraction and parsing
│   ├── analysis/         # Geometric analysis and metric computation
│   └── visualization/    # Scripts for producing paper-ready figures
├── requirements.txt      # Project dependencies
└── README.md             # This file
```

## Setup

1. **Environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   ```

2. **Installation**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Acquisition
Download the curated fractions of reference datasets for benchmarking:
```bash
python src/data/download.py all
```

### 2. Analysis Pipeline
Run the geometric analysis on the downloaded meshes:
```bash
python src/analysis/geometry.py
```
This produces per-asset JSON metadata in the `results/` directory.

### 3. Metric Computation
Aggregate the geometric results into statistical tables (e.g., Table 2, 3, 5, 7 in the research paper):
```bash
python src/analysis/metrics.py
```

### 4. Visualization
Generate visualizations for the dataset:
```bash
python src/visualization/plot_sps.py
python src/visualization/plot_histograms.py
```

## Dataset Information
For more details on the AmaraSpatial10k dataset itself, see [docs/dataset_card.md](docs/dataset_card.md).
