# gnn-cidds-anomaly

Heterogeneous GNN and linear baselines for anomaly detection on the CIDDS-001
network traffic dataset. Notebooks live in `notebooks/` and use shared modules
under `dataloaders/`, `graphical_models/`, and `linear_models/`.

## Quick start

Create the conda environment, register the kernel, and download data:

```
make setup
```

This runs:
- `make env` - Create/update conda environment
- `make kernel` - Register Jupyter kernel
- `make download` - Download CIDDS-001 dataset (skips if already downloaded)

Activate the environment before running notebooks:

```
conda activate pyg38
```

## Data download

Data is downloaded to `data/CIDDS-001/`. An indicator file `data/.download_complete`
tracks whether the download was successful. To re-download:

```
make clean-data
make download
```

Or force re-download in Python:
```python
from dataloaders import download_data
download_data(force=True)
```

## Running notebooks

Start Jupyter from the repo root:

```
python -m jupyter notebook
```

Then open:
- `notebooks/graphsage.ipynb` - Heterogeneous GNN model
- `notebooks/Logistic-train-test.ipynb` - Logistic regression baseline

If you use VS Code/Cursor, select the `pyg38` kernel.