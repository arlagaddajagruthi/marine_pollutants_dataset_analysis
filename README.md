# MARIDA and MADOS: exploratory data analysis

Compares two Sentinel-2 marine pollution benchmarks before modelling.

## Contents
- `marida_full_eda.py`, `mados_full_eda.py`: full dataset profiling
- `spectral_distribution_comparison.py`: spectral comparison across datasets
- `unified_taxonomy.csv`: class mapping between the two
- `walkthrough_marida.md`, `walkthrough_mados.md`: findings

## Run
Download the datasets, set `DATA_ROOT` at the top of each script, then run it with Python.
Requires numpy, pandas, matplotlib, seaborn and rasterio.

Related modelling work: [4class_marine](https://github.com/arlagaddajagruthi/4class_marine)
