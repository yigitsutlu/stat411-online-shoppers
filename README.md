# Online Shoppers Purchasing Intention: Statistical Data Mining

STAT 411 term project.

Data: UCI Machine Learning Repository, *Online Shoppers Purchasing Intention Dataset* (Sakar et al., 2019).

## Structure

```
data/raw/            original data
data/processed/      generated data and results
scripts/             data preparation and helper modules
notebooks/           analysis notebooks (01 to 07)
figures/             generated figures
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/01_prepare_data.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/*.ipynb
python scripts/report_figures.py
```

Seed: `411`.
