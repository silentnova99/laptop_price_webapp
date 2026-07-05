# Laptop Price Predictor Webapp

A small Flask web application that predicts laptop prices using a trained machine-learning model. The app includes a modern UI, 2026 dataset merge support, and currency display (EUR/INR).

## What this repo contains

- `app.py` — Flask web app that serves the prediction UI.
- `model_training.py` — training script that builds a scikit-learn model (`model.pkl`).
- `feature_utils.py` — utilities for cleaning and deriving categorical features.
- `update_dataset.py` — download and merge a live 2026 laptop pricing dataset and normalize it.
- `laptop_price1.csv` — original dataset (kept for reproducibility).
- `laptop_price1_2026.csv` — merged dataset (created when you run the update script).
- `templates/` and `static/` — UI templates and styles.
- `model.pkl` — the trained model (ignored by `.gitignore` in future commits).

## Quick start

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate    # Windows PowerShell
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Fetch and merge the public 2026 dataset into a merged CSV:

```bash
python update_dataset.py --fetch-live --merge-live
```

4. (Optional) Retrain the model with the merged dataset:

```bash
python model_training.py
```

5. Run the web app:

```bash
python app.py
# Open http://127.0.0.1:5000 in your browser
```

## Notes

- The app supports showing predicted prices in EUR or INR (2026 exchange approximation included).
- The `update_dataset.py` script downloads a public 2026 dataset, normalizes column names, and merges it into `laptop_price1_2026.csv`.
- For production, remove or relocate large dataset files and the trained `model.pkl` from the repo (they are added to `.gitignore`).

## License

MIT — see LICENSE.md for details (not included by default).
