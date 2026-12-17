# Heart Failure Risk Predictor

An interactive machine learning web app built with `scikit-learn` and `Streamlit` on the Heart Failure Clinical Records dataset (UCI ML Repository, 299 patients).

## Files
- `train.py` — Loads the dataset, saves `ejection_fraction_boxplot.png`, trains and evaluates the model, and exports `model.joblib`.
- `app.py` — Streamlit web app that loads `model.joblib` for interactive predictions.
- `requirements.txt` — Python dependencies.

## Model Card & Limitations
- **Features used:** `age`, `ejection_fraction`, `serum_creatinine` (excluded `time` to prevent follow-up data leakage).
- **Intended use:** Educational project only. Not validated for clinical use.
- **Data source:** Chicco & Jurman (2020), *BMC Medical Informatics and Decision Making* 20:16.