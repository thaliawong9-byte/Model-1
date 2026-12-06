# Model 1 — Hospital Readmission Risk Prediction

Streamlit research prototype for the Model 1 notebook. UI palette: navy/blue and yellow.

## Project files

- `app.py` — Streamlit interface (Dashboard, Prediction, Model Comparison, About).
- `Model_1_Finalll_deploy.ipynb` — copy of the supplied notebook with LR model retention and an export cell appended.
- `artifacts/model_bundle.joblib` — generated only after the notebook training/export cell is run.
- `requirements.txt` — Python dependencies.

## 1. Generate the model bundle

1. Open `Model_1_Finalll_deploy.ipynb` in the same environment where the prepared MIMIC-IV data and notebook input files are available.
2. Run the notebook from the beginning through all model training and evaluation cells.
3. Run the final cell **Export Model Artifacts untuk Streamlit**.
4. Confirm that `artifacts/model_bundle.joblib` was created. Copy that file into this project's `artifacts/` folder if the notebook ran from another working directory.

Do not run the notebook's training process from `app.py`; training belongs in the research notebook.

## 2. Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Input format

The CSV must contain every feature listed in the notebook's `FEATURES` variable. It must be a **feature-engineered model input table**, not raw MIMIC-IV tables. Extra columns are ignored. The manual form exposes the same feature groups and initializes numeric/category values from the training partition.

## 4. GitHub + Streamlit Community Cloud

Push `app.py`, `requirements.txt`, `.streamlit/config.toml`, and the generated `artifacts/model_bundle.joblib` to a GitHub repository. In Streamlit Community Cloud, create an app from that repository and set `app.py` as the main file.

If the artifact is large, use an appropriate private artifact store or Git LFS and confirm the deployment environment can access it. Do not commit raw patient-level MIMIC-IV data, credentials, or PHI to a public repository.

## Important limitations

This is a research prototype, not a validated clinical decision support system. The app estimates model risk from the feature-engineered variables; it does not diagnose a patient or replace clinical judgement. The training cohort and evaluation metrics displayed in the article should not be mistaken for validation of new user-uploaded records. Use de-identified, authorized data only.
