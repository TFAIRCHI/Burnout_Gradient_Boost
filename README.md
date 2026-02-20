# Gradient Boosting Burnout Risk (Jupyter Notebook)

This repository contains a single Jupyter notebook, `burnout_GBoost.ipynb`, that trains and evaluates a Gradient Boosting classifier to predict `burnout_risk` from a work‑from‑home burnout dataset.

## Contents

- `burnout_GBoost.ipynb`: End‑to‑end notebook (EDA, preprocessing, model training, evaluation).
- `work_from_home_burnout_dataset.csv`: Dataset used by the notebook.

## Notebook Flow (High Level)

1. Load the dataset and preview the top rows.
2. Define the target (`burnout_risk`) and features, dropping `user_id` as a non‑predictive identifier.
3. Identify categorical and numerical columns.
4. Perform basic EDA:
   - Categorical value counts
   - Numerical histograms with KDE
5. Split data into train/test with stratification.
6. Build a preprocessing pipeline:
   - One‑hot encode categorical features
   - Pass through numeric features
7. Train a `GradientBoostingClassifier`.
8. Evaluate with:
   - Classification report
   - Confusion matrix
   - ROC‑AUC

## Requirements

Python 3.9+ recommended.

Key libraries:
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `missingno`
- `jupyter`

Install dependencies (example):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install pandas numpy scikit-learn matplotlib seaborn missingno jupyter
```

## Run the Notebook

```bash
jupyter notebook
```

Open `burnout_GBoost.ipynb` and run cells top‑to‑bottom. The notebook expects the dataset at:

```
./work_from_home_burnout_dataset.csv
```

## Notes

- Model hyperparameters are set directly in the notebook (`n_estimators=300`, `learning_rate=0.05`, `max_depth=3`, `random_state=42`).
- Evaluation outputs (classification report, confusion matrix plot, ROC‑AUC) are generated when running the notebook.
- If you rename or relocate the dataset, update the file path in the notebook.

## Next Steps (Optional)

- Add train/validation curves or cross‑validation.
- Experiment with hyperparameter tuning (e.g., `GridSearchCV` or `RandomizedSearchCV`).
- Persist the trained pipeline with `joblib` for reuse.
