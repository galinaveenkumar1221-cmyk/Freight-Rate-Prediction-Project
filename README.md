# Freight Rate Prediction – Machine Learning Engineer Assessment

This repository contains a reproducible Python workflow for the Spotter freight-rate prediction assessment.

## Project contents

- `data/`: assessment-provided development, validation, template, and December input CSVs.
- `src/features.py`: shared preprocessing and feature engineering.
- `src/train.py`: chronological holdout evaluation, model comparison, and final model training.
- `src/predict.py`: creates the required validation and December prediction files.
- `score.py`: assessment output validator and December chart generator, reconstructed from the supplied scorer document.
- `reports/`: assessment instructions and generated validation metrics.

## Setup (Python 3.10+ recommended)

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the workflow

Run commands from the repository root:

```bash
python src/train.py
python src/predict.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Expected outputs:

- `validation_predictions.csv` with exactly `load_id,predicted_rate` and 12,000 rows.
- `december_predictions.csv` with the original seven December columns and 31 dates.
- `scorer_results/candidate_december.png`.
- `reports/validation_metrics.json` with the chronological holdout results.

## Validation design

The labeled development data spans January–October 2025. The training script sorts by date and holds out the latest 20% of unique dates for validation. This time-based split is intended to simulate forecasting future loads and reduce the risk of evaluating on randomly mixed future observations. The selected model is chosen using holdout MAE. RMSE and R² are also recorded. After model selection, the selected estimator is refit on all labeled development rows before producing final predictions.

## Notes

- The supplied December file contains no latitude/longitude, market index, or quote signal. The prediction workflow derives city coordinates from the development data and uses development-set medians for the two absent numeric signals. These assumptions are documented and should be reviewed as part of the assessment discussion.
- `score.py` checks file structure, IDs, positivity, fixed December inputs, and chart generation. It does not calculate the hidden test-set accuracy; the employer calculates final validation metrics after submission.
- Do not claim a particular performance score until the training script has been run and the generated `reports/validation_metrics.json` has been reviewed.
