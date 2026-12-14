# Freight Rate Prediction Challenge

See `freight-rate-ml-assessment-1-.pdf` for the assessment instructions.

## Solution

- `pipeline.py` — cleans `train-test.csv`, validates with a time-based
  train/holdout split (Jan-Aug train, Sep-Oct holdout), trains a
  `HistGradientBoostingRegressor`, refits on all labeled data, and writes
  `validation_predictions.csv` plus the filled `december-chart-inputs.csv`.
- `make_report.py` — builds `report.pdf` (split/validation approach + the
  scorer's December chart).
- `report.pdf` — the submitted report.
- `validation_predictions.csv` — final submission file (`load_id,predicted_rate`).

## How to run

```bash
python -m pip install -r requirements.txt
python pipeline.py
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
python make_report.py
```

The scorer validates both files and creates `scorer_results/candidate_december.png`,
which `make_report.py` embeds into `report.pdf`.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link