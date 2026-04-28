## NASA POWER Heat Stress Extreme Risk (Next Month)

Kaggle-style prediction task built from **NASA POWER** monthly meteorology.

### What you’re predicting
- **Task**: binary classification
- **Predict**: `pred_heatstress_extreme_next_m`
- **Target**: `target_heatstress_extreme_next_m` — whether next month crosses an extreme heat-stress threshold

### Data & evaluation highlights
- **Rows**: train **27,057**, test **10,263**
- **Positive rate (train)**: ~**0.102**
- **Split**: time-based regime shift (see `dataset_card.md`)
- **Metric**: composite scorer (LogLoss overall + slice LogLoss + (1 − AUPRC)); see `instruction.md`
- **Slice**: `slice_tropics` stresses generalization in tropical climates (high baseline heat + humidity)

### Repository contents
- `train.csv`, `test.csv`, `solution.csv`
- `sample_submission.csv`, `perfect_submission.csv`
- `build_competition.py` (builds data; uses cached NASA POWER JSONs under `_cache/`)
- `score_submission.py`
- `instruction.md`, `golden_workflow.md`, `dataset_card.md`

### Quickstart

```bash
python build_competition.py
python score_submission.py --submission-path sample_submission.csv --solution-path solution.csv
```

### Why this is interesting (and non-trivial)
- **Physical nonlinearity**: heat stress blends temperature + humidity/wind effects; the same temperature can feel very different by region/season.
- **Tropical slice**: `slice_tropics` stresses calibration where high baseline humidity changes extremes.
- **Regime shift**: later periods are held out, so pure seasonality shortcuts don’t fully solve it.

### Target intuition
The label answers:
> “Will next month cross an extreme heat-stress threshold for this site?”

### Modeling playbook
- Start with LightGBM/CatBoost with site-level categoricals.
- Validate with blocked time folds; then calibrate probabilities (LogLoss-heavy metric).

### Source
NASA POWER:
- `https://power.larc.nasa.gov/`

