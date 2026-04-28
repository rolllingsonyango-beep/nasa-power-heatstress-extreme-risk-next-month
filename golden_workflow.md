## Reproducibility / how to run

- Build (regenerates the CSV snapshot deterministically given the upstream API):
  - `python build_competition.py`
- Score (prints one float; lower is better):
  - `python score_submission.py --submission-path submission.csv --solution-path solution.csv`

## Data sanity checks

- Confirm schema:
  - `train.csv` contains `target_heatstress_extreme_next_m`
  - `test.csv` does not contain the target
  - `solution.csv` contains `row_id`, target, and `slice_tropics`
- Check class balance overall and by `event_era` and `slice_tropics`.
  - Rationale: the threshold is site-specific and computed on training history; the positive rate can shift in newer years.
- Validate missingness semantics:
  - `*_bin == -1` means missing due to lag/rolling windows
  - `missing_count` summarizes how much early-history truncation is present

## Validation strategy

Use time-aware validation that matches how the test set is constructed:

- **Era-forward split**: train on `event_era` 0–1 and validate on era 2 (or later).
- **Rolling-origin** (preferred): for each `site_id`, train on months up to time \(t\), validate on \(t+1\) windows; aggregate across sites.

Rationale:

- Heat stress is seasonal and non-stationary (warming trend + regime differences).
- Random splits can leak seasonality and inflate performance.

## Preprocessing plan

- Treat `site_id` as categorical (hashed id; magnitude meaningless).
- Treat all `*_bin` columns as ordinal categorical features.
- Keep `slice_tropics` as a feature; it captures a physically meaningful regime where humidity-driven heat stress behaves differently.

## Baseline model

Start with a gradient-boosted tree classifier (LightGBM / XGBoost / CatBoost):

- Inputs: all columns in `test.csv` except `row_id`
- Objective: log loss
- Calibrate probabilities (Platt/isotonic) using a time-aware validation split

Rationale:

- The score strongly weights log loss; calibration often improves log loss even when rank metrics stay similar.
- Nonlinear interactions matter (temperature × humidity, seasonality × site).

## Iteration plan

- Improve handling of `site_id`:
  - Use proper categorical support or target encoding computed on time-safe folds.
- Add cross features (if your stack supports it):
  - `month × lat_bin` and `month × slice_tropics` for seasonal regimes
  - `site_id × event_era` for trend / nonstationarity

Rationale:

- The label threshold is site-specific, so type conditioning is essential.
- Regime shifts are real: later years can have higher heat-stress frequency.

## Error analysis

- Slice metrics:
  - `slice_tropics` (explicitly weighted in score)
  - `event_era` (regime shift)
  - `missing_count` buckets (early-history rows vs mature-history rows)
- Inspect calibration:
  - reliability curve / expected calibration error on time-aware validation

## Leaderboard safety

- Avoid tuning to a single boundary year. Prefer:
  - multiple forward splits
  - small ensembles across different folds/seeds

Rationale:

- The deterministic bridge-year assignment adds boundary noise; robust models should be stable across adjacent time cutoffs.

## Submission checks

- `submission.csv` has exactly:
  - `row_id`, `pred_heatstress_extreme_next_m`
- Predictions in \([0,1]\), no NaN/inf
- Score locally:
  - `python score_submission.py --submission-path submission.csv --solution-path solution.csv`

