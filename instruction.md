## Objective

Predict whether an anonymized location will experience an **extreme heat-stress month next month**.

Each row is a `(site_id, month)` snapshot. Your model outputs a probability in \([0,1]\) for whether the **next-month heat index** crosses a high, site-specific threshold.

## Inputs

- `train.csv`: features + `target_heatstress_extreme_next_m`
- `test.csv`: features only (no target)

All locations are anonymized (hashed `site_id`) and spatially coarsened (`lat_bin`, `lon_bin`).

## Output

Create `submission.csv` with one prediction for each `row_id` in `test.csv`.

## Submission format

`submission.csv` must have **exactly** these columns (in order):

- `row_id`
- `pred_heatstress_extreme_next_m`

Predictions must be finite and within \([0,1]\).

## Target definition

The dataset derives a monthly heat-stress signal using an approximation of the NOAA heat index \(HI\) from:

- `T2M`: 2-meter air temperature (°C)
- `RH2M`: 2-meter relative humidity (%)

For each row at month \(t\), define the **next-month heat index** \(HI_{t+1}\). The binary label is:

\[
y_t = \mathbb{1}\left[HI_{t+1} \ge \tau_{\text{site}}\right]
\]

where \(\tau_{\text{site}}\) is a **site-specific** threshold computed from **training rows only**:

\[
\tau_{\text{site}} = Q_{0.90}\left(HI_{t+1}\mid \text{site},\ \text{train}\right)
\]

Sites with insufficient training history fall back to a global threshold \(Q_{0.90}(HI_{t+1}\mid \text{train})\).

## Metric

Lower is better. The scorer computes a deterministic composite:

\[
\text{Score} = 0.60\cdot \text{LL}_{all} + 0.25\cdot \text{LL}_{slice} + 0.15\cdot (1-\text{AUPRC}_{all})
\]

where:

- \(\text{LL}\) is binary log loss
- AUPRC is average precision (area under precision–recall curve)
- The slice is defined by `slice_tropics == 1`

### Slice fallback rule

If the tropics slice is too small or has degenerate labels, the scorer deterministically sets:

\[
\text{LL}_{slice} \leftarrow \text{LL}_{all}
\]

## Split & constraints

- The train/test split is **time-based** with a **regime shift** (older years train, newer years test) plus a deterministic bridge-year assignment.
- The label uses \(HI_{t+1}\). The future month’s values are **not** provided as features.

## Feature encoding notes

- `site_id` is a **hashed categorical identifier** (its magnitude is meaningless).
- All `*_bin` columns are **quantile bins computed from training rows only**.
  - Valid bins are integers \(0..B-1\) (here \(B=16\))
  - **`-1` means missing** (e.g., early months where lag/rolling windows are unavailable)

