## Overview

This dataset is a monthly panel derived from the **NASA POWER** (Prediction Of Worldwide Energy Resources) API. It provides analysis-ready meteorological signals at a set of deterministically generated latitude/longitude points.

The task is to predict whether the **next month** will be an **extreme heat-stress month** for that location, measured by an approximate heat index computed from temperature and humidity.

To reduce join-back and leakage risks, the dataset:

- hashes the raw coordinates into `site_id`
- includes only coarse spatial bins (`lat_bin`, `lon_bin`)
- uses lagged/rolling features and train-only quantile binning
- uses a time-based split with a regime shift

## Source

NASA POWER Monthly Point API:

- `https://power.larc.nasa.gov/api/temporal/monthly/point`

Parameters used (monthly):

- `T2M` (°C), `RH2M` (%), `WS2M` (m/s), `PRECTOTCORR` (mm/day)

## License

Public-Domain-US-Gov

## Features

### Identifiers

- `row_id`: unique row identifier for scoring/submissions
- `site_id`: hashed identifier for a generated coordinate point

### Time / regime

- `event_era`: coarse year bucket (\(\le 2007\), \(\le 2014\), \(\le 2019\), else)
- `month`: calendar month number (1–12)

### Spatial coarsening

- `lat_bin`: latitude coarsened into fixed-width bins
- `lon_bin`: longitude coarsened into fixed-width bins

### Slice indicator

- `slice_tropics`: 1 if the hidden latitude is within the tropics (|lat| ≤ 23.5°), else 0

### Coarsened numeric features (quantile-binned)

All continuous signals are provided as quantile bins fit on training rows only:

- raw monthly variables: `T2M_bin`, `RH2M_bin`, `WS2M_bin`, `PRECTOTCORR_bin`
- derived heat index: `HI_bin`
- lags: `*_lag1_bin`, `*_lag3_bin`
- rolling stats: `HI_mean6_bin`, `HI_std12_bin`, `T2M_mean6_bin`, `RH2M_mean6_bin`

#### Bin encoding convention (important)

- Valid bin values are integers \(0..B-1\) (here \(B=16\))
- **`-1` denotes missing** (e.g., early months with insufficient lag/rolling history)

### Missingness

- `missing_count`: number of missing values among the underlying (pre-binned) numeric signals

## Target

- `target_heatstress_extreme_next_m`: 1 if next-month heat index \(HI_{t+1}\) exceeds a train-derived site-specific 90th percentile threshold; else 0.

The future month’s values used for the label are not included in `test.csv`.

## Splitting & Leakage

### Split strategy

Time-based regime shift split:

- train: years ≤ 2016
- test: years ≥ 2020
- bridge years: 2017–2019 are deterministically assigned to train/test using a stable hash of `(site_id, month)`

### Leakage considerations

- **No future-derived features**: the label uses \(HI_{t+1}\), which is never provided.
- **Train-only binning**: quantile bin edges are computed on training rows only.
- **Hashed locations**: `site_id` prevents direct joining to upstream coordinates.

