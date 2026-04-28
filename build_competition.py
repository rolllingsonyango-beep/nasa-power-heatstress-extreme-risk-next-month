import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ID_COLUMN = "row_id"
ENTITY_COLUMN = "site_id"
TARGET_COLUMN = "target_heatstress_extreme_next_m"
PRED_COLUMN = "pred_heatstress_extreme_next_m"
SLICE_COLUMN = "slice_tropics"


def _md5_u64(s: str) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()[:15]
    return int(h, 16)


def _hash_percent(s: str) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 100


def _request_json(url: str, timeout_sec: int = 90, max_retries: int = 6) -> Dict[str, Any]:
    headers = {"User-Agent": "afterquery-carrot-competition-builder/1.0"}
    last_err: Optional[BaseException] = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(20.0, 1.7**attempt))
    raise RuntimeError(f"Failed to fetch after retries: {last_err}")


def _cache_get_json(cache_dir: Path, cache_key: str, url: str) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_key}.json"
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_text(encoding="utf-8"))
    data = _request_json(url)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)
    return data


def _event_era(year: int) -> int:
    if year <= 2007:
        return 0
    if year <= 2014:
        return 1
    if year <= 2019:
        return 2
    return 3


def _nanquantile_edges(x: np.ndarray, qs: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([-1.0, 1.0], dtype=float)
    edges = np.nanquantile(x, qs)
    edges = np.unique(edges)
    if edges.size < 2:
        v = float(edges[0]) if edges.size else 0.0
        return np.array([v - 1.0, v + 1.0], dtype=float)
    return edges


def _bin_with_edges(series: pd.Series, edges: np.ndarray) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape[0], -1, dtype=np.int16)
    mask = np.isfinite(arr)
    if mask.any():
        idx = np.digitize(arr[mask], edges, right=False) - 1
        idx = np.clip(idx, 0, max(0, edges.size - 2))
        out[mask] = idx.astype(np.int16)
    return pd.Series(out, index=series.index, dtype="Int16")


def _heat_index_c(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """
    Approximate NOAA heat index (Rothfusz regression) using temperature (C) and RH (%).
    Returns heat index in Celsius.
    """
    t_f = t_c * 9.0 / 5.0 + 32.0
    rh = np.clip(rh, 0.0, 100.0)
    # Rothfusz regression in Fahrenheit.
    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * t_f * t_f
        - 0.05481717 * rh * rh
        + 0.00122874 * t_f * t_f * rh
        + 0.00085282 * t_f * rh * rh
        - 0.00000199 * t_f * t_f * rh * rh
    )
    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    # For low temps, regression is unstable; clamp to at least T.
    return np.maximum(hi_c, t_c)


def _fetch_power_monthly_point(
    lat: float,
    lon: float,
    start_year: int,
    end_year: int,
    parameters: str,
    community: str,
    cache_dir: Path,
) -> pd.DataFrame:
    base = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        "parameters": parameters,
        "community": community,
        "longitude": f"{lon:.4f}",
        "latitude": f"{lat:.4f}",
        "format": "JSON",
        "start": str(start_year),
        "end": str(end_year),
    }
    url = base + "?" + urllib.parse.urlencode(params, safe=",")
    key = hashlib.md5(url.encode("utf-8")).hexdigest()
    data = _cache_get_json(cache_dir, key, url)

    props = data.get("properties", {})
    param = props.get("parameter", {})
    if not isinstance(param, dict) or not param:
        raise RuntimeError("Unexpected NASA POWER response structure (missing properties.parameter).")

    # Keys like "YYYYMM" -> value
    months = sorted(next(iter(param.values())).keys())
    out = pd.DataFrame({"yyyymm": months})
    for k, mapping in param.items():
        s = pd.Series(mapping)
        out[k] = pd.to_numeric(out["yyyymm"].map(s), errors="coerce")

    out["year"] = out["yyyymm"].str.slice(0, 4).astype(int)
    out["month"] = out["yyyymm"].str.slice(4, 6).astype(int)
    return out


@dataclass(frozen=True)
class Config:
    cache_dir_name: str = "_cache"
    source_url: str = "https://power.larc.nasa.gov/api/temporal/monthly/point"

    parameters: str = "T2M,RH2M,WS2M,PRECTOTCORR"
    community: str = "SB"

    n_sites: int = 120
    lat_min: float = -55.0
    lat_max: float = 55.0
    seed: str = "nasa-power-heatstress-v1"

    start_year: int = 2001
    end_year: int = 2024

    horizon_months: int = 1

    train_max_year: int = 2016
    bridge_years: Tuple[int, ...] = (2017, 2018, 2019)
    test_min_year: int = 2020
    bridge_test_rate: int = 55

    # Label threshold: site-specific 90th percentile of next-month HI (train only).
    extreme_quantile: float = 0.90
    min_train_months_per_site: int = 120

    n_bins: int = 16
    lat_bin_deg: float = 10.0
    lon_bin_deg: float = 20.0


def _generate_sites(cfg: Config) -> pd.DataFrame:
    seed_int = int(hashlib.md5(cfg.seed.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)
    lats = rng.uniform(cfg.lat_min, cfg.lat_max, size=cfg.n_sites)
    lons = rng.uniform(-179.5, 179.5, size=cfg.n_sites)
    df = pd.DataFrame({"lat": lats, "lon": lons})
    df[ENTITY_COLUMN] = df.apply(lambda r: _md5_u64(f"site:{r['lat']:.4f},{r['lon']:.4f}"), axis=1).astype("int64")
    df = df.sort_values(ENTITY_COLUMN).reset_index(drop=True)
    return df


def build(out_dir: Path, cfg: Config) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / cfg.cache_dir_name

    sites = _generate_sites(cfg)
    frames = []
    print(f"Fetching NASA POWER monthly data for {sites.shape[0]} sites...", flush=True)
    for i, r in sites.iterrows():
        if i % 10 == 0 and i > 0:
            print(f"- fetched_sites: {i}/{sites.shape[0]}", flush=True)
        dfp = _fetch_power_monthly_point(
            float(r["lat"]),
            float(r["lon"]),
            cfg.start_year,
            cfg.end_year,
            cfg.parameters,
            cfg.community,
            cache_dir,
        )
        dfp[ENTITY_COLUMN] = int(r[ENTITY_COLUMN])
        dfp["lat"] = float(r["lat"])
        dfp["lon"] = float(r["lon"])
        frames.append(dfp)
        time.sleep(0.05)

    df = pd.concat(frames, ignore_index=True)
    # NASA POWER sometimes uses -999 as missing.
    for c in ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c] <= -998, c] = np.nan

    df = df.sort_values([ENTITY_COLUMN, "year", "month"]).reset_index(drop=True)
    df["event_era"] = df["year"].map(_event_era).astype(int)

    df["lat_bin"] = np.floor((df["lat"] + 90.0) / cfg.lat_bin_deg).astype(int)
    df["lon_bin"] = np.floor((df["lon"] + 180.0) / cfg.lon_bin_deg).astype(int)
    df[SLICE_COLUMN] = (df["lat"].abs() <= 23.5).astype(int)

    # Derived heat index (C).
    hi = _heat_index_c(df["T2M"].to_numpy(dtype=float), df["RH2M"].to_numpy(dtype=float))
    df["HI"] = hi

    g = df.groupby(ENTITY_COLUMN, sort=False)
    # Lag/rolling features (past only).
    for base in ["T2M", "RH2M", "WS2M", "PRECTOTCORR", "HI"]:
        df[f"{base}_lag1"] = g[base].shift(1)
        df[f"{base}_lag3"] = g[base].shift(3)
    df["HI_mean6"] = g["HI"].rolling(6, min_periods=3).mean().reset_index(level=0, drop=True)
    df["HI_std12"] = g["HI"].rolling(12, min_periods=6).std().reset_index(level=0, drop=True)
    df["T2M_mean6"] = g["T2M"].rolling(6, min_periods=3).mean().reset_index(level=0, drop=True)
    df["RH2M_mean6"] = g["RH2M"].rolling(6, min_periods=3).mean().reset_index(level=0, drop=True)

    # Label: next-month heat index extreme relative to per-site threshold (train only).
    h = int(cfg.horizon_months)
    df["HI_fut"] = g["HI"].shift(-h)
    df = df[np.isfinite(df["HI_fut"])].copy()

    year = df["year"].astype(int)
    is_bridge = year.isin(cfg.bridge_years)
    key_pct = (df[ENTITY_COLUMN].astype(str) + "-" + df["month"].astype(str)).map(_hash_percent).astype(int)
    is_test = year >= cfg.test_min_year
    is_test |= is_bridge & (key_pct < cfg.bridge_test_rate)
    is_test &= year > cfg.train_max_year

    train_df = df[~is_test].copy()
    if train_df.empty:
        raise RuntimeError("Empty train split.")

    # Require enough training history per site.
    counts = train_df.groupby(ENTITY_COLUMN)["yyyymm"].nunique()
    keep_sites = counts[counts >= cfg.min_train_months_per_site].index.to_numpy(dtype=np.int64)
    keep_mask = df[ENTITY_COLUMN].isin(keep_sites)
    df = df[keep_mask].copy().reset_index(drop=True)
    is_test = is_test[keep_mask].reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No sites meet min_train_months_per_site.")

    train_df = df[~is_test].copy()

    # Threshold per site (train only), fallback to global.
    global_thr = float(np.quantile(train_df["HI_fut"].to_numpy(dtype=float), cfg.extreme_quantile))
    thr_by_site: Dict[int, float] = {}
    for sid, sub in train_df.groupby(ENTITY_COLUMN):
        v = sub["HI_fut"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size >= 60:
            thr_by_site[int(sid)] = float(np.quantile(v, cfg.extreme_quantile))
    df["thr_site"] = df[ENTITY_COLUMN].map(lambda s: float(thr_by_site.get(int(s), global_thr))).astype(float)
    df[TARGET_COLUMN] = (df["HI_fut"].to_numpy(dtype=float) >= df["thr_site"].to_numpy(dtype=float)).astype(int)

    # Exported features (no future-derived columns).
    numeric = [
        "T2M",
        "RH2M",
        "WS2M",
        "PRECTOTCORR",
        "HI",
        "T2M_lag1",
        "T2M_lag3",
        "RH2M_lag1",
        "RH2M_lag3",
        "WS2M_lag1",
        "WS2M_lag3",
        "PRECTOTCORR_lag1",
        "PRECTOTCORR_lag3",
        "HI_lag1",
        "HI_lag3",
        "HI_mean6",
        "HI_std12",
        "T2M_mean6",
        "RH2M_mean6",
    ]

    qs = np.linspace(0, 1, cfg.n_bins + 1)
    edges: Dict[str, list] = {}
    for c in numeric:
        e = _nanquantile_edges(train_df[c].to_numpy(dtype=float), qs)
        edges[c] = e.tolist()
        df[f"{c}_bin"] = _bin_with_edges(df[c], e)

    df["missing_count"] = df[numeric].isna().sum(axis=1).astype(int)

    feature_cols = [
        ID_COLUMN,
        ENTITY_COLUMN,
        "event_era",
        "month",
        "lat_bin",
        "lon_bin",
        SLICE_COLUMN,
        "missing_count",
    ] + [f"{c}_bin" for c in numeric]

    # Deterministic shuffling (non-joinable row ids).
    month_idx = df["year"].astype(int) * 12 + (df["month"].astype(int) - 1)
    perm_key = (df[ENTITY_COLUMN].astype(str) + "|" + month_idx.astype(str)).map(
        lambda s: int(hashlib.md5(("perm:" + s).encode("utf-8")).hexdigest()[:8], 16)
    )
    order = np.argsort(perm_key.to_numpy(dtype=np.int64), kind="mergesort")
    df = df.iloc[order].reset_index(drop=True)
    is_test = is_test.iloc[order].reset_index(drop=True)
    df[ID_COLUMN] = (20_000_000 + np.arange(df.shape[0], dtype=np.int64)).astype("int64")

    out = df[feature_cols[1:] + [TARGET_COLUMN]].copy()
    out.insert(0, ID_COLUMN, df[ID_COLUMN].to_numpy())
    out = out.reset_index(drop=True)

    train_out = out[~is_test].copy()
    test_out = out[is_test].copy()
    if train_out.empty or test_out.empty:
        raise RuntimeError("Build produced empty train or test split.")

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    sol_path = out_dir / "solution.csv"
    for p in (train_path, test_path, sol_path):
        if p.exists():
            p.unlink()

    train_out.to_csv(train_path, index=False)
    test_out[feature_cols].to_csv(test_path, index=False)
    test_out[[ID_COLUMN, TARGET_COLUMN, SLICE_COLUMN]].to_csv(sol_path, index=False)

    sample = pd.DataFrame({ID_COLUMN: test_out[ID_COLUMN].to_numpy(), PRED_COLUMN: 0.5})
    sample.to_csv(out_dir / "sample_submission.csv", index=False)

    y = test_out[TARGET_COLUMN].astype(int).to_numpy()
    perf_p = np.where(y == 1, 0.999, 0.001)
    perfect = pd.DataFrame({ID_COLUMN: test_out[ID_COLUMN].to_numpy(), PRED_COLUMN: perf_p})
    perfect.to_csv(out_dir / "perfect_submission.csv", index=False)

    meta = {
        "source_url": cfg.source_url,
        "parameters": cfg.parameters,
        "community": cfg.community,
        "n_sites_generated": int(cfg.n_sites),
        "start_year": cfg.start_year,
        "end_year": cfg.end_year,
        "train_max_year": cfg.train_max_year,
        "bridge_years": list(cfg.bridge_years),
        "test_min_year": cfg.test_min_year,
        "horizon_months": cfg.horizon_months,
        "extreme_quantile": cfg.extreme_quantile,
        "min_train_months_per_site": cfg.min_train_months_per_site,
        "n_bins": cfg.n_bins,
        "bin_edges": edges,
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Built competition dataset.")
    print(f"- rows_total: {out.shape[0]}")
    print(f"- train_rows: {train_out.shape[0]}")
    print(f"- test_rows: {test_out.shape[0]}")
    print(f"- train_positive_rate: {train_out[TARGET_COLUMN].mean():.4f}")
    print(f"- test_positive_rate: {test_out[TARGET_COLUMN].mean():.4f}")
    print(f"- slice_tropics_test_rate: {test_out[SLICE_COLUMN].mean():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    build(args.out_dir, Config())


if __name__ == "__main__":
    main()

