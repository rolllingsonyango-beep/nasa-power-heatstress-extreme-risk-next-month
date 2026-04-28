import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

ID_COLUMN = "row_id"
TARGET_COLUMN = "target_heatstress_extreme_next_m"
PRED_COLUMN = "pred_heatstress_extreme_next_m"
SLICE_COLUMN = "slice_tropics"


def _fail(msg: str) -> None:
    sys.stderr.write(str(msg).strip() + "\n")
    sys.exit(1)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception as e:  # noqa: BLE001
        _fail(f"Failed to read CSV: {path} ({e})")


def _validate_submission(sub: pd.DataFrame, solution: pd.DataFrame) -> pd.DataFrame:
    if list(sub.columns) != [ID_COLUMN, PRED_COLUMN]:
        _fail(f"Submission must have columns [{ID_COLUMN}, {PRED_COLUMN}] in this order.")
    if sub.shape[0] != solution.shape[0]:
        _fail(f"Submission row count {sub.shape[0]} != expected {solution.shape[0]}.")

    if sub[ID_COLUMN].isna().any():
        _fail("Submission has NaN ids.")
    if sub[ID_COLUMN].duplicated().any():
        _fail("Submission has duplicate ids.")

    if not np.issubdtype(sub[ID_COLUMN].dtype, np.integer):
        sub[ID_COLUMN] = pd.to_numeric(sub[ID_COLUMN], errors="raise").astype(np.int64)

    expected_ids = solution[ID_COLUMN].to_numpy(dtype=np.int64)
    sub_ids = sub[ID_COLUMN].to_numpy(dtype=np.int64)
    if not np.array_equal(np.sort(sub_ids), np.sort(expected_ids)):
        _fail("Submission ids do not match expected ids.")

    sub = sub.set_index(ID_COLUMN).loc[expected_ids].reset_index()

    p = pd.to_numeric(sub[PRED_COLUMN], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p).all():
        _fail("Submission predictions contain NaN/inf.")
    if (p < 0).any() or (p > 1).any():
        _fail("Submission predictions must be in [0, 1].")
    return sub


def _binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(int)
    if y.sum() == 0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted)
    k = np.arange(1, y.size + 1)
    precision_at_k = cum_tp / k
    return float(np.sum(precision_at_k * y_sorted) / max(1, int(y.sum())))


def score(solution_path: Path, submission_path: Path) -> Tuple[float, dict]:
    sol = _read_csv(solution_path)
    sub = _read_csv(submission_path)

    req_sol_cols = [ID_COLUMN, TARGET_COLUMN, SLICE_COLUMN]
    if list(sol.columns) != req_sol_cols:
        _fail(f"Solution must have columns {req_sol_cols} in this order.")

    sub = _validate_submission(sub, sol)

    y = sol[TARGET_COLUMN].to_numpy(dtype=int)
    p = sub[PRED_COLUMN].to_numpy(dtype=float)
    sl = sol[SLICE_COLUMN].to_numpy(dtype=int)

    ll_all = _binary_log_loss(y, p)

    mask = sl == 1
    if mask.sum() >= 80 and y[mask].sum() >= 10 and y[mask].sum() <= mask.sum() - 10:
        ll_slice = _binary_log_loss(y[mask], p[mask])
    else:
        ll_slice = ll_all

    ap_all = _average_precision(y, p)

    final = 0.60 * ll_all + 0.25 * ll_slice + 0.15 * (1.0 - ap_all)

    info = {
        "logloss_all": ll_all,
        "logloss_slice_tropics": ll_slice,
        "auprc_all": ap_all,
        "final_score": final,
        "n": int(y.size),
        "slice_n": int(mask.sum()),
        "positive_rate": float(y.mean()),
        "slice_positive_rate": float(y[mask].mean()) if mask.any() else float("nan"),
    }
    return float(final), info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution-path", type=Path, required=True)
    parser.add_argument("--submission-path", type=Path, required=True)
    args = parser.parse_args()

    s, _ = score(args.solution_path, args.submission_path)
    print(f"{s:.12f}")


if __name__ == "__main__":
    main()

