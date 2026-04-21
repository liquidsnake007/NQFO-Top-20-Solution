#!/usr/bin/env python3
"""
NQFO Backtester
===============
Simulates the real test environment from training data so you can evaluate
any solution.py before committing your one real submission.

Usage:
    python backtest.py                          # default: last 25 dates as test
    python backtest.py --n_test_dates 20        # use last 20 dates
    python backtest.py --seed 99                # different random mask
    python backtest.py --solution my_v2.py      # test a specific file
    python backtest.py --folds 3               # run 3-fold rolling CV

How it works:
    1. Splits train.csv into backtest-train (first N dates) and
       backtest-test (last M dates).
    2. For backtest-test dates, replicates the real test missing structure:
         - ~43% of IVs masked per (date, maturity, option_type) slice
         - Minimum 3 known anchors always preserved per slice
         - Random masking (real test shows no systematic moneyness bias)
    3. Writes synthetic train.csv / test.csv / sample_submission.csv
       into a temp directory.
    4. Runs your solution.py in that temp directory.
    5. Reads submission.csv and evaluates against ground truth.
    6. Prints a full diagnostic report.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
REAL_TEST_UNKNOWN_FRAC = 0.43   # ~43% missing per slice in real test
REAL_TEST_MIN_ANCHORS  = 3      # minimum anchors preserved per slice


# ──────────────────────────────────────────────────────────────────────────────
# MASK GENERATION — replicates real test structure
# ──────────────────────────────────────────────────────────────────────────────
def generate_mask(dates_df: pd.DataFrame, seed: int) -> pd.Index:
    """
    Given a DataFrame for the backtest-test dates (all IVs observed),
    randomly mask ~43% per (date, maturity_label, option_type) slice,
    keeping at least REAL_TEST_MIN_ANCHORS per slice.

    Returns the index of rows that should be HIDDEN (iv_observed → NaN).
    """
    rng = np.random.default_rng(seed)
    hidden_idx = []

    for (date, mat, opt), g in dates_df.groupby(
        ["date", "maturity_label", "option_type"]
    ):
        n = len(g)
        n_max_hide = n - REAL_TEST_MIN_ANCHORS
        if n_max_hide <= 0:
            continue
        # Sample fraction from real distribution: Uniform[0.13, 0.80] capped
        # by n_max_hide. Use the real mean of 0.43 as the target fraction.
        target_hide = int(round(n * REAL_TEST_UNKNOWN_FRAC))
        n_hide = min(max(target_hide, 1), n_max_hide)
        chosen = rng.choice(g.index, size=n_hide, replace=False)
        hidden_idx.extend(chosen.tolist())

    return pd.Index(hidden_idx)


# ──────────────────────────────────────────────────────────────────────────────
# SINGLE FOLD EVALUATION
# ──────────────────────────────────────────────────────────────────────────────
def run_fold(
    full_train: pd.DataFrame,
    train_dates: list,
    test_dates: list,
    solution_path: Path,
    seed: int,
    fold_label: str,
    verbose: bool = True,
) -> dict:
    """Run one backtest fold. Returns dict of metrics."""

    bt_train_df = full_train[full_train["date"].isin(train_dates)].copy()
    bt_test_df  = full_train[full_train["date"].isin(test_dates)].copy()

    # Only keep dates where all 8 slices have observed IVs
    # (real test dates always have complete observable structure)
    valid_test_dates = []
    for d, g in bt_test_df.groupby("date"):
        n_slices_with_obs = g[g["iv_observed"].notna()].groupby(
            ["maturity_label", "option_type"]
        ).size()
        # Need at least 3 observed per slice across all 8 slices
        if len(n_slices_with_obs) == 8 and (n_slices_with_obs >= REAL_TEST_MIN_ANCHORS).all():
            valid_test_dates.append(d)

    if not valid_test_dates:
        raise ValueError(
            f"Fold '{fold_label}': no valid test dates (not enough observed IVs per slice)."
        )

    bt_test_df = bt_test_df[bt_test_df["date"].isin(valid_test_dates)].copy()

    # Generate mask
    # We can only mask rows that actually have observed IVs in train
    obs_test = bt_test_df[bt_test_df["iv_observed"].notna()].copy()
    hidden_idx = generate_mask(obs_test, seed=seed)

    # Build synthetic test.csv: NaN out the hidden rows
    synthetic_test = bt_test_df.copy()
    synthetic_test.loc[hidden_idx, "iv_observed"] = np.nan

    # Ground truth for evaluation
    ground_truth = bt_test_df.loc[hidden_idx, ["row_id", "iv_observed"]].copy()
    ground_truth = ground_truth.rename(columns={"iv_observed": "iv_true"})

    # Build sample_submission.csv
    sample_sub = pd.DataFrame({
        "row_id":       synthetic_test.loc[hidden_idx, "row_id"].values,
        "iv_predicted": 18.0,   # dummy like real sample_submission
    })

    if verbose:
        n_test_dates = len(valid_test_dates)
        n_unknown    = len(hidden_idx)
        n_known      = synthetic_test["iv_observed"].notna().sum()
        print(f"\n{'─'*60}")
        print(f"  Fold: {fold_label}")
        print(f"  Train dates : {len(train_dates)}")
        print(f"  Test dates  : {n_test_dates}")
        print(f"  Test known  : {n_known}")
        print(f"  Test unknown: {n_unknown}  (to predict)")
        print(f"{'─'*60}")

    # Write to temp dir and run solution
    with tempfile.TemporaryDirectory(prefix="nqfo_bt_") as tmpdir:
        tmpdir = Path(tmpdir)

        bt_train_df.to_csv(tmpdir / "train.csv",             index=False)
        synthetic_test.to_csv(tmpdir / "test.csv",           index=False)
        sample_sub.to_csv(tmpdir / "sample_submission.csv",  index=False)

        # Copy solution
        sol_copy = tmpdir / "solution.py"
        shutil.copy(solution_path, sol_copy)

        t0 = time.time()
        result = subprocess.run(
            [sys.executable, str(sol_copy)],
            cwd=str(tmpdir),
            capture_output=True,
            text=True,
        )
        elapsed = time.time() - t0

        if result.returncode != 0:
            print("\n[SOLUTION ERROR] stdout:")
            print(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
            print("\n[SOLUTION ERROR] stderr:")
            print(result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr)
            raise RuntimeError(
                f"solution.py exited with code {result.returncode}"
            )

        sub_path = tmpdir / "submission.csv"
        if not sub_path.exists():
            raise FileNotFoundError(
                "solution.py did not produce submission.csv"
            )
        submission = pd.read_csv(sub_path)

    # ── EVALUATE ──────────────────────────────────────────────────────────────
    # Merge predictions with ground truth
    eval_df = ground_truth.merge(submission, on="row_id", how="left")

    # Check submission format
    n_missing_preds = eval_df["iv_predicted"].isna().sum()
    if n_missing_preds > 0:
        print(f"  ⚠ WARNING: {n_missing_preds} rows missing in submission (penalised at 50.0)")
        eval_df["iv_predicted"] = eval_df["iv_predicted"].fillna(50.0)

    n_below_5 = (eval_df["iv_predicted"] < 5.0).sum()
    if n_below_5 > 0:
        print(f"  ⚠ WARNING: {n_below_5} predictions below 5.0")

    errors  = eval_df["iv_predicted"] - eval_df["iv_true"]
    sq_err  = errors ** 2
    abs_err = errors.abs()

    rmse    = float(np.sqrt(sq_err.mean()))
    mae     = float(abs_err.mean())
    max_err = float(abs_err.max())
    pct90   = float(abs_err.quantile(0.90))

    # Merge back full test info for breakdowns
    eval_full = eval_df.merge(
        synthetic_test[["row_id", "moneyness", "maturity_label", "option_type"]],
        on="row_id",
        how="left",
    )
    eval_full["abs_err"] = (eval_full["iv_predicted"] - eval_full["iv_true"]).abs()
    eval_full["sq_err"]  = (eval_full["iv_predicted"] - eval_full["iv_true"]) ** 2

    rmse_by_mat = (
        eval_full.groupby("maturity_label")["sq_err"]
        .mean().apply(np.sqrt).round(4)
    )
    rmse_by_m = (
        eval_full.groupby("moneyness")["sq_err"]
        .mean().apply(np.sqrt).round(4)
    )
    rmse_by_opt = (
        eval_full.groupby("option_type")["sq_err"]
        .mean().apply(np.sqrt).round(4)
    )

    if verbose:
        print(f"\n  ✓ Solution ran in {elapsed:.1f}s")
        print(f"\n  {'METRIC':<22} VALUE")
        print(f"  {'─'*35}")
        print(f"  {'RMSE (primary)':<22} {rmse:.4f}")
        print(f"  {'MAE':<22} {mae:.4f}")
        print(f"  {'90th pctile abs err':<22} {pct90:.4f}")
        print(f"  {'Max abs error':<22} {max_err:.4f}")
        print(f"  {'Rows evaluated':<22} {len(eval_df)}")

        print(f"\n  RMSE by maturity:")
        for mat in ["1M", "2M", "3M", "6M"]:
            v = rmse_by_mat.get(mat, float("nan"))
            bar = "█" * int(v * 10)
            print(f"    {mat:<6} {v:.4f}  {bar}")

        print(f"\n  RMSE by moneyness:")
        for m in sorted(eval_full["moneyness"].unique()):
            v = rmse_by_m.get(m, float("nan"))
            bar = "█" * int(v * 10)
            label = f"{m:.3f}"
            print(f"    {label:<8} {v:.4f}  {bar}")

        print(f"\n  RMSE by option type:")
        for opt in ["call", "put"]:
            v = rmse_by_opt.get(opt, float("nan"))
            print(f"    {opt:<8} {v:.4f}")

    return {
        "fold"        : fold_label,
        "rmse"        : rmse,
        "mae"         : mae,
        "p90_abs_err" : pct90,
        "max_abs_err" : max_err,
        "n_preds"     : len(eval_df),
        "n_test_dates": len(valid_test_dates),
        "elapsed_s"   : elapsed,
        "rmse_by_mat" : rmse_by_mat.to_dict(),
        "rmse_by_m"   : rmse_by_m.to_dict(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# ROLLING MULTI-FOLD
# ──────────────────────────────────────────────────────────────────────────────
def run_rolling_cv(
    full_train: pd.DataFrame,
    all_dates: list,
    n_test_dates: int,
    n_folds: int,
    solution_path: Path,
    seed: int,
) -> list:
    """
    Expanding-window rolling CV:
      Fold 1: train on dates[0 .. N-3k], test on dates[N-3k .. N-2k]
      Fold 2: train on dates[0 .. N-2k], test on dates[N-2k .. N-k]
      Fold 3: train on dates[0 .. N-k],  test on dates[N-k .. N]
    where k = n_test_dates.
    """
    n = len(all_dates)
    results = []

    for fold_i in range(n_folds, 0, -1):
        test_end   = n - (fold_i - 1) * n_test_dates
        test_start = test_end - n_test_dates
        if test_start <= 10:
            print(f"Fold {n_folds - fold_i + 1}: not enough training data, skipping.")
            continue

        train_dates = all_dates[:test_start]
        test_dates  = all_dates[test_start:test_end]
        label       = f"fold_{n_folds - fold_i + 1}"

        res = run_fold(
            full_train=full_train,
            train_dates=train_dates,
            test_dates=test_dates,
            solution_path=solution_path,
            seed=seed + (n_folds - fold_i),
            fold_label=label,
        )
        results.append(res)

    return results


# ──────────────────────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────────────
def print_summary(results: list) -> None:
    print(f"\n{'═'*60}")
    print("  SUMMARY ACROSS FOLDS")
    print(f"{'═'*60}")
    print(f"  {'Fold':<12} {'RMSE':>8}  {'MAE':>8}  {'P90':>8}  {'N':>6}  {'Time':>6}")
    print(f"  {'─'*56}")
    rmse_vals = []
    for r in results:
        print(
            f"  {r['fold']:<12} {r['rmse']:>8.4f}  {r['mae']:>8.4f}  "
            f"{r['p90_abs_err']:>8.4f}  {r['n_preds']:>6}  {r['elapsed_s']:>5.1f}s"
        )
        rmse_vals.append(r["rmse"])

    if len(rmse_vals) > 1:
        print(f"  {'─'*56}")
        print(
            f"  {'MEAN':<12} {np.mean(rmse_vals):>8.4f}"
            f"  (std={np.std(rmse_vals):.4f})"
        )
    print(f"{'═'*60}\n")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="NQFO Backtester — evaluate solution.py against simulated test"
    )
    parser.add_argument(
        "--train",
        default="train.csv",
        help="Path to train.csv (default: ./train.csv)",
    )
    parser.add_argument(
        "--solution",
        default="solution.py",
        help="Path to solution to evaluate (default: ./solution.py)",
    )
    parser.add_argument(
        "--n_test_dates",
        type=int,
        default=25,
        help="Number of dates to use as backtest-test per fold (default: 25)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=1,
        help="Number of rolling CV folds (default: 1 = last N dates only)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for mask generation (default: 42)",
    )
    args = parser.parse_args()

    # Validate inputs
    train_path    = Path(args.train)
    solution_path = Path(args.solution)

    if not train_path.exists():
        print(f"[ERROR] train.csv not found at: {train_path}")
        sys.exit(1)
    if not solution_path.exists():
        print(f"[ERROR] solution.py not found at: {solution_path}")
        sys.exit(1)

    # Load data
    print(f"\nLoading {train_path} ...")
    full_train = pd.read_csv(train_path, parse_dates=["date"])
    all_dates  = sorted(full_train["date"].unique())

    print(f"  Dates: {len(all_dates)}")
    print(f"  Rows : {len(full_train):,}")
    print(f"  Observed IVs: {full_train['iv_observed'].notna().sum():,} "
          f"({full_train['iv_observed'].notna().mean():.1%})")
    print(f"\n  Solution : {solution_path}")
    print(f"  Folds    : {args.folds}")
    print(f"  Test dates per fold: {args.n_test_dates}")
    print(f"  Mask seed: {args.seed}")

    if args.n_test_dates * args.folds >= len(all_dates) - 10:
        print(
            f"[ERROR] Not enough training dates. "
            f"Need at least {args.n_test_dates * args.folds + 10}, "
            f"have {len(all_dates)}."
        )
        sys.exit(1)

    # Run
    if args.folds == 1:
        train_dates = all_dates[: -args.n_test_dates]
        test_dates  = all_dates[-args.n_test_dates :]
        results = [
            run_fold(
                full_train=full_train,
                train_dates=train_dates,
                test_dates=test_dates,
                solution_path=solution_path,
                seed=args.seed,
                fold_label="single",
            )
        ]
    else:
        results = run_rolling_cv(
            full_train=full_train,
            all_dates=all_dates,
            n_test_dates=args.n_test_dates,
            n_folds=args.folds,
            solution_path=solution_path,
            seed=args.seed,
        )

    if not results:
        print("[ERROR] No folds completed.")
        sys.exit(1)

    print_summary(results)

    # Save results to CSV
    out_path = Path("backtest_results.csv")
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if not isinstance(v, dict)}
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
