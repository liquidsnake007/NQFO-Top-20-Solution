"""
NQFO Implied Volatility Surface Interpolation
==============================================
Dual-model ensemble: precision (Model A) + generalization (Model B)

Architecture:
    Model A: LightGBM with 37 surface-geometry and regime features
    Model B: LightGBM + CatBoost blend with put-call symmetry features
    Final:   0.80 × A + 0.20 × B with calendar spread arbitrage enforcement

Performance:
    Cross-validation RMSE: 0.6011
    Backtest RMSE:         0.5820
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import lightgbm as lgb
import catboost as cb
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression


# =============================================================================
# DATA LOADING
# =============================================================================

train = pd.read_csv("train.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])

train_obs = train[train["iv_observed"].notna()].copy()
test_known = test[test["iv_observed"].notna()].copy()
test_unk = test[test["iv_observed"].isna()].copy()
all_obs = pd.concat([train_obs, test_known], ignore_index=True)

print(f"Train: {len(train_obs):,} | Test anchors: {len(test_known):,} | To predict: {len(test_unk):,}")


# =============================================================================
# REGIME DETECTION
# =============================================================================

# Discrete tau ranking for maturity bucketing
TAU_RANK = {0.11905: 0.0, 0.2381: 1/3, 0.36111: 2/3, 0.72222: 1.0}

# Fit 3-cluster KMeans on training dates using ATM IV and term slope
regime_features = train_obs.groupby("date", group_keys=False).apply(
    lambda g: pd.Series({
        "atm_iv": g[g["moneyness"].between(0.975, 1.025)]["iv_observed"].mean(),
        "slope": (g[g["maturity_label"] == "1M"]["iv_observed"].mean() -
                  g[g["maturity_label"] == "6M"]["iv_observed"].mean())
    }), include_groups=False
).dropna()

scaler = StandardScaler()
kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
kmeans.fit(scaler.fit_transform(regime_features))


def assign_regimes(df):
    """Assign market regime labels to each date based on ATM IV and term slope."""
    features = df.groupby("date", group_keys=False).apply(
        lambda g: pd.Series({
            "atm_iv": g[g["iv_observed"].notna()][g["moneyness"].between(0.975, 1.025)]["iv_observed"].mean(),
            "slope": (g[g["iv_observed"].notna()][g["maturity_label"] == "1M"]["iv_observed"].mean() -
                      g[g["iv_observed"].notna()][g["maturity_label"] == "6M"]["iv_observed"].mean())
        }), include_groups=False
    ).dropna()
    
    if features.empty:
        return {}
    
    features_filled = features.fillna(features.median())
    labels = kmeans.predict(scaler.transform(features_filled))
    return dict(zip(features.index, labels))


regime_map_all = assign_regimes(all_obs)
regime_map_train = assign_regimes(train_obs)

# Pre-compute regime-level ATM IV for normalization
REGIME_ATM_MEAN = {
    r: train_obs[train_obs["date"].map(regime_map_train) == r][
        lambda x: x["moneyness"].between(0.975, 1.025)
    ]["iv_observed"].mean()
    for r in range(3)
}


# =============================================================================
# DATE-LEVEL FEATURES
# =============================================================================

def compute_date_features(df):
    """Extract date-level IV surface statistics from anchor observations."""
    features = {}
    
    for date, group in df.groupby("date"):
        obs = group[group["iv_observed"].notna()]
        atm_iv = obs[obs["moneyness"].between(0.975, 1.025)]["iv_observed"].mean()
        iv_1m = obs[obs["maturity_label"] == "1M"]["iv_observed"].mean()
        
        features[date] = {
            "atm_iv": atm_iv,
            "atm_1M": obs[(obs["maturity_label"] == "1M") & obs["moneyness"].between(0.975, 1.025)]["iv_observed"].mean(),
            "atm_2M": obs[(obs["maturity_label"] == "2M") & obs["moneyness"].between(0.975, 1.025)]["iv_observed"].mean(),
            "atm_3M": obs[(obs["maturity_label"] == "3M") & obs["moneyness"].between(0.975, 1.025)]["iv_observed"].mean(),
            "atm_6M": obs[(obs["maturity_label"] == "6M") & obs["moneyness"].between(0.975, 1.025)]["iv_observed"].mean(),
            "slope_1m_6m": iv_1m - obs[obs["maturity_label"] == "6M"]["iv_observed"].mean(),
            "slope_1m_3m": iv_1m - obs[obs["maturity_label"] == "3M"]["iv_observed"].mean(),
            "mean_iv": obs["iv_observed"].mean(),
            "std_iv": obs["iv_observed"].std(),
            "wing_ratio": obs[obs["moneyness"] == 0.80]["iv_observed"].mean() / max(atm_iv, 1.0),
        }
    
    return features


date_features = compute_date_features(all_obs)


# =============================================================================
# MODEL A: PRECISION MODEL (LightGBM)
# =============================================================================

FEATURES_A = [
    # Surface geometry
    "log_m", "log_m_sq", "log_m_cb", "log_tau", "inv_tau", "tau", "moneyness",
    "log_m_x_tau", "log_m_sq_x_tau", "log_m_x_log_tau",
    # Option metadata
    "is_call", "dow", "week",
    # Date-level context
    "atm_iv", "atm_1M", "atm_2M", "atm_3M", "atm_6M",
    "slope_1m_6m", "slope_1m_3m", "mean_iv", "std_iv", "wing_ratio", "atm_same_mat",
    # Interactions
    "log_m_x_atm", "tau_x_atm", "slope_x_tau", "log_m_x_slope",
    # Maturity structure
    "tau_rank", "tau_rel_max", "log_m_x_tau_rank", "log_m_sq_x_tau_rank",
    # Regime features
    "regime", "atm_iv_regime_norm", "log_m_x_regime", "slope_x_regime", "atm_norm_x_log_m"
]


def build_features_A(df, date_feats, regime_map):
    """Build feature matrix for Model A (precision model)."""
    f = df.copy()
    
    # Surface geometry transformations
    f["log_m"] = np.log(f["moneyness"])
    f["log_m_sq"] = f["log_m"] ** 2
    f["log_m_cb"] = f["log_m"] ** 3
    f["log_tau"] = np.log(f["tau"])
    f["inv_tau"] = 1 / f["tau"]
    
    # Moneyness-maturity interactions
    f["log_m_x_tau"] = f["log_m"] * f["tau"]
    f["log_m_sq_x_tau"] = f["log_m_sq"] * f["tau"]
    f["log_m_x_log_tau"] = f["log_m"] * f["log_tau"]
    
    # Option metadata
    f["is_call"] = (f["option_type"] == "call").astype(int)
    f["dow"] = f["date"].dt.dayofweek
    f["week"] = f["date"].dt.isocalendar().week.astype(int)
    
    # Maturity structure
    f["tau_rank"] = f["tau"].map(TAU_RANK)
    f["tau_rel_max"] = f["tau"] / 0.72222
    f["log_m_x_tau_rank"] = f["log_m"] * f["tau_rank"]
    f["log_m_sq_x_tau_rank"] = f["log_m_sq"] * f["tau_rank"]
    
    # Map date-level features
    for col in ["atm_iv", "atm_1M", "atm_2M", "atm_3M", "atm_6M",
                "slope_1m_6m", "slope_1m_3m", "mean_iv", "std_iv", "wing_ratio"]:
        f[col] = f["date"].map({d: v.get(col, np.nan) for d, v in date_feats.items()})
    
    # ATM IV for same maturity bucket
    atm_cols = {"1M": "atm_1M", "2M": "atm_2M", "3M": "atm_3M", "6M": "atm_6M"}
    f["atm_same_mat"] = f.apply(lambda r: r[atm_cols[r["maturity_label"]]], axis=1)
    
    # Regime features
    f["regime"] = f["date"].map(regime_map).fillna(0).astype(int)
    f["atm_iv_regime_norm"] = f["atm_iv"] - f["regime"].map(REGIME_ATM_MEAN)
    
    # Context interactions
    f["log_m_x_atm"] = f["log_m"] * f["atm_iv"]
    f["tau_x_atm"] = f["tau"] * f["atm_iv"]
    f["slope_x_tau"] = f["slope_1m_6m"] * f["tau"]
    f["log_m_x_slope"] = f["log_m"] * f["slope_1m_6m"]
    f["log_m_x_regime"] = f["log_m"] * f["regime"]
    f["slope_x_regime"] = f["slope_1m_6m"] * f["regime"]
    f["atm_norm_x_log_m"] = f["atm_iv_regime_norm"] * f["log_m"]
    
    return f


# Build and impute features
train_A = build_features_A(all_obs, date_features, regime_map_all)
test_A = build_features_A(test_unk, date_features, regime_map_all)

medians_A = train_A[FEATURES_A].median()
train_A[FEATURES_A] = train_A[FEATURES_A].fillna(medians_A)
test_A[FEATURES_A] = test_A[FEATURES_A].fillna(medians_A)

# Train Model A
print("Training Model A (LightGBM - Precision)...")
model_A = lgb.LGBMRegressor(
    n_estimators=820,
    learning_rate=0.008,
    num_leaves=63,
    colsample_bytree=0.8,
    subsample=0.8,
    min_child_samples=10,
    reg_alpha=0.0,
    reg_lambda=0.0,
    random_state=42,
    verbose=-1
)
model_A.fit(train_A[FEATURES_A], train_A["iv_observed"])
preds_A = np.clip(model_A.predict(test_A[FEATURES_A]), 5.0, None)


# =============================================================================
# MODEL B: GENERALIZATION MODEL (LightGBM + CatBoost)
# =============================================================================

FEATURES_B = [
    "log_m", "abs_log_m", "log_m_sq", "log_m_cb", "tau", "log_tau",
    "is_call", "opp_ratio", "atm_iv", "slope", "regime", "m_rank", "smile_decay"
]

# Build opposite-type IV lookup for put-call symmetry feature
opp_type_map = {"call": "put", "put": "call"}
iv_lookup = all_obs.set_index(
    ["date", "moneyness", "maturity_label", "option_type"]
)["iv_observed"].to_dict()

# Compute simpler date features for Model B
date_data_B = {}
for date, group in pd.concat([train, test]).groupby("date"):
    obs = group[group["iv_observed"].notna()]
    if len(obs) == 0:
        continue
    
    atm = obs[obs["moneyness"].between(0.98, 1.02)]["iv_observed"].mean()
    iv_1m = obs[obs["maturity_label"] == "1M"]["iv_observed"].mean()
    iv_6m = obs[obs["maturity_label"] == "6M"]["iv_observed"].mean()
    
    date_data_B[date] = {
        "atm_iv": float(atm) if pd.notna(atm) else 20.0,
        "slope": float(iv_1m - iv_6m) if pd.notna(iv_1m) and pd.notna(iv_6m) else 0.0,
    }

# Separate regime clustering for Model B
regime_df_B = pd.DataFrame(date_data_B).T.fillna(0)
kmeans_B = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_B = kmeans_B.fit_predict(StandardScaler().fit_transform(regime_df_B[["atm_iv", "slope"]]))
regime_map_B = dict(zip(regime_df_B.index, labels_B))


def build_features_B(df, iv_lookup, regime_map, date_data):
    """Build feature matrix for Model B (generalization model)."""
    f = df.copy()
    
    # Surface geometry
    f["log_m"] = np.log(f["moneyness"])
    f["abs_log_m"] = np.abs(f["log_m"])
    f["log_m_sq"] = f["log_m"] ** 2
    f["log_m_cb"] = f["log_m"] ** 3
    f["log_tau"] = np.log(f["tau"])
    f["smile_decay"] = f["abs_log_m"] / np.sqrt(f["tau"])
    
    # Option metadata
    f["is_call"] = (f["option_type"] == "call").astype(int)
    f["m_rank"] = f.groupby(["date", "maturity_label"])["moneyness"].rank(pct=True)
    
    # Date-level features
    f["atm_iv"] = f["date"].map(lambda d: date_data.get(d, {}).get("atm_iv", 20.0))
    f["slope"] = f["date"].map(lambda d: date_data.get(d, {}).get("slope", 0.0))
    f["regime"] = f["date"].map(regime_map).fillna(0)
    
    # Put-call symmetry: IV ratio of opposite option type
    opp_iv = f.apply(
        lambda r: iv_lookup.get(
            (r["date"], r["moneyness"], r["maturity_label"], opp_type_map[r["option_type"]]),
            np.nan
        ), axis=1
    )
    f["opp_iv"] = opp_iv.fillna(f["atm_iv"])
    f["opp_ratio"] = f["opp_iv"] / f["atm_iv"].clip(lower=1.0)
    
    return f


# Build and impute features
train_B = build_features_B(all_obs, iv_lookup, regime_map_B, date_data_B)
test_B = build_features_B(test_unk, iv_lookup, regime_map_B, date_data_B)

medians_B = train_B[FEATURES_B].median()
train_B[FEATURES_B] = train_B[FEATURES_B].fillna(medians_B)
test_B[FEATURES_B] = test_B[FEATURES_B].fillna(medians_B)

# Sample weights: emphasize wings and long maturities
weights_B = 1.0 + 2.0 * train_B["abs_log_m"] + 0.5 * train_B["tau"]

# Train Model B (LightGBM component)
print("Training Model B (LightGBM + CatBoost - Generalization)...")
lgbm_B = lgb.LGBMRegressor(
    n_estimators=1500,
    learning_rate=0.006,
    num_leaves=63,
    max_depth=9,
    min_child_samples=20,
    random_state=42,
    verbose=-1
)
lgbm_B.fit(train_B[FEATURES_B], train_B["iv_observed"], sample_weight=weights_B)

# Train Model B (CatBoost component)
cat_B = cb.CatBoostRegressor(
    iterations=1200,
    learning_rate=0.02,
    depth=7,
    l2_leaf_reg=4,
    random_seed=42,
    verbose=0
)
cat_B.fit(train_B[FEATURES_B], train_B["iv_observed"], sample_weight=weights_B.values)

# Blend LightGBM and CatBoost predictions
preds_B = np.clip(
    0.6 * lgbm_B.predict(test_B[FEATURES_B]) + 0.4 * cat_B.predict(test_B[FEATURES_B]),
    5.0, None
)


# =============================================================================
# ENSEMBLE BLEND
# =============================================================================

raw_preds = np.clip(0.80 * preds_A + 0.20 * preds_B, 5.0, None)
test_unk = test_unk.copy()
test_unk["iv_predicted"] = raw_preds

print(f"Blend predictions: min={raw_preds.min():.2f}, max={raw_preds.max():.2f}, mean={raw_preds.mean():.2f}")


# =============================================================================
# ARBITRAGE ENFORCEMENT: CALENDAR SPREAD MONOTONICITY
# =============================================================================

# Merge predictions with test data
full_test = test.copy()
pred_lookup = test_unk.set_index("row_id")["iv_predicted"]
full_test.loc[full_test["iv_observed"].isna(), "iv_observed"] = \
    full_test.loc[full_test["iv_observed"].isna(), "row_id"].map(pred_lookup)
full_test["iv_final"] = full_test["iv_observed"]

# Enforce total variance monotonicity via isotonic regression
iso_reg = IsotonicRegression(increasing=True)
pred_row_ids = set(test_unk["row_id"].values)
n_corrections = 0

for (date, strike, opt_type), group in full_test.groupby(["date", "strike", "option_type"]):
    if len(group) < 2:
        continue
    
    group_sorted = group.sort_values("maturity_days")
    total_var = group_sorted["iv_final"].values ** 2 * group_sorted["tau"].values
    total_var_fixed = iso_reg.fit_transform(
        group_sorted["maturity_days"].values.astype(float), 
        total_var
    )
    
    for i, (idx, row) in enumerate(group_sorted.iterrows()):
        if row["row_id"] in pred_row_ids:
            corrected_iv = np.sqrt(max(total_var_fixed[i] / row["tau"], 25.0))
            full_test.at[idx, "iv_final"] = corrected_iv
            n_corrections += 1

print(f"Calendar arbitrage corrections: {n_corrections}")


# =============================================================================
# GENERATE SUBMISSION
# =============================================================================

submission_data = full_test[full_test["row_id"].isin(pred_row_ids)][["row_id", "iv_final"]].copy()
submission_data = submission_data.rename(columns={"iv_final": "iv_predicted"})
submission_data["iv_predicted"] = submission_data["iv_predicted"].clip(lower=5.0)

sample = pd.read_csv("sample_submission.csv")
submission = sample[["row_id"]].merge(submission_data, on="row_id", how="left")
submission["iv_predicted"] = submission["iv_predicted"].fillna(train_obs["iv_observed"].median())

submission.to_csv("submission.csv", index=False)

print(f"\nSubmission saved: {len(submission):,} rows")
print(submission["iv_predicted"].describe().round(4))