import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr

# Optional: XGBoost
try:
    from xgboost import XGBRegressor
    _HAVE_XGB = True
except Exception:
    _HAVE_XGB = False

# -----------------------
# 1) Load and prepare data
# -----------------------
file_path = "data.xlsx"
target_col = "Dielectric Constant"

df = pd.read_excel(file_path)

# Print dataset shape and target info
print(f"Dataset loaded from '{file_path}'")
print(f"Full dataframe shape (rows, cols): {df.shape}")
print(f"Target column: '{target_col}'")

# ensure target exists
if target_col not in df.columns:
    raise ValueError(f"Target column '{target_col}' not found in the data.")

# keep only columns up to and including the target; drop columns after target
target_idx = df.columns.get_loc(target_col)
df = df.iloc[:, :target_idx + 1].copy()

# set all NaN to zero (no scaling, no transformation)
df = df.fillna(0)

# split features and target
X_full = df.iloc[:, :target_idx].copy()
y = df[target_col].copy()

print(f"Feature matrix shape (rows, features): {X_full.shape}")
print(f"Target vector length: {y.shape[0]}")

# type checks (must be numeric)
for col in X_full.columns:
    if not np.issubdtype(X_full[col].dtype, np.number):
        raise ValueError(f"Non-numeric feature detected in '{col}'.")
if not np.issubdtype(y.dtype, np.number):
    raise ValueError("Target must be numeric for regression.")

# ensure enough features
n_features = X_full.shape[1]
if n_features < 10:
    raise ValueError(f"Need at least 10 features; found {n_features}.")

# cross-validation setup (same splits for all)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# -----------------------
# Ranking functions (uniform signatures)
# Return: pd.Series indexed by feature name, descending by score
# -----------------------
def rf_feature_importances(X_df, y_vec):
    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_df, y_vec)
    importances = rf.feature_importances_
    return pd.Series(importances, index=X_df.columns).sort_values(ascending=False)

def xgb_feature_importances(X_df, y_vec):
    if not _HAVE_XGB:
        return rf_feature_importances(X_df, y_vec)
    xgb = XGBRegressor(random_state=42)
    xgb.fit(X_df, y_vec)
    importances = xgb.feature_importances_
    return pd.Series(importances, index=X_df.columns).sort_values(ascending=False)

def hvgs_variance_ranking(X_df, y_vec):
    variances = X_df.var(axis=0, ddof=1)
    return variances.sort_values(ascending=False)

def spearman_abs_ranking(X_df, y_vec):
    ranks = {}
    y_arr = np.asarray(y_vec)
    for col in X_df.columns:
        x_arr = np.asarray(X_df[col])
        corr, _ = spearmanr(x_arr, y_arr)
        ranks[col] = 0.0 if (corr is None or np.isnan(corr)) else abs(corr)
    return pd.Series(ranks).sort_values(ascending=False)

# -----------------------
# Feature Agglomeration: provided function
# Returns list of tuples: (feature_name, abs_spearman_corr_with_target)
# We'll adapt it to return a Series for compatibility.
# -----------------------
def fa_feature_selection(X, y, n_clusters=5):
    fa = FeatureAgglomeration(n_clusters=n_clusters)
    fa.fit(X)

    feature_names = list(X.columns)
    cluster_to_features = {}

    for i, label in enumerate(fa.labels_):
        if label not in cluster_to_features:
            cluster_to_features[label] = []
        cluster_to_features[label].append((feature_names[i], i))

    selected_features = []
    for cluster_id, features in cluster_to_features.items():
        cluster_features = [f[0] for f in features]
        correlations = []
        for feature in cluster_features:
            corr, _ = spearmanr(X[feature], y)
            correlations.append((feature, abs(corr)))
        correlations.sort(key=lambda x: x[1], reverse=True)
        selected_features.append(correlations[0])

    selected_features.sort(key=lambda x: x[1], reverse=True)
    return selected_features

def fa_ranking_series(X_df, y_vec, n_clusters=10):
    # call provided function and produce a Series
    k = max(1, min(n_clusters, X_df.shape[1]))
    pairs = fa_feature_selection(X_df, y_vec, n_clusters=k)
    # pairs is list of (feature, score); convert to Series
    return pd.Series({f: s for f, s in pairs}).sort_values(ascending=False)

# -----------------------
# Build set1 and set2 per method (re-rank after removing top1)
# -----------------------
def make_sets_for_method(rank_func, X_df, y_vec, method_name):
    # rank on full set
    ranking_full = rank_func(X_df, y_vec)
    # If ranking returns fewer than needed (e.g., FA returns <= n_clusters),
    # we will extend using Spearman to reach required size without duplicates.
    set1_features = list(ranking_full.index)
    if len(set1_features) < 10:
        # fill using Spearman ranking on remaining features
        remaining = [c for c in X_df.columns if c not in set1_features]
        if remaining:
            sp = spearman_abs_ranking(X_df[remaining], y_vec)
            for f in sp.index:
                if f not in set1_features:
                    set1_features.append(f)
                if len(set1_features) >= 10:
                    break
    else:
        set1_features = set1_features[:10]

    top1_feature = set1_features[0]

    # remove the highest feature to create reduced dataset
    X_reduced = X_df.drop(columns=[top1_feature])

    # re-rank on reduced dataset with the SAME method
    ranking_reduced = rank_func(X_reduced, y_vec)
    set2_features = list(ranking_reduced.index)
    if len(set2_features) < 9:
        remaining = [c for c in X_reduced.columns if c not in set2_features]
        if remaining:
            sp2 = spearman_abs_ranking(X_reduced[remaining], y_vec)
            for f in sp2.index:
                if f not in set2_features:
                    set2_features.append(f)
                if len(set2_features) >= 9:
                    break
    else:
        set2_features = set2_features[:9]

    print(f"{method_name}: set1 top10 (first 5) = {set1_features[:5]}")
    print(f"{method_name}: removed top1 for set2 = {top1_feature}")
    print(f"{method_name}: set2 top9 (first 4) = {set2_features[:4]}")
    return set1_features, set2_features

# -----------------------
# Cross-validation evaluators per method (return mean only)
# -----------------------
def mean_cv_score(model, X_df, y_vec, feature_names):
    X_sel = X_df[feature_names]
    scores = cross_val_score(model, X_sel, y_vec, cv=cv, scoring="r2", n_jobs=-1)
    return scores.mean()

def cv_rf_mean(X_df, y_vec, feature_names):
    model = RandomForestRegressor(random_state=42)
    return mean_cv_score(model, X_df, y_vec, feature_names)

def cv_xgb_mean(X_df, y_vec, feature_names):
    if not _HAVE_XGB:
        return cv_rf_mean(X_df, y_vec, feature_names)
    model = XGBRegressor(random_state=42)  # strict defaults
    return mean_cv_score(model, X_df, y_vec, feature_names)

# -----------------------
# Run methods
# -----------------------
results = []

# Random Forest: rank with RF, CV with RF
rf_set1, rf_set2 = make_sets_for_method(rf_feature_importances, X_full, y, "RandomForest")
rf_mean10 = cv_rf_mean(X_full, y, rf_set1)
rf_mean9 = cv_rf_mean(X_full, y, rf_set2)
results.append({
    "method": "RandomForest",
    "cv10_mean": rf_mean10,
    "cv9_mean": rf_mean9,
    "top5_cv10": ", ".join(rf_set1[:5]),
    "top4_cv9": ", ".join(rf_set2[:4]),
})

# XGBoost: rank with XGB, CV with XGB
xgb_set1, xgb_set2 = make_sets_for_method(xgb_feature_importances, X_full, y, "XGBoost")
xgb_mean10 = cv_xgb_mean(X_full, y, xgb_set1)
xgb_mean9 = cv_xgb_mean(X_full, y, xgb_set2)
results.append({
    "method": "XGBoost",
    "cv10_mean": xgb_mean10,
    "cv9_mean": xgb_mean9,
    "top5_cv10": ", ".join(xgb_set1[:5]),
    "top4_cv9": ", ".join(xgb_set2[:4]),
})

# Feature Agglomeration (your function): rank via FA, then CV with RF
fa_rank_func = lambda Xdf, yvec: fa_ranking_series(Xdf, yvec, n_clusters=min(10, Xdf.shape[1]))
fa_set1, fa_set2 = make_sets_for_method(fa_rank_func, X_full, y, "FeatureAgglomeration")
fa_mean10 = cv_rf_mean(X_full, y, fa_set1)
fa_mean9 = cv_rf_mean(X_full, y, fa_set2)
results.append({
    "method": "FeatureAgglomeration",
    "cv10_mean": fa_mean10,
    "cv9_mean": fa_mean9,
    "top5_cv10": ", ".join(fa_set1[:5]),
    "top4_cv9": ", ".join(fa_set2[:4]),
})

# HVGS: rank by variance, CV with RF
hvgs_set1, hvgs_set2 = make_sets_for_method(hvgs_variance_ranking, X_full, y, "HVGS_variance")
hvgs_mean10 = cv_rf_mean(X_full, y, hvgs_set1)
hvgs_mean9 = cv_rf_mean(X_full, y, hvgs_set2)
results.append({
    "method": "HVGS_variance",
    "cv10_mean": hvgs_mean10,
    "cv9_mean": hvgs_mean9,
    "top5_cv10": ", ".join(hvgs_set1[:5]),
    "top4_cv9": ", ".join(hvgs_set2[:4]),
})

# Spearman: rank by absolute Spearman, CV with RF
spearman_set1, spearman_set2 = make_sets_for_method(spearman_abs_ranking, X_full, y, "Spearman_abs")
spearman_mean10 = cv_rf_mean(X_full, y, spearman_set1)
spearman_mean9 = cv_rf_mean(X_full, y, spearman_set2)
results.append({
    "method": "Spearman_abs",
    "cv10_mean": spearman_mean10,
    "cv9_mean": spearman_mean9,
    "top5_cv10": ", ".join(spearman_set1[:5]),
    "top4_cv9": ", ".join(spearman_set2[:4]),
})

# -----------------------
# 3) Summarize and save (force 4-digit accuracy)
# -----------------------
summary_df = pd.DataFrame(results, columns=[
    "method",
    "cv10_mean",
    "cv9_mean",
    "top5_cv10",
    "top4_cv9",
])

# Format accuracies to 4 decimals for both print and CSV
summary_formatted = summary_df.copy()
summary_formatted["cv10_mean"] = summary_formatted["cv10_mean"].map(lambda v: f"{v:.4f}")
summary_formatted["cv9_mean"] = summary_formatted["cv9_mean"].map(lambda v: f"{v:.4f}")

print("\nSummary (formatted to 4 decimals):")
print(summary_formatted)

# Save formatted strings to CSV to guarantee exactly 4 digits
summary_formatted.to_csv("result.csv", index=False)
print("\nSaved summary to 'result.csv' with 4-digit accuracies.")
