import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor
from sklearn.cluster import FeatureAgglomeration
import shap
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. Load Data
# ============================================================
df         = pd.read_excel('data.xlsx')
target_col = 'Dielectric Constant'
X          = df.drop(columns=[target_col]).fillna(0)
y          = df[target_col]

feature_names = list(X.columns)
N_TOP     = 12
N_REDUCED = 11
CV_FOLDS  =  5

print(f"Full X shape: {X.shape}")

# ============================================================
# Helpers
# ============================================================
def fa_select(X_df, n_clusters, n_select):
    n_clusters = min(n_clusters, X_df.shape[1])
    n_select   = min(n_select,   X_df.shape[1])
    fa         = FeatureAgglomeration(n_clusters=n_clusters)
    fa.fit(X_df)
    labels     = fa.labels_
    X_arr      = X_df.values
    feat_names = list(X_df.columns)
    distances  = np.zeros(len(feat_names))
    for i in range(len(feat_names)):
        c            = labels[i]
        members_idx  = np.where(labels == c)[0]
        centroid     = X_arr[:, members_idx].mean(axis=1)
        distances[i] = np.linalg.norm(X_arr[:, i] - centroid)
    proximity = 1.0 / (1.0 + distances)
    variances = X_df.var(axis=0).values
    def minmax(a):
        r = a.max() - a.min()
        return (a - a.min()) / r if r > 0 else np.ones_like(a)
    score = minmax(proximity) * minmax(variances)
    return pd.Series(score, index=feat_names).nlargest(n_select).index.tolist()

def hvgs_select(X_df, n_select):
    return X_df.var(axis=0).nlargest(min(n_select, X_df.shape[1])).index.tolist()

def spearman_select(X_df, y_series, n_select):
    n_select        = min(n_select, X_df.shape[1])
    combined        = np.column_stack([X_df.values, y_series.values])
    corr_matrix, _  = spearmanr(combined)
    corr            = pd.Series(np.abs(corr_matrix[:-1, -1]), index=list(X_df.columns))
    return corr.nlargest(n_select).index.tolist()

def cv_score(model, X_sub, y_series, cv=CV_FOLDS):
    return cross_val_score(model, X_sub, y_series, cv=cv, scoring='r2').mean()

# ============================================================
# 2. Top 12 — FULL X — all 7 algorithms
# ============================================================

# RF
rf = RandomForestRegressor(random_state=42)
rf.fit(X, y)
rf_top12 = pd.Series(rf.feature_importances_,
                      index=feature_names).nlargest(N_TOP).index.tolist()

# RF-SHAP
rf_s = RandomForestRegressor(random_state=42)
rf_s.fit(X, y)
np.random.seed(42)
idx      = np.random.choice(len(X), size=min(100, len(X)), replace=False)
Xs       = X.iloc[idx]
sv_rf    = shap.TreeExplainer(rf_s).shap_values(Xs)
rfshap_top12 = pd.Series(np.abs(sv_rf).mean(axis=0),
                           index=feature_names).nlargest(N_TOP).index.tolist()

# XGB
xgb = XGBRegressor(random_state=42, verbosity=0)
xgb.fit(X, y)
xgb_top12 = pd.Series(xgb.feature_importances_,
                        index=feature_names).nlargest(N_TOP).index.tolist()

# XGB-SHAP
sv_xgb        = shap.TreeExplainer(xgb).shap_values(Xs)
xgbshap_top12 = pd.Series(np.abs(sv_xgb).mean(axis=0),
                            index=feature_names).nlargest(N_TOP).index.tolist()

# FA
fa_top12 = fa_select(X, n_clusters=N_TOP, n_select=N_TOP)

# HVGS
hvgs_top12 = hvgs_select(X, n_select=N_TOP)

# Spearman
spearman_top12 = spearman_select(X, y, n_select=N_TOP)

# ============================================================
# 3. CV12 with Top 12 — full X
# ============================================================
cv12_rf      = cv_score(RandomForestRegressor(random_state=42),    X[rf_top12],       y)
cv12_rfshap  = cv_score(RandomForestRegressor(random_state=42),    X[rfshap_top12],   y)
cv12_xgb     = cv_score(XGBRegressor(random_state=42,verbosity=0), X[xgb_top12],      y)
cv12_xgbshap = cv_score(XGBRegressor(random_state=42,verbosity=0), X[xgbshap_top12],  y)
cv12_fa      = cv_score(RandomForestRegressor(random_state=42),    X[fa_top12],       y)
cv12_hvgs    = cv_score(RandomForestRegressor(random_state=42),    X[hvgs_top12],     y)
cv12_spear   = cv_score(RandomForestRegressor(random_state=42),    X[spearman_top12], y)

# ============================================================
# 4+5. Each algorithm independently drops ITS OWN highest
#      feature, re-selects Top 11, and computes CV11
# ============================================================

# --- RF ---
rf_highest        = rf_top12[0]
X_reduced_rf      = X.drop(columns=[rf_highest])
rf2               = RandomForestRegressor(random_state=42)
rf2.fit(X_reduced_rf, y)
rf_top11          = pd.Series(rf2.feature_importances_,
                               index=list(X_reduced_rf.columns)).nlargest(N_REDUCED).index.tolist()
cv11_rf           = cv_score(RandomForestRegressor(random_state=42), X_reduced_rf[rf_top11], y)
print(f"[RF]       dropped '{rf_highest}' | CV11: {cv11_rf:.4f}")

# --- RF-SHAP ---
rfshap_highest    = rfshap_top12[0]
X_reduced_rfshap  = X.drop(columns=[rfshap_highest])
rf_s2             = RandomForestRegressor(random_state=42)
rf_s2.fit(X_reduced_rfshap, y)
np.random.seed(42)
idx2              = np.random.choice(len(X_reduced_rfshap), size=min(100, len(X_reduced_rfshap)), replace=False)
sv_rf2            = shap.TreeExplainer(rf_s2).shap_values(X_reduced_rfshap.iloc[idx2])
rfshap_top11      = pd.Series(np.abs(sv_rf2).mean(axis=0),
                               index=list(X_reduced_rfshap.columns)).nlargest(N_REDUCED).index.tolist()
cv11_rfshap       = cv_score(RandomForestRegressor(random_state=42), X_reduced_rfshap[rfshap_top11], y)
print(f"[RF-SHAP]  dropped '{rfshap_highest}' | CV11: {cv11_rfshap:.4f}")

# --- XGB ---
xgb_highest       = xgb_top12[0]
X_reduced_xgb     = X.drop(columns=[xgb_highest])
xgb2              = XGBRegressor(random_state=42, verbosity=0)
xgb2.fit(X_reduced_xgb, y)
xgb_top11         = pd.Series(xgb2.feature_importances_,
                               index=list(X_reduced_xgb.columns)).nlargest(N_REDUCED).index.tolist()
cv11_xgb          = cv_score(XGBRegressor(random_state=42, verbosity=0), X_reduced_xgb[xgb_top11], y)
print(f"[XGB]      dropped '{xgb_highest}' | CV11: {cv11_xgb:.4f}")

# --- XGB-SHAP ---
xgbshap_highest   = xgbshap_top12[0]
X_reduced_xgbshap = X.drop(columns=[xgbshap_highest])
xgb2_s            = XGBRegressor(random_state=42, verbosity=0)
xgb2_s.fit(X_reduced_xgbshap, y)
np.random.seed(42)
idx3              = np.random.choice(len(X_reduced_xgbshap), size=min(100, len(X_reduced_xgbshap)), replace=False)
sv_xgb2           = shap.TreeExplainer(xgb2_s).shap_values(X_reduced_xgbshap.iloc[idx3])
xgbshap_top11     = pd.Series(np.abs(sv_xgb2).mean(axis=0),
                               index=list(X_reduced_xgbshap.columns)).nlargest(N_REDUCED).index.tolist()
cv11_xgbshap      = cv_score(XGBRegressor(random_state=42, verbosity=0), X_reduced_xgbshap[xgbshap_top11], y)
print(f"[XGB-SHAP] dropped '{xgbshap_highest}' | CV11: {cv11_xgbshap:.4f}")

# --- FA ---
fa_highest        = fa_top12[0]
X_reduced_fa      = X.drop(columns=[fa_highest])
fa_top11          = fa_select(X_reduced_fa, n_clusters=N_REDUCED, n_select=N_REDUCED)
cv11_fa           = cv_score(RandomForestRegressor(random_state=42), X_reduced_fa[fa_top11], y)
print(f"[FA]       dropped '{fa_highest}' | CV11: {cv11_fa:.4f}")

# --- HVGS ---
hvgs_highest      = hvgs_top12[0]
X_reduced_hvgs    = X.drop(columns=[hvgs_highest])
hvgs_top11        = hvgs_select(X_reduced_hvgs, n_select=N_REDUCED)
cv11_hvgs         = cv_score(RandomForestRegressor(random_state=42), X_reduced_hvgs[hvgs_top11], y)
print(f"[HVGS]     dropped '{hvgs_highest}' | CV11: {cv11_hvgs:.4f}")

# --- Spearman ---
spearman_highest  = spearman_top12[0]
X_reduced_spear   = X.drop(columns=[spearman_highest])
spearman_top11    = spearman_select(X_reduced_spear, y, n_select=N_REDUCED)
cv11_spear        = cv_score(RandomForestRegressor(random_state=42), X_reduced_spear[spearman_top11], y)
print(f"[Spearman] dropped '{spearman_highest}' | CV11: {cv11_spear:.4f}")

# ============================================================
# 6. Summary → result.csv
# ============================================================
methods      = ['RF','RF-SHAP','XGB','XGB-SHAP','FA','HVGS','Spearman']
cv12_scores  = [cv12_rf, cv12_rfshap, cv12_xgb, cv12_xgbshap,
                cv12_fa, cv12_hvgs, cv12_spear]
cv11_scores  = [cv11_rf, cv11_rfshap, cv11_xgb, cv11_xgbshap,
                cv11_fa, cv11_hvgs, cv11_spear]
top12_lists  = [rf_top12, rfshap_top12, xgb_top12, xgbshap_top12,
                fa_top12, hvgs_top12, spearman_top12]
top11_lists  = [rf_top11, rfshap_top11, xgb_top11, xgbshap_top11,
                fa_top11, hvgs_top11, spearman_top11]

summary = pd.DataFrame({
    'Method'                    : methods,
    'CV12 R2 (full X)'          : [round(s, 4) for s in cv12_scores],
    'Top12 Features (full X)'   : [', '.join(f) for f in top12_lists],
    'CV11 R2 (X_reduced)'       : [round(s, 4) for s in cv11_scores],
    'Top11 Features (X_reduced)': [', '.join(f) for f in top11_lists],
})

print("\n" + "="*80)
print(summary.to_string(index=False))
print("="*80)
summary.to_csv('result.csv', index=False)
print("\nSaved to result.csv")
