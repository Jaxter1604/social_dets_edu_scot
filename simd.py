import pandas as pd
import numpy as np
import json
from pathlib import Path
import collections
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pprint

# ------------------------------------------------------------------------------
# Data cleaning and preprocessing

DEFAULT_EXCLUSIONS = {
    "Data_Zone",
    "Intermediate_Zone",
    "Council_area",
    "Total_population",
    "Working_age_population",
    "Income_count",
    "Employment_count",
    "crime_count",
    "overcrowded_count",
    "nocentralheat_count",
}

# Read in database file
# Numerise all non ID values
def read_simd_data(fp: str, sheet_name: int | str = 2) -> pd.DataFrame:
    # Force non-id columns to become numeric
    df = pd.read_excel(fp, sheet_name=sheet_name)
    id_cols = {"Data_Zone", "Intermediate_Zone", "Council_area"}
    for col in df.columns:
        if col not in id_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
    
def eval_missing_vals(df: pd.DataFrame, label: str, threshold: float = 0.01) -> pd.DataFrame:\
    # Report on persentage and count of missing entries per column of data
    na_sum = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean() * 100).round(2).values,
                    }
                          ).sort_values("missing_pct", ascending = False)
    
    flagged = na_sum[na_sum["missing_pct"] >= threshold * 100]
    print(f"\n--- Missingness Report: {label} (columns >= {threshold*100:.0f}% missing values) --- ")
    if  flagged.empty:
        print("No columns exceeding missing threshold")
    else:
        pprint.pprint(flagged.to_string(index=False))
    
    return na_sum
    
def get_feat_cols(
        df: pd.DataFrame,
        target_col: str = "Attainment",
        exclusion_cols: list[str] | None = None,
        focus_cols: list[str] | None = None,
                  ) -> list[str]:
                  
    exclusions = set(DEFAULT_EXCLUSIONS)
    exclusions.add("Attendance" if target_col == "Attainment" else "Attainment")
    if exclusion_cols:
        exclusions.update(exclusion_cols)
        
    if focus_cols is not None:
        return [c for c in focus_cols if c in df.columns and c != target_col]
        
    return [c for c in df.columns if c not in exclusions and c != target_col]
    
# ------------------------------------------------------------------------------
# Cross sesctional analysis

def analyse_simd(
        df: pd.DataFrame,
        target_col: str = "Attainment",
        exclusion_cols: list[str] | None = None,
        focus_cols: list[str] | None = None,
        split_size: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5,
        complete_cases_only: bool = False,
        ):
        
    feature_cols = get_feat_cols(df, target_col, exclusion_cols, focus_cols)
    
    # Split for training and testing at 20%
    sub = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if complete_cases_only:
        sub = sub.dropna(subset=feature_cols).copy()
        
    x = sub[feature_cols]
    y = sub[target_col]
    
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=split_size, random_state=random_state
    )
    
    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            feature_cols,
        )
    ])
              
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("rf", RandomForestRegressor(n_estimators = 500, random_state=random_state, n_jobs=-1))
                      ])
    
    kf = KFold(n_splits = cv_folds, shuffle = True, random_state = random_state)
    cv_res = cross_validate(
        model,
        x,
        y,
        cv = kf,
        scoring = ("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        n_jobs = -1
                            )
    
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    
    metrics = {
        "n_rows_used": int(len(sub)),
        "complete_cases_only": complete_cases_only,
        "holdout_MAE": float(mean_absolute_error(y_test, preds)),
        "holdout_RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
        "holdout_R2": float(r2_score(y_test, preds)),
        "cv_R2_mean": float(cv_res["test_r2"].mean()),
        "cv_R2_std": float(cv_res["test_r2"].std()),
        "cv_MAE_mean": float(-cv_res["test_neg_mean_absolute_error"].mean()),
        "cv_RMSE_mean": float(-cv_res["test_neg_root_mean_squared_error"].mean()),
    }
    
    perm = permutation_importance(
        model, x_test, y_test, n_repeats=20, random_state=random_state, scoring="r2", n_jobs = -1
                                  )
    
    imp_df = (
        pd.DataFrame({
            "determinant": feature_cols,
            "gini_importance": model.named_steps["rf"].feature_importances_,
            "perm_r2_drop_mean": perm.importances_mean,
            "perm_r2_drop_std": perm.importances_std,
        })
        .sort_values("perm_r2_drop_mean", ascending=False)
        .reset_index(drop=True)
    )
    
    return model, metrics, imp_df
    
# ------------------------------------------------------------------------------
# Longitudinal analysis
    
def simd_diff_align(
        simd2016: pd.DataFrame,
        simd2020: pd.DataFrame,
        target_col: str = "Attainment",
        exclusion_cols: list[str] | None = None,
        focus_cols: list[str] | None = None
                       ):
    
    feats_16 = set(get_feat_cols(simd2016, target_col, exclusion_cols, focus_cols))
    feats_20 = set(get_feat_cols(simd2020, target_col, exclusion_cols, focus_cols))
    common_feats = sorted(feats_16.intersection(feats_20))
    
    meta_cols = ["Intermediate_Zone", "Council_area"]
    
    modified_16 = (
        simd2016[["Data_Zone", target_col] + common_feats]
        .dropna(subset=["Data_Zone", target_col])
        .drop_duplicates("Data_Zone")
        .set_index("Data_Zone")
                   )
    modified_20 = (
        simd2020[["Data_Zone", target_col] + meta_cols + common_feats]
        .dropna(subset=["Data_Zone", target_col])
        .drop_duplicates("Data_Zone")
        .set_index("Data_Zone")
               )
    
    # Join data zones on index
    both_index = modified_16.index.intersection(modified_20.index)
    print(
        f"Matched Data_Zones: {len(both_index)} "
        f"(dropped {len(modified_16) - len(both_index)} from 2016, "
        f"{len(modified_20) - len(both_index)} from 2020)"
    )
    return modified_16.loc[both_index], modified_20.loc[both_index], common_feats
    
def run_longitudinal_study(
        simd2016: pd.DataFrame,
        simd2020: pd.DataFrame,
        target_col: str = "Attainment",
        exclusion_cols: list[str] | None = None,
        focus_cols: list[str] | None = None,
        random_state: int = 42
                           ):
    # 1. Pure change on change differences (Delta x -> Delta attainment)
        # That is change in values verse any possible change in attainment
        # Does a change in determinant correlate with change in attainment
    # 2. Complete case change on change for sensitivity checking
        # Do missign values change the result
    # 3. Baseline controlled change (2016 attainment + Delta x -> Delta attainment)
        # Do changes matter based on where they start from
    # 4. Full Baseline change (2016 attainment + 2016 X + Delta x -> Delta attainment)
    
    m16, m20, common_feats = simd_diff_align(simd2016, simd2020, target_col, exclusion_cols, focus_cols)
    
    # DataFrame of differences
    delta_df = pd.DataFrame(index=m16.index)
    for col in common_feats:
        delta_df[f"delta_{col}"] = m20[col] - m16[col]
    delta_df["delta_target"] = m20[target_col] - m16[target_col]
    
    # 1. Pure change on change
    
    model_pure, metrics_pure, imp_pure = analyse_simd(
            delta_df.reset_index(),
            target_col = "delta_target",
            exclusion_cols = ["Data_Zone"],
                                                      )
    
    corr_delta_y = (
        delta_df.drop(columns=["delta_target"])
        .corrwith(delta_df["delta_target"], method="spearman")
        .rename("spearman_r_with_delta_y")
        .reset_index()
        .rename(columns={"index": "determinant"})
                    )
    imp_pure = imp_pure.merge(corr_delta_y, on="determinant", how="left")
    
    # 2. Complete case sensitivity checking
    
    _, metrics_cc, imp_cc = analyse_simd(
            delta_df.reset_index(),
            target_col = "delta_target",
            exclusion_cols = ["Data_Zone"],
            complete_cases_only = True
                                        )
                                        
    # 3. Basline controlled Change
    
    base_target_df = delta_df.copy()
    base_target_df[f"base16_{target_col}"] = m16[target_col]
    _, metrics_base_y, imp_base_y = analyse_simd(
            base_target_df.reset_index(),
            target_col = "delta_target",
            exclusion_cols = ["Data_Zone"],
                                                  )

    # 4. Full starting levels + changes
    
    full_df = base_target_df.copy()
    for col in common_feats:
        full_df[f"base16_{col}"] = m16[col]
    _, metrics_full, imp_full = analyse_simd(
            full_df.reset_index(),
            target_col = "delta_target",
            exclusion_cols = ["Data_Zone"],
                                             )

    comparison = pd.DataFrame(
        [
            {"model": "1_pure_delta_x_to_delta_y", **metrics_pure},
            {"model": "2_complete_case_delta_x", **metrics_cc},
            {"model": "3_delta_x_plus_2016_attainment", **metrics_base_y},
            {"model": "4_x_plus_all_2016_levels", **metrics_full},
        ]
                              )
    
    return {
        "m16": m16,
        "m20": m20,
        "delta_df": delta_df,
        "common_feats": common_feats,
        "comparison": comparison,
        "imp_pure": imp_pure,
        "imp_cc": imp_cc,
        "imp_base_y": imp_base_y,
        "imp_full": imp_full
            }

# ------------------------------------------------------------------------------
# Threshold shift analysis
    
def analyse_bottom_quintiles(
        m16: pd.DataFrame,
        m20: pd.DataFrame,
        delta_df: pd.DataFrame,
        target_col: str = "Attainment",
        quintile_cutoff: float = 0.20,
        random_state: int = 42
                             ):
        
    # Looks at model movement into and out of lower quintiles between years
    # consider technical guidance about analysing transitions between thresholds
    
    q16 = m16[target_col].quantile(quintile_cutoff)
    q20 = m20[target_col].quantile(quintile_cutoff)
    
    low_16 = m16[target_col] <= q16
    low_20 = m20[target_col] <= q20
    
    transition = pd.Series("Stayed_above_bottom_20%", index=m16.index)
    transition[low_16 & low_20] = "Persistently_bottom_20%"
    transition[low_16 & ~low_20] = "Escaped_bottom_20%"
    transition[~low_16 & low_20] = "Entered_bottom_20%"
    
    print("\n=== Bottom 20% Attainment Trajectory Counts (2016 -> 2020) ===")
    print(transition.value_counts())
    
    # Binary classification of data zones that started in bottom 20
    # Can changes in determinatnts predict escpae from lower 20%
    
    started_low_idx = m16.index[low_16]
    y_escape = (~low_20.loc[started_low_idx]).astype(int)
    delta_cols = [c for c in delta_df.columns if c.startswith("delta_") and c != "delta_target"]
    x_escape = delta_df.loc[started_low_idx, delta_cols]
    
    x_train, x_test, y_train, y_test = train_test_split(
        x_escape, y_escape, test_size = 0.25, stratify = y_escape, random_state = random_state
                                                        )
                                                        
    clf = Pipeline([
            ("imputer", SimpleImputer(strategy = "median")),
            ("rf", RandomForestClassifier(
                n_estimators = 500, class_weight = "balanced", random_state = random_state, n_jobs = -1
                                          )),
                  ])
    clf.fit(x_train, y_train)
    probs = clf.predict_proba(x_test)[:, 1]
    preds = clf.predict(x_test)
    
    perm = permutation_importance(
        clf, x_test, y_test, n_repeats = 20, random_state = random_state, scoring = "roc_auc", n_jobs = -1
                                  )
    escape_imp = (
        pd.DataFrame({
            "determinant": delta_cols,
            "perm_auc_drop_mean": perm.importances_mean,
            "perm_auuc_drop_std": perm.importances_std
                     })
            .sort_values("perm_auc_drop_mean", ascending = False)
            .reset_index(drop = True)
                  )
    clf_metrics = {
        "n_started_bottom_20pct": int(len(started_low_idx)),
        "escape_rate": float(y_escape.mean()),
        "holdout_ROC_AUC": float(roc_auc_score(y_test, probs)),
        "holdout_F1": float(f1_score(y_test, preds)),
                   }
    return transition, clf_metrics, escape_imp

# ------------------------------------------------------------------------------
# council breakdowns

def council_area_summary(
    simd2020: pd.DataFrame,
    m16: pd.DataFrame,
    m20: pd.DataFrame,
    target_col: str = "Attainment",
                        ) -> pd.DataFrame:
                        
    if "Council_area" not in m20.columns:
        return pd.DataFrame()

    df_c = pd.DataFrame({
        "Council_area": m20["Council_area"],
        "att_2016": m16[target_col],
        "att_2020": m20[target_col],
        "delta_att": m20[target_col] - m16[target_col],
        "uni_2020": m20["University"] if "University" in m20.columns else np.nan,
        "income_2020": m20["Income_rate"] if "Income_rate" in m20.columns else np.nan,
    })

    summary = (
        df_c.groupby("Council_area", as_index=False)
        .agg(
            n_datazones=("att_2020", "count"),
            att_2016_mean=("att_2016", "mean"),
            att_2020_mean=("att_2020", "mean"),
            delta_att_mean=("delta_att", "mean"),
            delta_att_std=("delta_att", "std"),
            uni_2020_mean=("uni_2020", "mean"),
            income_2020_mean=("income_2020", "mean"),
        )
        .sort_values("att_2020_mean", ascending=False)
        .reset_index(drop=True)
    )
    return summary

if __name__ == "__main__":
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    simd2020 = read_simd_data("SIMD_2020/SIMD+2020v2+-+indicators.xlsx")
    simd2016 = read_simd_data("SIMD_2016/simd_2016_indicators.xlsx")

    # 1. Audit missingness / suppression
    na_16 = eval_missing_vals(simd2016, "SIMD 2016")
    na_20 = eval_missing_vals(simd2020, "SIMD 2020")

    # 2. Cross-sectional models (2020 & 2016)
    _, metrics_2020, imp_2020 = analyse_simd(simd2020, target_col="Attainment")
    _, metrics_2016, imp_2016 = analyse_simd(simd2016, target_col="Attainment")

    print("\n=== Cross-Sectional SIMD 2020 Metrics ===")
    print(json.dumps(metrics_2020, indent=2))
    print(imp_2020.head(12).to_string(index=False))

    print("\n=== Cross-Sectional SIMD 2016 Metrics ===")
    print(json.dumps(metrics_2016, indent=2))
    print(imp_2016.head(12).to_string(index=False))

    # 3. Longitudinal suite & ablation
    long_res = run_longitudinal_study(simd2016, simd2020, target_col="Attainment")
    print("\n=== Longitudinal Model Comparison (2016 -> 2020) ===")
    print(long_res["comparison"].to_string(index=False))

    print("\n=== Top Determinants: Pure Delta Model ===")
    print(long_res["imp_pure"].head(12).to_string(index=False))

    print("\n=== Top Determinants: Baseline-Controlled Delta Model ===")
    print(long_res["imp_base_y"].head(12).to_string(index=False))
    
    # 4. Bottom 20% trajectory & escape analysis
    transitions, escape_metrics, escape_imp = analyse_bottom_quintiles(
        long_res["m16"], long_res["m20"], long_res["delta_df"], target_col="Attainment"
    )
    print("\n=== Escaping Bottom 20% Attainment Classifier Metrics ===")
    print(json.dumps(escape_metrics, indent=2))
    print(escape_imp.head(10).to_string(index=False))

    # 5. Council area summary
    council_df = council_area_summary(simd2020, long_res["m16"], long_res["m20"])
    print("\n=== Top & Bottom Local Authorities by 2020 Attainment ===")
    print(council_df.head(5).to_string(index=False))
    print(council_df.tail(5).to_string(index=False))

    # 6. Export tables & metrics for dissertation write-up
    imp_2020.to_csv(out_dir / "imp_2020_cross_sectional.csv", index=False)
    imp_2016.to_csv(out_dir / "imp_2016_cross_sectional.csv", index=False)
    long_res["comparison"].to_csv(out_dir / "longitudinal_model_comparison.csv", index=False)
    long_res["imp_pure"].to_csv(out_dir / "imp_longitudinal_pure_delta.csv", index=False)
    long_res["imp_base_y"].to_csv(out_dir / "imp_longitudinal_baseline_controlled.csv", index=False)
    escape_imp.to_csv(out_dir / "imp_escape_bottom_20pct.csv", index=False)
    council_df.to_csv(out_dir / "council_area_attainment_summary.csv", index=False)

    with open(out_dir / "summary_metrics.json", "w") as f:
        json.dump(
            {
                "cross_sectional_2020": metrics_2020,
                "cross_sectional_2016": metrics_2016,
                "bottom_20pct_escape": escape_metrics,
            },
            f,
            indent=2,
        )
    print(f"\nAll tables and metrics saved to {out_dir.resolve()}")
