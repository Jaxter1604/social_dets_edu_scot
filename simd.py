import pandas as pd
import matplotlib as plt
from plotnine import *
import numpy as np
import re
import collections
from skimage import *
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from transformers import AutoTokenizer, pipeline, AutoModel
import torch
import re
from thefuzz import process
import polars as pl

def read_simd_data(fp: str) -> pd.DataFrame:
    df = pd.read_excel(fp, sheet_name=2)
    id_cols = {"Data_Zone", "Intermediate_Zone", "Council_area"}
    for col in df.columns:
        if col not in id_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def analyse_simd(
        df: pd.DataFrame,
        target_col: str = "Attainment",
        exclusion_cols: list[str] | None = None,
        focus_cols: list[str] | None = None,
        split_size: float = 0.2,
        random_state: float = 42
        ):
        
    default_exclusion = {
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
        "Attendance" if target_col == "Attainment" else "Attainment",
    }
    if exclusion_cols:
        default_exclusion.update(exclusion_cols)
        
    feature_cols = [c for c in df.columns if c not in default_exclusion and c!= target_col]
    
    sub = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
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
    
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    
    metrics = {
        "n_rows_used": len(sub),
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "R2": r2_score(y_test, preds),
    }
    
    perm = permutation_importance(
        model, x_test, y_test, n_repeats=20, random_state=random_state, scoring="r2"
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
    
def simd_diff_analysis(
        simd2016: pd.DataFrame,
        simd2020: pd.DataFrame,
        target_col: str = "Attainment",
        exclusion_cols: list[str] | None = None
                       ):
    
    default_exclusion = {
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
        "Attendance" if target_col == "Attainment" else "Attainment",
    }
    if exclusion_cols:
        default_exclusion.update(exclusion_cols)
        
    common_feats = [c for c in simd2020.columns if c in simd2016.columns and c not in default_exclusion and c != target_col]
    
    modified_16 = (
        simd2016[["Data_Zone", target_col] + common_feats]
        .dropna(subset=["Data_Zone", target_col])
        .drop_duplicates("Data_Zone")
        .set_index("Data_Zone")
                   )
    modified_20 = (
        simd2020[["Data_Zone", target_col] + common_feats]
        .dropna(subset=["Data_Zone", target_col])
        .drop_duplicates("Data_Zone")
        .set_index("Data_Zone")
               )
    
    both_index = modified_16.index.intersection(modified_20.index)
    modified_16, modified_20 = modified_16.loc[both_index], modified_20.loc[both_index]
    
    delta_df = pd.DataFrame(index=both_index)
    for col in common_feats:
        delta_df[f"delta_{col}"] = modified_20[col] - modified_16[col]
    delta_df["delta_target"] = modified_20[target_col] - modified_16[target_col]
    
    delta_model, delta_metrics, delta_imp = analyse_simd(
        delta_df.reset_index(),
        target_col="delta_target",
        exclusion_cols = ["index"]
                                                        )
                                                        
    corr_delta_y = (
        delta_df.drop(columns=["delta_target"])
        .corrwith(delta_df["delta_target"], method="spearman")
        .rename("spearman_r_with_delta_y")
        .reset_index()
        .rename(columns={"index": "determinant"})
                    )
    summary = delta_imp.merge(corr_delta_y, on="determinant", how="left")
    return delta_model, delta_metrics, summary, modified_16, modified_20

simd2020 = read_simd_data("SIMD_2020/SIMD+2020v2+-+indicators.xlsx")
rf_model, rf_metrics, rf_imp = analyse_simd(simd2020, target_col="Attainment")
print("SIMD 2020 Analysis")
print(rf_metrics)
print(rf_imp.head(12))

print("------")

simd2016 = read_simd_data("SIMD_2016/simd_2016_indicators.xlsx")
print("SIMD 2016 Analysis")
rf_model, rf_metrics, rf_imp = analyse_simd(simd2016, target_col="Attainment")
print(rf_metrics)
print(rf_imp.head(12))

delta_model, delta_metrics, summary, m16, m20 = simd_diff_analysis(
    simd2016, simd2020, target_col="Attainment"
)

delta_y = m20["Attainment"] - m16["Attainment"]

print("=== 1. Change-on-Change Model Metrics (Delta X -> Delta Attainment) ===")
for k, v in delta_metrics.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
print(f"delta_target std: {delta_y.std():.4f}, median: {delta_y.median():.4f}")

print("\n=== 2. Attainment 2016 vs 2020 Summary ===")
print(
    pd.DataFrame({
        "2016": m16["Attainment"].describe(),
        "2020": m20["Attainment"].describe(),
        "delta_2020_minus_2016": delta_y.describe(),
    }).round(3)
)

print("\n=== 3. Top Determinants of Attainment Change ===")
cols_to_show = [
    "determinant",
    "perm_r2_drop_mean",
    "perm_r2_drop_std",
    "gini_importance",
    "spearman_r_with_delta_y",
]
print(summary[cols_to_show].head(15).to_string(index=False))
