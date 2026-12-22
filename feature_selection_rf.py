"""Random forest: PFI and model-based feature ranking.

Standalone transcription of the supplied analysis notebook.
Both importance-ranking branches in this file use outer-training data for importance estimation.
Legacy output names are preserved for compatibility with Borda aggregation.
See FEATURE_SELECTION_NOTES.md for methodological limitations.
"""

import argparse
from pathlib import Path

def run_pfi(input_path, output_dir):
    """Run the original permutation-based feature ranking."""
    import pandas as pd
    import numpy as np

    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.base import clone

    # Original random seed and analysis settings.
    RANDOM_STATE = 42

    N_OUTER_SPLITS = 5
    N_INNER_SPLITS = 5
    N_PFI_SPLITS   = 5

    N_REPEATS_PFI = 30
    TOP_N = 30

    OUT_XLSX = output_dir / "PFI_RF_5fold_LEAKAGE_FREE.xlsx"

    # Load the radiomic feature matrix and RSI labels.
    df = pd.read_excel(input_path)
    df = df.loc[:, ~df.columns.str.contains("Unnamed", case=False, na=False)]

    if "label" not in df.columns:
        raise ValueError("The input workbook has no 'label' column.")

    X = df.drop(columns=["label"])
    y = df["label"].astype(int)
    feature_names = np.array(X.columns)

    if y.nunique() != 2:
        raise ValueError("The label must be binary (0/1 expected).")
    if X.shape[1] == 0:
        raise ValueError("No feature columns found (X is empty).")

    print(f"Data: n={X.shape[0]} samples, p={X.shape[1]} feature")

    param_grid = {
        "n_estimators": [300, 600, 1200, 1500],
        "max_depth": [None, 20, 40, 60],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced"],
        "bootstrap": [True]
    }

    base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    pfi_cv_template = StratifiedKFold(n_splits=N_PFI_SPLITS, shuffle=True, random_state=RANDOM_STATE + 1)

    auc_list = []
    fold_tables = []
    selected_per_fold = []
    pfi_long_all_folds = []

    best_params_per_fold = []

    # Outer stratified cross-validation.
    for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        # Tune model hyperparameters within the outer training partition.
        grid = GridSearchCV(
            estimator=clone(base_rf),
            param_grid=param_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            verbose=0
        )
        grid.fit(X_tr, y_tr)
        best_params = grid.best_params_
        best_params_per_fold.append({"fold": fold, **best_params})

        importances_matrix = []

        # Estimate feature importance within the outer training partition.
        for pfi_k, (inner_tr_idx, inner_val_idx) in enumerate(pfi_cv_template.split(X_tr, y_tr), start=1):
            X_inner_tr = X_tr.iloc[inner_tr_idx]
            y_inner_tr = y_tr.iloc[inner_tr_idx]
            X_inner_val = X_tr.iloc[inner_val_idx]
            y_inner_val = y_tr.iloc[inner_val_idx]

            rf_k = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
            rf_k.fit(X_inner_tr, y_inner_tr)

            r = permutation_importance(
                rf_k,
                X_inner_val,
                y_inner_val,
                n_repeats=N_REPEATS_PFI,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                scoring="roc_auc"
            )
            importances_matrix.append(r.importances_mean)

        importances_matrix = np.vstack(importances_matrix)

        imp_mean = importances_matrix.mean(axis=0)
        imp_sd   = importances_matrix.std(axis=0, ddof=1)

        sorted_idx = np.argsort(imp_mean)[::-1]
        ranked_features = feature_names[sorted_idx]
        ranked_mean = imp_mean[sorted_idx]
        ranked_sd   = imp_sd[sorted_idx]

        top_idx = sorted_idx[:TOP_N]
        top_features = feature_names[top_idx].tolist()
        selected_per_fold.append(top_features)

        fold_df = pd.DataFrame({
            "feature": ranked_features,
            "importance_mean_trainCV": ranked_mean,
            "importance_sd_trainCV": ranked_sd,
            "rank": np.arange(1, len(feature_names) + 1),
            "selected_topN": np.isin(ranked_features, top_features)
        })
        fold_tables.append(fold_df)

        pfi_long_all_folds.append(pd.DataFrame({
            "fold": fold,
            "feature": feature_names,
            "importance_mean_trainCV": imp_mean
        }))

        best_rf_final = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
        best_rf_final.fit(X_tr[top_features], y_tr)

        y_proba = best_rf_final.predict_proba(X_te[top_features])[:, 1]
        fold_auc = roc_auc_score(y_te, y_proba)
        auc_list.append(fold_auc)

        print(f"[Fold {fold}] Test AUC (Top-{TOP_N}) = {fold_auc:.3f} | Best params: {best_params}")

    # Summarize outer-fold AUC values.
    auc_mean = float(np.mean(auc_list))
    auc_sd   = float(np.std(auc_list, ddof=1))

    auc_summary = pd.DataFrame({
        "fold": list(range(1, N_OUTER_SPLITS + 1)),
        "test_auc_topN": auc_list
    })
    auc_summary.loc[len(auc_summary)] = ["MEAN±SD", f"{auc_mean:.3f} ± {auc_sd:.3f}"]

    print("\n=== RF Nested CV Test AUC Summary (Top-N selected within train) ===")
    print(f"AUC = {auc_mean:.3f} ± {auc_sd:.3f}")

    all_selected = [f for fold_list in selected_per_fold for f in fold_list]
    stability = (
        pd.Series(all_selected)
        .value_counts()
        .rename_axis("feature")
        .reset_index(name="selected_in_folds")
    )
    stability["selection_rate"] = stability["selected_in_folds"] / N_OUTER_SPLITS
    stability = stability.sort_values(["selected_in_folds", "feature"], ascending=[False, True])

    pfi_long = pd.concat(pfi_long_all_folds, ignore_index=True)

    pfi_summary = (
        pfi_long
        .groupby("feature", as_index=False)
        .agg(
            importance_mean_trainCV=("importance_mean_trainCV", "mean"),
            importance_sd_trainCV=("importance_mean_trainCV", lambda s: float(np.std(s, ddof=1))),
            fold_count=("fold", "nunique")
        )
        .sort_values("importance_mean_trainCV", ascending=False)
    )
    pfi_summary["rank"] = np.arange(1, len(pfi_summary) + 1)

    print("\nTop 10 features (mean PFI across training-set CV folds):")
    print(pfi_summary.head(10))

    best_params_df = pd.DataFrame(best_params_per_fold)

    # Export fold-specific rankings and original summary sheets.
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:

        for fold in range(1, N_OUTER_SPLITS + 1):
            fold_tables[fold - 1].to_excel(writer, sheet_name=f"Fold_{fold}", index=False)

        stability.to_excel(writer, sheet_name="Selected_Stability", index=False)
        auc_summary.to_excel(writer, sheet_name="AUC_Summary", index=False)
        pfi_summary.to_excel(writer, sheet_name="CV_Mean_Summary", index=False)
        best_params_df.to_excel(writer, sheet_name="Best_Params", index=False)

    print(f"\nExcel saved: {OUT_XLSX}")
    print("Sheets: Fold_1..Fold_5 + Selected_Stability + AUC_Summary + CV_Mean_Summary + Best_Params")


def run_fs(input_path, output_dir):
    """Run the original model-based feature ranking."""
    import pandas as pd
    import numpy as np

    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.base import clone

    # Original random seed and analysis settings.
    RANDOM_STATE = 42

    N_OUTER_SPLITS = 5
    N_INNER_SPLITS = 5
    N_FS_SPLITS    = 5

    TOP_N = 30

    OUT_XLSX = output_dir / "FS_RF_5fold_LEAKAGE_FREE.xlsx"

    # Load the radiomic feature matrix and RSI labels.
    df = pd.read_excel(input_path)
    df = df.loc[:, ~df.columns.str.contains("Unnamed", case=False, na=False)]

    if "label" not in df.columns:
        raise ValueError("The input workbook has no 'label' column.")

    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    feature_names = np.array(X.columns)

    if y.nunique() != 2:
        raise ValueError("The label must be binary (0/1 expected).")

    print(f"Data: n={X.shape[0]} samples, p={X.shape[1]} feature")

    param_grid = {
        "n_estimators": [300, 600, 1200, 1500],
        "max_depth": [None, 20, 40, 60],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced"]
    }

    base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fs_cv_template = StratifiedKFold(n_splits=N_FS_SPLITS, shuffle=True, random_state=RANDOM_STATE + 1)

    auc_list = []
    fold_tables = []
    selected_per_fold = []
    imp_long_all_folds = []
    best_params_per_fold = []

    # Outer stratified cross-validation.
    for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        # Tune model hyperparameters within the outer training partition.
        grid = GridSearchCV(
            estimator=clone(base_rf),
            param_grid=param_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            verbose=0
        )
        grid.fit(X_tr, y_tr)
        best_params = grid.best_params_
        best_params_per_fold.append({"fold": fold, **best_params})

        importances_matrix = []

        # Estimate feature importance within the outer training partition.
        for k, (i_tr, i_val) in enumerate(fs_cv_template.split(X_tr, y_tr), start=1):
            X_inner_tr = X_tr.iloc[i_tr]
            y_inner_tr = y_tr.iloc[i_tr]

            rf_k = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
            rf_k.fit(X_inner_tr, y_inner_tr)

            importances_matrix.append(rf_k.feature_importances_)

        importances_matrix = np.vstack(importances_matrix)
        imp_mean = importances_matrix.mean(axis=0)
        imp_sd   = importances_matrix.std(axis=0, ddof=1)

        sorted_idx = np.argsort(imp_mean)[::-1]
        ranked_features = feature_names[sorted_idx]
        ranked_mean = imp_mean[sorted_idx]
        ranked_sd   = imp_sd[sorted_idx]

        top_idx = sorted_idx[:TOP_N]
        top_features = feature_names[top_idx].tolist()
        selected_per_fold.append(top_features)

        fold_df = pd.DataFrame({
            "feature": ranked_features,
            "importance_mean_trainFS": ranked_mean,
            "importance_sd_trainFS": ranked_sd,
            "rank": np.arange(1, len(feature_names) + 1),
            "selected_topN": np.isin(ranked_features, top_features)
        })
        fold_tables.append(fold_df)

        imp_long_all_folds.append(pd.DataFrame({
            "fold": fold,
            "feature": feature_names,
            "importance_mean_trainFS": imp_mean
        }))

        best_rf_final = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
        best_rf_final.fit(X_tr[top_features], y_tr)

        y_proba = best_rf_final.predict_proba(X_te[top_features])[:, 1]
        fold_auc = roc_auc_score(y_te, y_proba)
        auc_list.append(fold_auc)

        print(f"[Fold {fold}] Test AUC (Top-{TOP_N}) = {fold_auc:.3f} | Best params: {best_params}")

    # Summarize outer-fold AUC values.
    auc_mean = float(np.mean(auc_list))
    auc_sd   = float(np.std(auc_list, ddof=1))

    auc_summary = pd.DataFrame({
        "fold": list(range(1, N_OUTER_SPLITS + 1)),
        "test_auc_topN": auc_list
    })
    auc_summary.loc[len(auc_summary)] = ["MEAN±SD", f"{auc_mean:.3f} ± {auc_sd:.3f}"]

    print("\n=== RF-FS Nested CV Test AUC Summary (Top-N selected within train) ===")
    print(f"AUC = {auc_mean:.3f} ± {auc_sd:.3f}")

    all_selected = [f for fold_list in selected_per_fold for f in fold_list]
    stability = (
        pd.Series(all_selected)
        .value_counts()
        .rename_axis("feature")
        .reset_index(name="selected_in_folds")
    )
    stability["selection_rate"] = stability["selected_in_folds"] / N_OUTER_SPLITS
    stability = stability.sort_values(["selected_in_folds", "feature"], ascending=[False, True])

    imp_long = pd.concat(imp_long_all_folds, ignore_index=True)
    fs_summary = (
        imp_long
        .groupby("feature", as_index=False)
        .agg(
            importance_mean_trainFS=("importance_mean_trainFS", "mean"),
            importance_sd_trainFS=("importance_mean_trainFS", lambda s: float(np.std(s, ddof=1))),
            fold_count=("fold", "nunique")
        )
        .sort_values("importance_mean_trainFS", ascending=False)
    )
    fs_summary["rank"] = np.arange(1, len(fs_summary) + 1)

    best_params_df = pd.DataFrame(best_params_per_fold)

    print("\nTop 10 features (mean RF importance across training-set CV folds):")
    print(fs_summary.head(10))

    # Export fold-specific rankings and original summary sheets.
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        for fold in range(1, N_OUTER_SPLITS + 1):
            fold_tables[fold - 1].to_excel(writer, sheet_name=f"Fold_{fold}", index=False)

        stability.to_excel(writer, sheet_name="Selected_Stability", index=False)
        auc_summary.to_excel(writer, sheet_name="AUC_Summary", index=False)
        fs_summary.to_excel(writer, sheet_name="CV_Mean_Summary", index=False)
        best_params_df.to_excel(writer, sheet_name="Best_Params", index=False)

    print(f"\nExcel saved: {OUT_XLSX}")
    print("Sheets: Fold_1..Fold_5 + Selected_Stability + AUC_Summary + CV_Mean_Summary + Best_Params")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("radiomics_1316.xlsx"),
                        help="Input Excel feature matrix with binary label column.")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Directory for fold-level ranking workbooks.")
    parser.add_argument("--method", choices=("pfi", "fs", "both"), default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.method in ("pfi", "both"):
        run_pfi(args.input, args.output_dir)
    if args.method in ("fs", "both"):
        run_fs(args.input, args.output_dir)


if __name__ == "__main__":
    main()
