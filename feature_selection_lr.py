"""Logistic regression: PFI and model-based feature ranking.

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
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.base import clone

    # Original random seed and analysis settings.
    RANDOM_STATE = 42

    N_OUTER_SPLITS = 5
    N_INNER_SPLITS = 5
    N_PFI_SPLITS   = 5

    N_REPEATS_PFI  = 30
    TOP_N          = 30

    OUT_XLSX = output_dir / "PFI_LR_L1_L2_EN_5fold_LEAKAGE_FREE.xlsx"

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

    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            solver="saga",
            max_iter=20000,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ))
    ])

    param_grid = [

        {
            "lr__penalty": ["l2"],
            "lr__C": [0.03, 0.1, 0.3, 1.0, 3.0]
        },

        {
            "lr__penalty": ["l1"],
            "lr__C": [0.03, 0.1, 0.3, 1.0, 3.0]
        },

        {
            "lr__penalty": ["elasticnet"],
            "lr__C": [0.03, 0.1, 0.3, 1.0, 3.0],
            "lr__l1_ratio": [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
        }
    ]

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
            estimator=clone(base_pipe),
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
        for k, (i_tr, i_val) in enumerate(pfi_cv_template.split(X_tr, y_tr), start=1):
            X_inner_tr = X_tr.iloc[i_tr]
            y_inner_tr = y_tr.iloc[i_tr]
            X_inner_val = X_tr.iloc[i_val]
            y_inner_val = y_tr.iloc[i_val]

            pipe_k = clone(base_pipe).set_params(**best_params)
            pipe_k.fit(X_inner_tr, y_inner_tr)

            r = permutation_importance(
                pipe_k,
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
            "importance_mean_trainPFI": ranked_mean,
            "importance_sd_trainPFI": ranked_sd,
            "rank": np.arange(1, len(feature_names) + 1),
            "selected_topN": np.isin(ranked_features, top_features)
        })
        fold_tables.append(fold_df)

        pfi_long_all_folds.append(pd.DataFrame({
            "fold": fold,
            "feature": feature_names,
            "importance_mean_trainPFI": imp_mean
        }))

        best_lr_final = clone(base_pipe).set_params(**best_params)
        best_lr_final.fit(X_tr[top_features], y_tr)

        y_proba = best_lr_final.predict_proba(X_te[top_features])[:, 1]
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

    print("\n=== LR Nested CV Test AUC Summary (Top-N selected within train) ===")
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
            importance_mean_trainPFI=("importance_mean_trainPFI", "mean"),
            importance_sd_trainPFI=("importance_mean_trainPFI", lambda s: float(np.std(s, ddof=1))),
            fold_count=("fold", "nunique")
        )
        .sort_values("importance_mean_trainPFI", ascending=False)
    )
    pfi_summary["rank"] = np.arange(1, len(pfi_summary) + 1)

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
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.base import clone

    # Original random seed and analysis settings.
    RANDOM_STATE = 42

    N_OUTER_SPLITS = 5
    N_INNER_SPLITS = 5
    N_FS_SPLITS    = 5

    TOP_N          = 30
    MAX_ITER       = 20000

    OUT_XLSX = output_dir / "FS_LR_5fold_LEAKAGE_FREE.xlsx"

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

    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            solver="saga",
            max_iter=MAX_ITER,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ))
    ])

    param_grid = [
        {
            "lr__penalty": ["l2"],
            "lr__C": np.logspace(-3, 3, 10)
        },
        {
            "lr__penalty": ["l1"],
            "lr__C": np.logspace(-3, 3, 10)
        },
        {
            "lr__penalty": ["elasticnet"],
            "lr__C": np.logspace(-3, 3, 10),
            "lr__l1_ratio": np.linspace(0.1, 0.9, 9)
        }
    ]

    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fs_cv_template = StratifiedKFold(n_splits=N_FS_SPLITS, shuffle=True, random_state=RANDOM_STATE + 1)

    auc_list = []
    fold_tables = []
    selected_per_fold = []
    coef_long_all_folds = []
    best_params_per_fold = []

    # Outer stratified cross-validation.
    for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        # Tune model hyperparameters within the outer training partition.
        grid = GridSearchCV(
            estimator=clone(base_pipe),
            param_grid=param_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            verbose=0
        )
        grid.fit(X_tr, y_tr)
        best_params = grid.best_params_
        best_params_per_fold.append({"fold": fold, **best_params})

        coef_matrix = []

        # Estimate feature importance within the outer training partition.
        for k, (i_tr, i_val) in enumerate(fs_cv_template.split(X_tr, y_tr), start=1):
            X_inner_tr = X_tr.iloc[i_tr]
            y_inner_tr = y_tr.iloc[i_tr]

            pipe_k = clone(base_pipe).set_params(**best_params)
            pipe_k.fit(X_inner_tr, y_inner_tr)

            lr_model = pipe_k.named_steps["lr"]
            coefs = lr_model.coef_.ravel()
            coef_matrix.append(np.abs(coefs))

        coef_matrix = np.vstack(coef_matrix)
        imp_mean = coef_matrix.mean(axis=0)
        imp_sd   = coef_matrix.std(axis=0, ddof=1)

        sorted_idx = np.argsort(imp_mean)[::-1]
        ranked_features = feature_names[sorted_idx]
        ranked_mean = imp_mean[sorted_idx]
        ranked_sd   = imp_sd[sorted_idx]

        top_idx = sorted_idx[:TOP_N]
        top_features = feature_names[top_idx].tolist()
        selected_per_fold.append(top_features)

        fold_df = pd.DataFrame({
            "feature": ranked_features,
            "importance_mean_trainFS_abscoef": ranked_mean,
            "importance_sd_trainFS_abscoef": ranked_sd,
            "rank": np.arange(1, len(feature_names) + 1),
            "selected_topN": np.isin(ranked_features, top_features)
        })
        fold_tables.append(fold_df)

        coef_long_all_folds.append(pd.DataFrame({
            "fold": fold,
            "feature": feature_names,
            "importance_mean_trainFS_abscoef": imp_mean
        }))

        best_lr_final = clone(base_pipe).set_params(**best_params)
        best_lr_final.fit(X_tr[top_features], y_tr)

        y_proba = best_lr_final.predict_proba(X_te[top_features])[:, 1]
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

    print("\n=== LR-FS Nested CV Test AUC Summary (Top-N selected within train) ===")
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

    coef_long = pd.concat(coef_long_all_folds, ignore_index=True)

    fs_summary = (
        coef_long
        .groupby("feature", as_index=False)
        .agg(
            importance_mean_trainFS_abscoef=("importance_mean_trainFS_abscoef", "mean"),
            importance_sd_trainFS_abscoef=("importance_mean_trainFS_abscoef", lambda s: float(np.std(s, ddof=1))),
            fold_count=("fold", "nunique")
        )
        .sort_values("importance_mean_trainFS_abscoef", ascending=False)
    )
    fs_summary["rank"] = np.arange(1, len(fs_summary) + 1)

    best_params_df = pd.DataFrame(best_params_per_fold)

    print("\nTop 10 features (mean absolute LR coefficient across training-set CV folds):")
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
