"""XGBoost: PFI and model-based feature ranking.

Standalone transcription of the supplied analysis notebook.
The original XGBoost PFI uses the outer test partition and computes class weighting from the full dataset.
This historical branch is retained only for traceability, not independent performance validation.
Legacy output names are preserved for compatibility with Borda aggregation.
See FEATURE_SELECTION_NOTES.md for methodological limitations.
"""

import argparse
from pathlib import Path

def run_pfi(input_path, output_dir):
    """Reproduce the original outer-test PFI analysis (legacy; not leakage-free)."""
    import numpy as np
    import pandas as pd

    from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, StratifiedShuffleSplit
    from sklearn.metrics import roc_auc_score
    from sklearn.inspection import permutation_importance

    from xgboost import XGBClassifier

    import warnings
    # Runtime warnings remain visible in this standalone script.

    # Original random seed and analysis settings.
    RANDOM_STATE = 42

    N_OUTER_SPLITS = 5
    N_INNER_SPLITS = 5
    N_PFI_SPLITS   = 5

    N_REPEATS_PFI = 30
    TOP_N = 30

    INPUT_XLSX = input_path
    OUTPUT_XLSX = output_dir / "PFI_XGB_5fold__LEAKAGE_FREE.xlsx"

    # Load the radiomic feature matrix and RSI labels.
    df = pd.read_excel(INPUT_XLSX)
    df = df.loc[:, ~df.columns.str.contains("Unnamed", na=False)]

    if "label" not in df.columns:
        raise ValueError("The input workbook has no 'label' column. Check the target column name.")

    y = df["label"].astype(int).values
    X = df.drop(columns=["label"])
    feature_names = X.columns.tolist()
    X_values = X.values

    pos = np.sum(y == 1)
    neg = np.sum(y == 0)
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        scale_pos_weight=scale_pos_weight
    )

    param_dist = {
        "n_estimators": np.arange(200, 1201, 100),
        "max_depth": np.arange(2, 9),
        "learning_rate": np.logspace(-3, -0.3, 10),
        "subsample": np.linspace(0.6, 1.0, 5),
        "colsample_bytree": np.linspace(0.6, 1.0, 5),
        "min_child_weight": np.arange(1, 11),
        "gamma": np.linspace(0, 5, 11),
        "reg_alpha": np.logspace(-6, 1, 8),
        "reg_lambda": np.logspace(-3, 2, 8),
    }

    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fold_tables = []
    summary_rows = []

    # Outer stratified cross-validation.
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X_values, y), start=1):
        X_train, y_train = X_values[train_idx], y[train_idx]
        X_test,  y_test  = X_values[test_idx],  y[test_idx]

        inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

        # Tune model hyperparameters within the outer training partition.
        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_dist,
            n_iter=80,
            scoring="roc_auc",
            cv=inner_cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        best_model.fit(X_train, y_train)

        proba_test = best_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba_test)

        rng = np.random.RandomState(RANDOM_STATE + fold_idx)

        # LEGACY: this PFI step uses the outer test partition; not suitable for independent feature selection.
        sss = StratifiedShuffleSplit(
            n_splits=N_PFI_SPLITS,
            test_size=0.5,
            random_state=RANDOM_STATE + fold_idx
        )

        importances_all = []

        for split_id, (a_idx, b_idx) in enumerate(sss.split(X_test, y_test), start=1):
            X_a, y_a = X_test[a_idx], y_test[a_idx]

            pi = permutation_importance(
                best_model,
                X_a,
                y_a,
                scoring="roc_auc",
                n_repeats=N_REPEATS_PFI,
                random_state=rng,
                n_jobs=-1
            )

            importances_all.append(pi.importances_mean)

        importances_all = np.vstack(importances_all)
        mean_importance = importances_all.mean(axis=0)
        std_importance  = importances_all.std(axis=0)

        order = np.argsort(-mean_importance)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)

        fold_df = pd.DataFrame({
            "Feature": feature_names,
            "PFI_Mean": mean_importance,
            "PFI_Std": std_importance,
            "Rank": ranks
        }).sort_values("Rank").reset_index(drop=True)

        fold_df.insert(0, "Fold", fold_idx)
        fold_df.insert(1, "OuterTest_AUC", auc)

        fold_tables.append((f"Fold_{fold_idx}", fold_df))

        top_df = fold_df.head(TOP_N).copy()
        top_df["Fold"] = fold_idx
        summary_rows.append(top_df)

    all_top = pd.concat(summary_rows, ignore_index=True)

    cv_summary = (
        all_top.groupby("Feature", as_index=False)
        .agg(
            MeanRank=("Rank", "mean"),
            StdRank=("Rank", "std"),
            MeanPFI=("PFI_Mean", "mean"),
            StdPFI=("PFI_Mean", "std"),
            AppearCount=("Fold", "nunique")
        )
    )

    cv_summary = cv_summary.sort_values(["MeanRank", "MeanPFI"], ascending=[True, False]).reset_index(drop=True)

    cv_summary_top = cv_summary.head(TOP_N).copy()

    # Export fold-specific rankings and original summary sheets.
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:

        for sheet_name, fdf in fold_tables:
            fdf.to_excel(writer, sheet_name=sheet_name, index=False)

        cv_summary_top.to_excel(writer, sheet_name="CV_Mean_Summary", index=False)

    print(f"Saved: {OUTPUT_XLSX}")


def run_fs(input_path, output_dir):
    """Run the original model-based feature ranking."""
    import pandas as pd
    import numpy as np
    import re

    from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
    from sklearn.metrics import roc_auc_score

    from xgboost import XGBClassifier

    # Original random seed and analysis settings.
    RANDOM_STATE = 42

    N_OUTER_SPLITS = 5
    N_INNER_SPLITS = 5
    N_FS_SPLITS    = 5

    TOP_N          = 30
    N_ITER_TUNING  = 10

    OUT_XLSX = output_dir / "FS_XGB_5fold_LEAKAGE_FREE.xlsx"

    # Load the radiomic feature matrix and RSI labels.
    df = pd.read_excel(input_path)
    df = df.loc[:, ~df.columns.str.contains("Unnamed", case=False, na=False)]

    if "label" not in df.columns:
        raise ValueError("The input workbook has no 'label' column.")

    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    feature_names = np.array(X.columns)
    feature_to_idx = {f: i for i, f in enumerate(feature_names)}

    if y.nunique() != 2:
        raise ValueError("The label must be binary (0/1 expected).")

    print(f"Data: n={X.shape[0]} samples, p={X.shape[1]} feature")

    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fs_cv    = StratifiedKFold(n_splits=N_FS_SPLITS,    shuffle=True, random_state=RANDOM_STATE + 1)

    base_xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    param_dist = {
        "n_estimators": [300, 600],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5, 10],
        "gamma": [0, 0.5, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    }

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
        search = RandomizedSearchCV(
            estimator=base_xgb,
            param_distributions=param_dist,
            n_iter=N_ITER_TUNING,
            scoring="roc_auc",
            cv=inner_cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0
        )
        search.fit(X_tr, y_tr)
        best_params = search.best_params_
        best_params_per_fold.append({"fold": fold, **best_params})

        gain_matrix = []

        # Estimate feature importance within the outer training partition.
        for k, (i_tr, i_val) in enumerate(fs_cv.split(X_tr, y_tr), start=1):
            X_inner_tr = X_tr.iloc[i_tr]
            y_inner_tr = y_tr.iloc[i_tr]

            xgb_k = XGBClassifier(
                **best_params,
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
            xgb_k.fit(X_inner_tr, y_inner_tr)

            booster = xgb_k.get_booster()
            gain_dict = booster.get_score(importance_type="gain")

            gains = np.zeros(X.shape[1], dtype=float)

            for key, val in gain_dict.items():

                if isinstance(key, str) and re.fullmatch(r"f\d+", key):
                    idx = int(key[1:])
                    if 0 <= idx < len(gains):
                        gains[idx] = val
                else:

                    if key in feature_to_idx:
                        gains[feature_to_idx[key]] = val

            gain_matrix.append(gains)

        gain_matrix = np.vstack(gain_matrix)
        imp_mean = gain_matrix.mean(axis=0)
        imp_sd   = gain_matrix.std(axis=0, ddof=1)

        sorted_idx = np.argsort(imp_mean)[::-1]
        ranked_features = feature_names[sorted_idx]
        ranked_mean = imp_mean[sorted_idx]
        ranked_sd   = imp_sd[sorted_idx]

        top_features = ranked_features[:TOP_N].tolist()
        selected_per_fold.append(top_features)

        fold_df = pd.DataFrame({
            "feature": ranked_features,
            "importance_mean_trainFS_gain": ranked_mean,
            "importance_sd_trainFS_gain": ranked_sd,
            "rank": np.arange(1, len(feature_names) + 1),
            "selected_topN": np.isin(ranked_features, top_features)
        })
        fold_tables.append(fold_df)

        imp_long_all_folds.append(pd.DataFrame({
            "fold": fold,
            "feature": feature_names,
            "importance_mean_trainFS_gain": imp_mean
        }))

        best_xgb_final = XGBClassifier(
            **best_params,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        best_xgb_final.fit(X_tr[top_features], y_tr)

        y_proba = best_xgb_final.predict_proba(X_te[top_features])[:, 1]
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

    print("\n=== XGB-FS Nested CV Test AUC Summary (Top-N selected within train) ===")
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
            importance_mean_trainFS_gain=("importance_mean_trainFS_gain", "mean"),
            importance_sd_trainFS_gain=("importance_mean_trainFS_gain", lambda s: float(np.std(s, ddof=1))),
            fold_count=("fold", "nunique")
        )
        .sort_values("importance_mean_trainFS_gain", ascending=False)
    )
    fs_summary["rank"] = np.arange(1, len(fs_summary) + 1)

    best_params_df = pd.DataFrame(best_params_per_fold)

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
    parser.add_argument("--allow-legacy-evaluation", action="store_true",
                        help="Explicitly enable the historical branch with known methodological limitations.")
    args = parser.parse_args()
    if args.method in ("pfi", "both"):
        if not args.allow_legacy_evaluation:
            parser.error("XGBoost PFI uses outer-test labels for feature ranking. Use --allow-legacy-evaluation only for historical reproduction.")
        print("WARNING: XGBoost PFI uses outer-test labels for feature ranking. This branch is retained only for traceability.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.method in ("pfi", "both"):
        run_pfi(args.input, args.output_dir)
    if args.method in ("fs", "both"):
        run_fs(args.input, args.output_dir)


if __name__ == "__main__":
    main()
