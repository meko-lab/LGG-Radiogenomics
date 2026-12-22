"""Historical reproduction of the LGG radiogenomic model and feature-count sweep.

The original workflow tunes five classifiers across five inner folds and
evaluates them across five outer folds for each feature count (1–30).

IMPORTANT: The same global Borda feature ranking is supplied to every outer
fold. If that ranking was derived from the evaluated cohort, the outer test
results are not independent of supervised feature selection. This script is
retained for traceability, not as a validated leakage-free pipeline.

See MODEL_EVALUATION_NOTES.md before interpreting its outputs.
"""

import argparse
from pathlib import Path

RANDOM_SEED = 42
N_ITER = 80
TOP_N = 30
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 5
BORDA_SHEET = "Top40"


def get_auc_score(estimator, X, y_true):
    """Calculate AUC from the score used by the original analysis."""
    from sklearn.metrics import roc_auc_score

    if hasattr(estimator, "predict_proba"):
        y_score = estimator.predict_proba(X)[:, 1]
    elif hasattr(estimator, "decision_function"):
        y_score = estimator.decision_function(X)
    else:
        raise ValueError("Estimator has neither predict_proba nor decision_function.")
    return roc_auc_score(y_true, y_score)


def get_pred_label(estimator, X):
    """Return the classifier's predicted class labels."""
    return estimator.predict(X)


def build_models(spw_grid):
    """Construct the original five classifiers and hyperparameter distributions."""
    import numpy as np
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from xgboost import XGBClassifier

    models = {}

    # Logistic regression: L1, L2 and elastic-net regularization.
    models["LR"] = {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                solver="saga",
                max_iter=30000,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            )),
        ]),
        "param_dist": [
            {
                "clf__penalty": ["l2"],
                "clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
            },
            {
                "clf__penalty": ["l1"],
                "clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
            },
            {
                "clf__penalty": ["elasticnet"],
                "clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
                "clf__l1_ratio": [0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
            },
        ],
    }

    # K-nearest neighbors.
    models["KNN"] = {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier()),
        ]),
        "param_dist": {
            "scaler": [
                StandardScaler(),
                RobustScaler(with_centering=True, with_scaling=True),
            ],
            "clf__n_neighbors": list(range(1, 81)),
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
            "clf__leaf_size": [10, 20, 30, 40, 50],
        },
    }

    # Support vector machine with RBF kernel.
    models["SVM_RBF"] = {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=False, random_state=RANDOM_SEED)),
        ]),
        "param_dist": {
            "scaler": [
                StandardScaler(),
                RobustScaler(with_centering=True, with_scaling=True),
            ],
            "clf__C": np.logspace(-5, 5, 60),
            "clf__gamma": np.logspace(-7, 2, 60),
            "clf__class_weight": [None, "balanced"],
        },
    }

    # Random forest.
    models["RandomForest"] = {
        "pipeline": Pipeline([
            ("clf", RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1)),
        ]),
        "param_dist": {
            "clf__n_estimators": [300, 600, 1000, 1600, 2200],
            "clf__max_depth": [None, 3, 5, 7, 10, 15, 20, 30, 40],
            "clf__min_samples_split": [2, 3, 5, 8, 10, 12],
            "clf__min_samples_leaf": [1, 2, 4, 6, 8, 10],
            "clf__max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
            "clf__bootstrap": [True, False],
            "clf__class_weight": [None, "balanced"],
        },
    }

    # XGBoost.
    models["XGBoost"] = {
        "pipeline": Pipeline([
            ("clf", XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_SEED,
                n_jobs=-1,
                tree_method="hist",
            )),
        ]),
        "param_dist": {
            "clf__n_estimators": [400, 800, 1200, 2000],
            "clf__learning_rate": np.array([0.003, 0.005, 0.01, 0.03, 0.05, 0.1]),
            "clf__max_depth": [2, 3, 4, 5, 6, 7],
            "clf__subsample": np.array([0.6, 0.7, 0.8, 0.9, 1.0]),
            "clf__colsample_bytree": np.array([0.4, 0.5, 0.6, 0.7, 0.8, 1.0]),
            "clf__min_child_weight": [1, 2, 3, 5, 8, 10, 15],
            "clf__gamma": [0, 0.25, 0.5, 1, 2, 5],
            "clf__reg_alpha": [0, 1e-4, 1e-3, 1e-2, 0.1, 1, 5],
            "clf__reg_lambda": [0.5, 1, 2, 5, 10, 20],
            "clf__max_delta_step": [0, 1, 5],
            "clf__scale_pos_weight": spw_grid,
        },
    }
    return models


def run_sweep(data_path, borda_path, output_path):
    """Run the historical global-ranking sweep and export its original tables."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
    from sklearn.metrics import accuracy_score
    from sklearn.base import clone

    # Load the original feature matrix and binary labels.
    df = pd.read_excel(data_path)
    df = df.loc[:, ~df.columns.astype(str).str.contains("Unnamed")]
    if "label" not in df.columns:
        raise ValueError("The input workbook must contain a label column.")
    if df["label"].isna().any() or set(df["label"].unique()) != {0, 1}:
        raise ValueError("Labels must contain only classes 0 and 1, with both classes present.")

    y = df["label"].astype(int)
    X_all = df.drop(columns=["label"])

    # Historical global ranking: this is not recomputed inside outer folds.
    borda = pd.read_excel(borda_path, sheet_name=BORDA_SHEET)
    feat_col = [c for c in borda.columns if str(c).lower() == "feature"]
    if not feat_col:
        raise ValueError(f"The {BORDA_SHEET} sheet has no 'feature' column.")
    feature_list = borda[feat_col[0]].astype(str).tolist()
    max_k = min(TOP_N, len(feature_list))
    if max_k == 0:
        raise ValueError("The ranking list is empty.")
    if len(set(feature_list[:max_k])) != max_k:
        raise ValueError("The ranked feature subset contains duplicate names.")
    missing = [f for f in feature_list[:max_k] if f not in X_all.columns]
    if missing:
        raise ValueError(f"Ranked features not found in the input matrix: {missing}")
    print(f"Ranked features: {len(feature_list)} | Maximum k: {max_k}")

    # Historical class-weight search space is computed from the full cohort.
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    spw_base = n_neg / max(n_pos, 1)
    spw_grid = sorted(set([
        1.0,
        round(spw_base, 3),
        round(spw_base * 0.8, 3),
        round(spw_base * 1.2, 3),
        1.5, 2.0, 3.0,
    ]))
    print(f"Class counts: pos={n_pos}, neg={n_neg} | scale_pos_weight candidates: {spw_grid}")

    models = build_models(spw_grid)

    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_SEED
    )
    inner_cv = StratifiedKFold(
        n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_SEED
    )

    results = []
    best_params_log = []

    # Sweep global Borda-ranked feature counts and all five models.
    for k in range(1, max_k + 1):
        selected = feature_list[:k]
        X = X_all[selected].copy()
        print(f"\n===== k={k} features =====")

        for model_name, info in models.items():
            auc_folds = []
            acc_folds = []

            # LR has 48 possible parameter combinations.
            if model_name == "LR":
                lr_total = 6 + 6 + (6 * 6)
                n_iter_local = min(N_ITER, lr_total)
            else:
                n_iter_local = N_ITER

            for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), start=1):
                X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
                y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

                # Hyperparameter search on the outer training partition only.
                search = RandomizedSearchCV(
                    estimator=clone(info["pipeline"]),
                    param_distributions=info["param_dist"],
                    n_iter=n_iter_local,
                    scoring="roc_auc",
                    cv=inner_cv,
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                    verbose=0,
                )
                search.fit(X_tr, y_tr)
                best_model = search.best_estimator_

                auc = get_auc_score(best_model, X_te, y_te)
                y_pred = get_pred_label(best_model, X_te)
                acc = accuracy_score(y_te, y_pred)

                auc_folds.append(auc)
                acc_folds.append(acc)

                row = {
                    "k": k,
                    "model": model_name,
                    "outer_fold": fold,
                    "best_inner_auc": float(search.best_score_),
                    "n_iter_used": int(n_iter_local),
                }
                for p, v in search.best_params_.items():
                    if p == "scaler":
                        row[p] = type(v).__name__
                    else:
                        row[p] = v
                best_params_log.append(row)

            auc_mean = float(np.mean(auc_folds))
            auc_sd = float(np.std(auc_folds, ddof=1))
            acc_mean = float(np.mean(acc_folds))
            acc_sd = float(np.std(acc_folds, ddof=1))

            print(
                f"{model_name}: AUC={auc_mean:.3f} ± {auc_sd:.3f} | "
                f"ACC={acc_mean:.3f} ± {acc_sd:.3f}"
            )

            results.append({
                "#Features": k,
                "Model": model_name,
                "AUC_mean": auc_mean,
                "AUC_sd": auc_sd,
                "ACC_mean": acc_mean,
                "ACC_sd": acc_sd,
                "n_iter_used": int(n_iter_local),
            })

    # Preserve the original workbook names, sheet names and sorting.
    df_results = pd.DataFrame(results).sort_values(
        ["AUC_mean", "ACC_mean"], ascending=False
    )
    df_best = pd.DataFrame(best_params_log)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_results.to_excel(writer, sheet_name="Results", index=False)
        df_best.to_excel(writer, sheet_name="BestParams", index=False)

    print(f"\nCompleted: {output_path}")
    best_row = df_results.iloc[0]
    print("\nHighest observed outer-fold mean AUC (descriptive; not independent selection):")
    print(best_row.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("radiomics_1316.xlsx"))
    parser.add_argument("--borda", type=Path, default=Path("borda_40lists_wide_LEAKAGE_FREE.xlsx"))
    parser.add_argument("--output", type=Path,
                        default=Path("BordaTop40_k_sweep_nestedCV_results_tuned.xlsx"))
    parser.add_argument("--allow-legacy-evaluation", action="store_true",
                        help="Acknowledge the limitations of the historical global-ranking sweep.")
    args = parser.parse_args()
    if not args.allow_legacy_evaluation:
        parser.error(
            "The global Borda ranking is not nested within the outer folds. "
            "Use --allow-legacy-evaluation only for historical reproduction."
        )
    print("WARNING: This historical sweep must not be interpreted as independently validated performance.")
    run_sweep(args.input, args.borda, args.output)


if __name__ == "__main__":
    main()
