# Feature selection and Borda aggregation

## Scope

These scripts are standalone transcriptions of the supplied feature-ranking notebooks for lower-grade glioma (LGG) MRI radiomics.

Each method produces five fold-specific feature-ranking lists. The original eight methods and their output workbook names have been preserved to support traceability and compatibility with the global Borda aggregation script.

| Script | Permutation feature importance (PFI) | Model-based feature ranking (FS) |
|---|---|---|
| `feature_selection_rf.py` | AUC decrease | RF built-in impurity importance |
| `feature_selection_xgb.py` | AUC decrease (legacy, see limitations) | XGBoost gain |
| `feature_selection_lr.py` | AUC decrease | Absolute LR coefficients |
| `feature_selection_svm.py` | RBF SVM, AUC decrease | Absolute linear SVM coefficients (legacy AUC evaluation, see limitations) |

## Input

The original analysis expects an Excel feature matrix with one row per patient, numeric radiomic features and a binary `label` column encoded as 0/1. The study input had 107 cases and 1316 radiomic feature columns. No patient-level data are included here.

Required Python packages for this stage: numpy, pandas, scikit-learn, xgboost and openpyxl. Exact original package versions have not yet been verified.

## Example workflow

Run from the repository root, adapting file paths as needed.

```bash
python feature_selection_rf.py --input radiomics_1316.xlsx --output-dir rankings
python feature_selection_lr.py --input radiomics_1316.xlsx --output-dir rankings
python feature_selection_xgb.py --input radiomics_1316.xlsx --output-dir rankings --method fs
python feature_selection_svm.py --input radiomics_1316.xlsx --output-dir rankings --method pfi
```

The two historical branches below require explicit acknowledgement because of their methodological limitations. They are retained for traceability only.

```bash
python feature_selection_xgb.py --input radiomics_1316.xlsx --output-dir rankings --method pfi --allow-legacy-evaluation
python feature_selection_svm.py --input radiomics_1316.xlsx --output-dir rankings --method fs --allow-legacy-evaluation
```

The original global Borda rank-sum calculation can then be reproduced:

```bash
python borda_ranking.py --input-dir rankings --output borda_40lists_wide_LEAKAGE_FREE.xlsx --allow-legacy-rankings
```

The Borda workbook contains four sheets: Borda_All_Wide, Top40, List_Inventory and Missing_Checks. The script now rejects incomplete, duplicated or inconsistent ranking lists rather than silently aggregating them. For complete lists it retains the original ascending rank-sum procedure. Legacy filenames containing `LEAKAGE_FREE` are preserved solely for compatibility and do not certify the absence of leakage.

## Methodological limitations requiring review before a public release

- The supplied XGBoost PFI branch estimates permutation importance using subsets of the outer test partition; it also obtains the positive-class weighting from the full dataset. These rankings must not be used for feature selection in a performance evaluation claiming independent outer test folds.
- The supplied linear-SVM FS branch calculates normal and flipped test AUC and selects the larger value. This is an invalid post-hoc estimate of independent test performance. Its coefficient ranking is computed before that evaluation.
- The original Borda code aggregates 40 lists from all five outer folds into a single global ranking. Reusing that list for cross-validation on the same participants can contaminate the evaluation. For independent evaluation, feature selection and any selection of the number of features must be nested inside model development on the training data, with the outer test partition reserved for evaluation.
- Separate final model-selection and SHAP scripts have not yet been reviewed. Therefore these files must not be represented as a verified reproduction of the published performance metrics.

The refactoring changes file paths, comments, command-line entry points and validation checks. Original feature-importance calculations, hyperparameter grids, random seeds, fold counts and evaluation logic are retained for traceability; no corrected performance results are claimed. Full-data execution has not yet been performed.
