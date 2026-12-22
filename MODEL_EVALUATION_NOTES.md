# Classifier comparison and feature-count sweep

## Scope

`model_k_sweep.py` is a standalone transcription of the supplied historical model comparison. It retains the original classification algorithms, hyperparameter distributions, feature-count sweep, random seed, fold counts, metrics and Excel output structure.

- Models: logistic regression (LR), k-nearest neighbors (KNN), RBF support vector machine (SVM), random forest (RF), and XGBoost.
- Feature counts: 1 to 30, using the global Borda ranking from the Top40 worksheet.
- Hyperparameter search: RandomizedSearchCV, 5 inner folds; 80 iterations, capped at 48 for LR.
- Evaluation: 5 outer folds, AUC and accuracy, summarized as mean and sample standard deviation.

## Historical reproduction only

```bash
python model_k_sweep.py --input radiomics_1316.xlsx --borda borda_40lists_wide_LEAKAGE_FREE.xlsx --output BordaTop40_k_sweep_nestedCV_results_tuned.xlsx --allow-legacy-evaluation
```

The output workbook contains Results and BestParams. Exact original software versions have not yet been established. The model sweep has not been rerun on the study cohort.

## Methodological limitations

1. **Global feature selection:** The same precomputed global Borda list is supplied to every outer fold. If it is obtained from the same patients used in this evaluation, supervised feature selection includes information from outer test participants. Nested hyperparameter tuning does not remove this dependence.
2. **Feature-count selection:** The sweep compares outer-fold scores across feature counts. Selecting k or a classifier based on those scores and then reporting the same scores as the independent performance of the chosen configuration can produce optimistic estimates.
3. **Class weighting:** The XGBoost weight search space is based in part on the class ratio of the entire cohort instead of the training partition.
4. **KNN candidates:** The original range includes n_neighbors up to 80. Some values exceed the number of samples in inner training folds for n=107, causing candidate scoring failures. Runtime warnings are intentionally visible in the standalone script.

The refactor adds configurable paths, English documentation, input checks and explicit acknowledgement of the above limitations. It preserves the historical evaluation logic instead of silently altering the reported analysis. No corrected results or independently validated performance are claimed.

For a prospective corrected evaluation, all supervised feature ranking and Borda aggregation should be restricted to the relevant training partitions; feature-count selection and model tuning should be performed without access to the outer test fold. A final consensus ranking for interpretation can be generated separately after independent performance estimation.

See [FEATURE_SELECTION_NOTES.md](FEATURE_SELECTION_NOTES.md) for additional ranking-stage limitations.
