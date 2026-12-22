# LGG-Radiogenomics

**A radiogenomic framework linking MRI-derived radiomic features to transcriptomics-based radiosensitivity in lower-grade glioma.**

This repository accompanies the study *Linking MRI radiomics to transcriptomics-based radiosensitivity in lower-grade glioma: A radiogenomic framework*, published in **Physica Medica** (2026).

[Read the article](https://doi.org/10.1016/j.ejmp.2026.107186)

## Overview

The radiosensitivity index (RSI) is a transcriptomics-based indicator of intrinsic tumor radiosensitivity. This study explored whether quantitative features extracted from FLAIR MRI could capture imaging correlates of RSI-defined radiosensitivity in lower-grade glioma (LGG).

The framework integrates radiomic feature extraction, complementary feature-ranking methods, consensus ranking and supervised machine-learning models. It provides a proof of concept for studying imaging–genomic associations in the context of radiosensitivity. It is intended for research, not clinical decision-making.

## Study data

The study used publicly available datasets from The Cancer Genome Atlas (TCGA) and The Cancer Imaging Archive (TCIA).

- **Genomic cohort:** 501 TCGA-LGG patients with radiotherapy and RNA-seq data.
- **Radiogenomic cohort:** 107 patients with matched transcriptomic information and FLAIR MRI.
- **Classification target:** RSI-based radiosensitive (RS) and radioresistant (RR) groups, defined in the study using the RSI threshold of 0.450.
- **Radiomic feature matrix:** 1,316 quantitative features derived from segmented tumor regions.

Gene expression and clinical data were obtained via the [Genomic Data Commons](https://portal.gdc.cancer.gov/). FLAIR images and corresponding segmentation masks were obtained from the publicly available LGG imaging dataset curated by Mateusz Buda and colleagues, based on TCGA/TCIA collections. See Sections 2.1–2.2 of the article for the cohort definition and data sources.

Patient-level data, images, masks and RSI label workbooks are not distributed in this repository. Users must obtain the source data under the applicable data-access and reuse terms.

## Research workflow

1. **Radiomic feature extraction:** Reconstruct paired TIFF image and mask slices as three-dimensional NIfTI volumes, then extract radiomic features using PyRadiomics.
2. **Model-based feature ranking:** Rank features using Random Forest, XGBoost, Logistic Regression and linear SVM.
3. **Permutation feature importance (PFI):** Rank features based on the decline in ROC-AUC after feature permutation for the same four classifier families; the SVM PFI branch uses the RBF kernel.
4. **Borda count integration:** Aggregate 40 feature-ranking lists by summing ranks. Lower total ranks indicate higher consensus importance.
5. **Machine-learning modelling:** Explore increasing feature-subset sizes (1–30) using Logistic Regression, KNN, SVM-RBF, Random Forest and XGBoost, with stratified five-fold outer and inner cross-validation for hyperparameter tuning.

The article reports additional analyses, including 13-feature models and SHAP-based interpretation. Their dedicated ROC, performance-metric and SHAP scripts are not included in this repository at present. RSI computation and threshold determination scripts are also not included.

## Repository structure

| File | Description |
| --- | --- |
| `extract_radiomics.py` | MRI preprocessing, image–mask pairing and radiomic feature extraction |
| `pyrad.yaml` | PyRadiomics extraction configuration |
| `feature_selection_rf.py` | Random Forest feature ranking and PFI |
| `feature_selection_xgb.py` | XGBoost feature ranking and historical PFI |
| `feature_selection_lr.py` | Logistic Regression feature ranking and PFI |
| `feature_selection_svm.py` | SVM feature ranking and PFI |
| `borda_ranking.py` | Rank-sum Borda aggregation and feature-list validation |
| `model_k_sweep.py` | Historical classifier and feature-count comparison |
| `FEATURE_SELECTION_NOTES.md` | Feature-ranking usage instructions and methodological notes |
| `MODEL_EVALUATION_NOTES.md` | Model evaluation usage instructions and methodological notes |

In the source code and intermediate workbook names, **FS** denotes **Model-Based Feature Ranking**. The term *feature selection* more broadly refers to the complete dimensionality-reduction workflow.

## Installation

The scripts use Python and the following packages:

- NumPy, pandas and openpyxl
- Pillow and SimpleITK
- PyRadiomics (v3.0.1, as reported in the article)
- scikit-learn and XGBoost

A compatible Python environment is recommended. The full set of original package versions has not yet been verified.

## Usage

Run the commands from the repository root and adjust paths to your local data.

### 1. Extract radiomic features

Prepare a directory containing case-specific paired TIFF image and mask files, and an Excel workbook with case identifiers and an `RSI_group` column. The supplied extraction code expects the same naming conventions as the study workflow.

```bash
python extract_radiomics.py --data-dir /path/to/cases --labels /path/to/rsi_labels.xlsx --output radiomics_1316.xlsx
```

Use a writable copy of the source images: this script writes reconstructed NIfTI images and masks into the case folders. Downstream modelling expects a feature matrix with a binary `label` column encoded as 0/1.

### 2. Generate feature rankings

For model-specific commands, input requirements and the historical feature-ranking branches, see [FEATURE_SELECTION_NOTES.md](FEATURE_SELECTION_NOTES.md).

### 3. Aggregate rankings and compare classifiers

The historical Borda aggregation and feature-count sweep are documented in [FEATURE_SELECTION_NOTES.md](FEATURE_SELECTION_NOTES.md) and [MODEL_EVALUATION_NOTES.md](MODEL_EVALUATION_NOTES.md). The scripts require explicit acknowledgement when running the historical branches with known evaluation limitations.

## Reproducibility and methodological scope

The code is shared to document the study's methodological framework. The supplied notebooks and scripts have been reorganized into standalone files with configurable paths and additional input checks. The full analysis has not yet been rerun to verify reproduction of the published results.

The historical workflow uses a global Borda ranking, and one XGBoost PFI branch uses outer-test data for feature ranking. If a ranking is derived from the same cohort used for cross-validation, it cannot establish independent predictive performance. The historical linear-SVM branch also uses a post-hoc AUC orientation rule. These limitations are documented in the accompanying notes. For independent performance estimation, supervised feature selection, feature-count selection and hyperparameter tuning must be confined to the relevant training partitions, with the outer test sets reserved for evaluation.

Additional independent validation is needed before considering clinical translation.

## Citation

If you refer to this work, please cite the associated article:

Konuk, M., Toker, O., Öz, E., & Içelli, O. (2026). Linking MRI radiomics to transcriptomics-based radiosensitivity in lower-grade glioma: A radiogenomic framework. *Physica Medica, 150*, 107186. [https://doi.org/10.1016/j.ejmp.2026.107186](https://doi.org/10.1016/j.ejmp.2026.107186).

**Authors:** Merve Konuk, Ozan Toker, Ersoy Öz, Orhan Içelli.
