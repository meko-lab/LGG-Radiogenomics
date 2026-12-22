"""Rank-sum Borda aggregation of 40 feature-ranking lists.

The original study workflow combines four model-based ranking methods and
four permutation-based methods across five folds. Smaller summation scores
indicate higher consensus importance.

This script retains the original global aggregation and workbook layout.
It does not establish that the input rankings or a subsequent model
evaluation are independent of outer test data. See FEATURE_SELECTION_NOTES.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


FILES = {
    "PFI_RF": "PFI_RF_5fold_LEAKAGE_FREE.xlsx",
    "PFI_XGB": "PFI_XGB_5fold__LEAKAGE_FREE.xlsx",
    "PFI_LR": "PFI_LR_L1_L2_EN_5fold_LEAKAGE_FREE.xlsx",
    "PFI_SVM": "PFI_SVM_RBF_5fold_LEAKAGE_FREE.xlsx",
    "FS_RF": "FS_RF_5fold_LEAKAGE_FREE.xlsx",
    "FS_XGB": "FS_XGB_5fold_LEAKAGE_FREE.xlsx",
    "FS_LR": "FS_LR_5fold_LEAKAGE_FREE.xlsx",
    "FS_SVM": "FS_SVM_linear_5fold_LEAKAGE_FREE.xlsx",
}
FOLDS = [f"Fold_{i}" for i in range(1, 6)]


def read_feature_rank(xlsx_path, sheet_name, expected_features):
    """Read one complete ranked list and validate its feature and rank values."""
    df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    context = f"{xlsx_path.name}/{sheet_name}"

    cols = {str(c).lower(): c for c in df.columns}
    feature_cols = [c for c in df.columns if str(c).lower() in ("feature", "features")]
    if not feature_cols:
        raise ValueError(f"{context}: no feature column found.")

    tmp = pd.DataFrame({"feature": df[feature_cols[0]]})
    if tmp["feature"].isna().any():
        raise ValueError(f"{context}: missing feature names.")
    tmp["feature"] = tmp["feature"].astype(str)
    if tmp["feature"].str.strip().eq("").any():
        raise ValueError(f"{context}: blank feature names.")
    if tmp["feature"].duplicated().any():
        raise ValueError(f"{context}: duplicate feature names.")
    if len(tmp) != expected_features:
        raise ValueError(f"{context}: expected {expected_features} features, found {len(tmp)}.")

    if "rank" in cols:
        tmp["rank"] = pd.to_numeric(df[cols["rank"]], errors="coerce")
        if tmp["rank"].isna().any():
            raise ValueError(f"{context}: missing or non-numeric rank values.")
        tmp = tmp.sort_values("rank", ascending=True).reset_index(drop=True)
    else:
        # Original fallback: the workbook's row order defines the rank.
        tmp["rank"] = np.arange(1, len(tmp) + 1)

    if not np.array_equal(tmp["rank"].to_numpy(), np.arange(1, len(tmp) + 1)):
        raise ValueError(f"{context}: ranks must contain each integer from 1 to {len(tmp)} exactly once.")
    return tmp


def aggregate_borda(input_dir, output_file, expected_features=1316):
    """Aggregate eight workbooks, each containing five fold-specific rankings."""
    first_path = input_dir / next(iter(FILES.values()))
    base = read_feature_rank(first_path, "Fold_1", expected_features)[["feature"]]
    feature_set = set(base["feature"])
    result = base.copy()
    inventory = []

    for tag, filename in FILES.items():
        path = input_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required ranking workbook not found: {path}")
        for fold in FOLDS:
            tmp = read_feature_rank(path, fold, expected_features)
            if set(tmp["feature"]) != feature_set:
                raise ValueError(f"{filename}/{fold}: feature set does not match the reference list.")

            colname = f"{tag}_{fold}_rank"
            tmp = tmp.rename(columns={"rank": colname})
            result = result.merge(tmp, on="feature", how="left", validate="one_to_one")
            inventory.append({
                "tag": tag,
                "file": filename,
                "sheet": fold,
                "rank_col": colname,
                "n_rows": len(tmp),
            })

    pfi_cols = [c for c in result.columns if c.startswith("PFI_") and c.endswith("_rank")]
    fs_cols = [c for c in result.columns if c.startswith("FS_") and c.endswith("_rank")]
    rank_cols = pfi_cols + fs_cols

    if len(pfi_cols) != 20 or len(fs_cols) != 20:
        raise ValueError("Expected 20 permutation-based and 20 model-based rankings.")
    if result[rank_cols].isna().any().any():
        raise ValueError("Incomplete ranks detected; Borda aggregation stopped.")

    # Original rank-sum Borda score and ascending ranking.
    result["PFI_total"] = result[pfi_cols].sum(axis=1)
    result["FS_total"] = result[fs_cols].sum(axis=1)
    result["GRAND_TOTAL"] = result["PFI_total"] + result["FS_total"]
    result_sorted = result.sort_values("GRAND_TOTAL", ascending=True).reset_index(drop=True)
    result_sorted["final_rank"] = np.arange(1, len(result_sorted) + 1)
    result_sorted["n_missing_ranks"] = result_sorted[rank_cols].isna().sum(axis=1)

    missing_summary = pd.DataFrame({
        "metric": [
            "n_features", "n_rank_cols", "n_lists_expected",
            "n_missing_cells_total", "features_with_any_missing",
        ],
        "value": [
            len(result_sorted), len(rank_cols), 40,
            int(result_sorted[rank_cols].isna().sum().sum()),
            int((result_sorted["n_missing_ranks"] > 0).sum()),
        ],
    })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        result_sorted.to_excel(writer, index=False, sheet_name="Borda_All_Wide")
        result_sorted.head(40).to_excel(writer, index=False, sheet_name="Top40")
        pd.DataFrame(inventory).to_excel(writer, index=False, sheet_name="List_Inventory")
        missing_summary.to_excel(writer, index=False, sheet_name="Missing_Checks")

    print("Saved:", output_file)
    print("Sheets: Borda_All_Wide, Top40, List_Inventory, Missing_Checks")
    print("Top 10 features (ascending GRAND_TOTAL):")
    for i, feat in enumerate(result_sorted["feature"].head(10), start=1):
        print(f"{i:2d}) {feat}")
    return result_sorted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("."),
                        help="Directory containing the eight ranking workbooks.")
    parser.add_argument("--output", type=Path,
                        default=Path("borda_40lists_wide_LEAKAGE_FREE.xlsx"),
                        help="Destination of the Borda workbook (legacy name).")
    parser.add_argument("--expected-features", type=int, default=1316)
    parser.add_argument("--allow-legacy-rankings", action="store_true",
                        help="Acknowledge limitations of the original global ranking inputs.")
    args = parser.parse_args()
    if args.expected_features < 1:
        parser.error("--expected-features must be positive.")
    if not args.allow_legacy_rankings:
        parser.error("The original global aggregation may contain outer-test-derived rankings. "
                     "Use --allow-legacy-rankings for historical reproduction only.")
    print("WARNING: This global Borda list is not an independently validated feature-selection pipeline.")
    aggregate_borda(args.input_dir, args.output, args.expected_features)


if __name__ == "__main__":
    main()
