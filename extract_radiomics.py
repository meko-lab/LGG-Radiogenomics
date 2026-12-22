"""Extract FLAIR MRI radiomic features from paired TIFF images and masks.

Example:
    python extract_radiomics.py --data-dir /path/to/cases \
        --labels /path/to/rsi_labels.xlsx --output radiomics_1316.xlsx

The original extraction workflow writes reconstructed NIfTI files
(image_fixed.nii.gz and mask_fixed.nii.gz) into each eligible case directory.
Use a writable copy of the input dataset.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import SimpleITK as sitk
from radiomics import featureextractor


def normalize_id(value):
    """Normalize case identifiers to the first three underscore-separated parts."""
    value = str(value).strip().replace("-", "_").replace(" ", "_")
    parts = [part for part in value.split("_") if part]
    return "_".join(parts[:3])


def tif_to_nifti(case_dir):
    """Pair TIFF slices with their masks and reconstruct 3D NIfTI volumes."""
    all_tifs = list(case_dir.glob("*.tif"))
    img_files = [p for p in all_tifs if not p.stem.endswith("_mask")]
    mask_map = {
        p.stem.replace("_mask", ""): p
        for p in all_tifs
        if p.stem.endswith("_mask")
    }

    img_slices, mask_slices = [], []

    # Retain the original filename-based slice ordering.
    for img_p in sorted(img_files):
        stem = img_p.stem
        if stem not in mask_map:
            print("Missing mask:", img_p.name)
            continue

        mask_p = mask_map[stem]
        with Image.open(img_p) as img, Image.open(mask_p) as mask:
            img_arr = np.array(img.convert("L"))
            mask_arr = np.array(mask.convert("L"))
        mask_arr = (mask_arr > 0).astype(np.uint8)

        img_slices.append(img_arr)
        mask_slices.append(mask_arr)

    if not img_slices:
        print("No matched slices:", case_dir.name)
        return None, None

    img_vol = np.stack(img_slices).astype(np.int16)
    mask_vol = np.stack(mask_slices).astype(np.uint8)

    img_path = case_dir / "image_fixed.nii.gz"
    mask_path = case_dir / "mask_fixed.nii.gz"

    # The original workflow does not assign external image geometry metadata.
    sitk.WriteImage(sitk.GetImageFromArray(img_vol), str(img_path))
    sitk.WriteImage(sitk.GetImageFromArray(mask_vol), str(mask_path))

    return img_path, mask_path


def safe_to_float(value):
    """Convert scalar or array-like feature outputs to floating-point values."""
    try:
        if isinstance(value, (list, tuple, np.ndarray)):
            return float(np.array(value).flatten()[0])
        return float(value)
    except (ValueError, TypeError, IndexError, OverflowError):
        return np.nan


def extract_radiomics(data_dir, label_file, out_file, config_file):
    """Match cases to RSI labels, extract features and export the feature matrix."""
    extractor = featureextractor.RadiomicsFeatureExtractor(str(config_file))

    labels_df = pd.read_excel(label_file)
    id_columns = [c for c in labels_df.columns if "id" in str(c).lower()]
    if not id_columns or "RSI_group" not in labels_df.columns:
        raise ValueError("The label workbook must include an ID column and RSI_group.")

    id_col = id_columns[0]
    labels_df["_id"] = labels_df[id_col].apply(normalize_id)
    labels_df["_y"] = labels_df["RSI_group"].astype(int)
    id_to_label = dict(zip(labels_df["_id"], labels_df["_y"]))

    X_rows, y_rows, case_ids = [], [], []

    for case_dir in data_dir.iterdir():
        if not case_dir.is_dir():
            continue

        cid = normalize_id(case_dir.name)
        if cid not in id_to_label:
            print("Missing label:", cid)
            continue

        img_path, mask_path = tif_to_nifti(case_dir)
        if img_path is None:
            continue

        try:
            feats = extractor.execute(str(img_path), str(mask_path))
            feats = {k: v for k, v in feats.items() if not k.startswith("diagnostics")}
        except Exception as exc:
            print("Extraction error:", cid, exc)
            continue

        X_rows.append(feats)
        y_rows.append(id_to_label[cid])
        case_ids.append(cid)

    if not X_rows:
        raise RuntimeError("No radiomic features were extracted from matched cases.")

    X = pd.DataFrame(X_rows, index=case_ids)
    y = pd.Series(y_rows, index=case_ids)

    # Retain the original numeric conversion and missing-feature exclusion.
    X = X.apply(lambda column: column.map(safe_to_float))
    X = X.dropna(axis=1, how="any")

    print("Final feature matrix:", X.shape)

    out_df = X.copy()
    out_df["label"] = y
    out_df.to_excel(out_file)
    print("Saved:", out_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing per-case TIFF folders.")
    parser.add_argument("--labels", type=Path, required=True,
                        help="Excel workbook with case IDs and RSI_group.")
    parser.add_argument("--output", type=Path, default=Path("radiomics_1316.xlsx"),
                        help="Output Excel feature matrix.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("pyrad.yaml"),
                        help="PyRadiomics YAML configuration.")
    args = parser.parse_args()
    extract_radiomics(args.data_dir, args.labels, args.output, args.config)


if __name__ == "__main__":
    main()
