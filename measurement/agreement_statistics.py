#!/usr/bin/env python3
"""Agreement of automated aortic diameters with the manual gold standard.

Reads ``merged_data.csv`` (one row per case, all rows analysed) and writes three tables:

    global_diameter_comparison.csv      global maximum diameter, all method pairs
    anatomical_diameter_comparison.csv  per segment and per landing zone (Zone 0-9)
    agreement.csv                       the subset reported in the manuscript
                                        (tab-separated, UTF-8 with BOM)

Usage:
    python measurement/agreement_statistics.py path/to/merged_data.csv [-o OUTPUT_DIR]

OUTPUT_DIR defaults to the folder of the input file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Each comparison is (reference column, test column, label); Bias = test - reference.
GLOBAL_COMPARISONS = [
    ("Gold_standard_global", "global maximum", "GPS Manual Global vs Gold Standard"),
    ("Gold_standard_global", "auto_global_max", "Auto_CTA vs Gold Standard"),
    ("Gold_standard_global", "auto_global_max_ctplain", "Auto_CTplain vs Gold Standard"),
    ("Gold_standard_global", "Diameter_zaxis_mean", "z-axis vs Gold Standard"),
    ("auto_global_max", "global maximum", "GPS Manual Global vs Auto_CTA"),
    ("auto_global_max", "Diameter_zaxis_mean", "z-axis vs Auto_CTA"),
    ("auto_global_max_ctplain", "global maximum", "GPS Manual Global vs Auto_CTplain"),
    ("auto_global_max_ctplain", "auto_global_max", "Auto_CTA vs Auto_CTplain"),
    ("auto_global_max_ctplain", "Diameter_zaxis_mean", "z-axis vs Auto_CTplain"),
    ("Gold_standard_global", "commercial_global_max", "Commercial Global vs Gold Standard"),
    ("auto_global_max", "commercial_global_max", "Commercial Global vs Auto_CTA"),
    ("auto_global_max_ctplain", "commercial_global_max", "Commercial Global vs Auto_CTplain"),
    ("global maximum", "commercial_global_max", "Commercial Global vs GPS Manual Global"),
    ("commercial_global_max", "Diameter_zaxis_mean", "z-axis vs Commercial Global"),
]


def _cta_vs_ncct(prefix: str, label_prefix: str = "") -> list[tuple[str, str, str]]:
    return [
        (f"{prefix}_{stat}_diameter_ctplain", f"{prefix}_{stat}_diameter",
         f"{label_prefix}Auto_CTA vs Auto_CTplain ({name})")
        for stat, name in (("max", "Max"), ("landmark", "Landmark"), ("min", "Min"))
    ]


def _vs_manual(gold: str, manual: str, auto: str) -> list[tuple[str, str, str]]:
    return [
        (gold, manual, "Manual vs Gold Standard"),
        (gold, f"{auto}_max_diameter", "Auto_CTA vs Gold Standard"),
        (gold, f"{auto}_max_diameter_ctplain", "Auto_CTplain vs Gold Standard"),
        (f"{auto}_max_diameter", manual, "Manual vs Auto_CTA"),
        (f"{auto}_max_diameter_ctplain", manual, "Manual vs Auto_CTplain"),
    ]


ANATOMICAL_COMPARISONS = {
    "Root": _cta_vs_ncct("root"),
    "Ascending Aorta": _vs_manual("Gold_standard_Ascending", "Ascending_aorta_Maxmium_diameter",
                                  "ascending") + _cta_vs_ncct("ascending"),
    "Aortic Arch": _vs_manual("Gold_standard_Arch", "Aortic_arch_Maxmium_diameter",
                              "arch") + _cta_vs_ncct("arch"),
    "Descending Aorta": _vs_manual("Gold_standard_Descending", "Descending_aorta_Maxmium_diameter",
                                   "descending") + _cta_vs_ncct("descending"),
    "Abdominal": _cta_vs_ncct("abdominal"),
    "Landing Zones": (
        [c for i in range(10) for c in _cta_vs_ncct(f"Zone {i}", f"Zone {i}: ")]
        + [c for i in range(10) for c in (
            (f"Zone {i}_max_diameter", f"Zone_{i}_commercial_max", f"Zone {i}: Commercial vs Auto_CTA"),
            (f"Zone {i}_max_diameter_ctplain", f"Zone_{i}_commercial_max",
             f"Zone {i}: Commercial vs Auto_CTplain"),
        )]
    ),
}

# Rows of anatomical_diameter_comparison.csv reported in the manuscript, in output order.
AGREEMENT_ROWS = [
    (region, method)
    for region in ("Ascending Aorta", "Aortic Arch", "Descending Aorta")
    for method in ("Manual vs Gold Standard", "Auto_CTA vs Gold Standard",
                   "Auto_CTplain vs Gold Standard", "Auto_CTA vs Auto_CTplain (Max)")
] + [("Landing Zones", f"Zone {i}: Auto_CTA vs Auto_CTplain (Max)") for i in range(10)]
AGREEMENT_COLUMNS = ["Comparison", "Method", "ICC", "CCC", "Pearson", "R2", "MAE", "RMSE", "Bias%", "N_samples"]


def icc3(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(3,1): two-way mixed effects, consistency, single rater."""
    ratings = np.column_stack([x, y])
    n, k = ratings.shape
    grand = ratings.mean()
    ss_rows = k * np.sum((ratings.mean(axis=1) - grand) ** 2)
    ss_cols = n * np.sum((ratings.mean(axis=0) - grand) ** 2)
    ss_err = np.sum((ratings - grand) ** 2) - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    return (ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err)


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    cov = np.cov(x, y, ddof=1)[0, 1]
    denom = np.var(x, ddof=1) + np.var(y, ddof=1) + (x.mean() - y.mean()) ** 2
    return 2 * cov / denom if denom else np.nan


def agreement(x: np.ndarray, y: np.ndarray) -> dict:
    """Agreement of test ``y`` with reference ``x``."""
    diff = y - x
    pearson, pearson_p = stats.pearsonr(x, y)
    abs_x = np.abs(x)
    rel = np.divide(np.abs(diff), abs_x, out=np.full(len(x), np.nan), where=abs_x > 1e-6)
    bias = diff.mean()
    sd = diff.std(ddof=1)
    return {
        "ICC": icc3(x, y),
        "CCC": ccc(x, y),
        "Pearson": pearson,
        "Pearson_p": pearson_p,
        "R2": 1 - np.sum(diff ** 2) / np.sum((x - x.mean()) ** 2),
        "MAE": np.abs(diff).mean(),
        "RMSE": np.sqrt(np.mean(diff ** 2)),
        "MRE%": np.nanmean(rel) * 100,
        "Bias": bias,
        "Bias%": bias / x.mean() * 100,
        "LOA_lower": bias - 1.96 * sd,
        "LOA_upper": bias + 1.96 * sd,
        "N_samples": len(x),
    }


def compare(data: pd.DataFrame, comparisons, region: str) -> list[dict]:
    rows = []
    for ref, test, label in comparisons:
        if ref not in data.columns or test not in data.columns:
            continue
        pair = data[[ref, test]].dropna()
        if len(pair) < 2:
            continue
        x = pair[ref].to_numpy(dtype=np.float64)
        y = pair[test].to_numpy(dtype=np.float64)
        rows.append({**agreement(x, y), "Method": label, "Comparison": region})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("merged_data", type=Path, help="path to merged_data.csv")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="output folder (default: folder of merged_data.csv)")
    args = parser.parse_args()
    out_dir = args.output_dir or args.merged_data.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.merged_data)

    global_df = pd.DataFrame(compare(data, GLOBAL_COMPARISONS, "Global Maximum Diameter"))
    anatomical_df = pd.DataFrame([
        row for region, comps in ANATOMICAL_COMPARISONS.items() for row in compare(data, comps, region)
    ])
    global_df.to_csv(out_dir / "global_diameter_comparison.csv", index=False)
    anatomical_df.to_csv(out_dir / "anatomical_diameter_comparison.csv", index=False)

    order = {key: i for i, key in enumerate(AGREEMENT_ROWS)}
    keys = list(zip(anatomical_df["Comparison"], anatomical_df["Method"]))
    agreement_df = anatomical_df[[key in order for key in keys]]
    agreement_df = agreement_df.iloc[
        np.argsort([order[key] for key in zip(agreement_df["Comparison"], agreement_df["Method"])])]
    agreement_df[AGREEMENT_COLUMNS].to_csv(
        out_dir / "agreement.csv", sep="\t", index=False, encoding="utf-8-sig", lineterminator="\r\n")

    print(f"{len(data)} cases -> {len(global_df)} global, {len(anatomical_df)} anatomical, "
          f"{len(agreement_df)} agreement rows in {out_dir}")


if __name__ == "__main__":
    main()
