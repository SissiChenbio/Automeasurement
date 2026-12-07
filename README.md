# CT-derived thoracic aortic measurements for opportunistic TAA screening

Reference implementation of the diagnostic-accuracy analysis of automated thoracic
aortic measurements on chest CT for thoracic aortic aneurysm (TAA) in the INSPECT
cohort. One script, `accuracy_screening.py`, builds the TAA gold standard from
longitudinal diagnosis/surgery timing, evaluates five measurement rules, and writes
every result table as CSV.

- Cohorts are defined by **explicit `image_id` lists**, never by row filters.
- Every diameter rule is declared **once**, in `THRESHOLD_SPECS`.
- Every number in the paper comes from a CSV written by this script.

---

## 1. Quick start

`data/` is **shipped empty** — none of the inputs may be redistributed (see §8). Assemble
them in your own INSPECT environment to the specification in §3 first, then:

```bash
pip install -r requirements.txt
python accuracy_screening.py --data-dir data --work-dir data --output-dir results
```

`--data-dir` and `--work-dir` both point at the same `data/` folder
(`data-dir` = OMOP extracts + study mapping, `work-dir` = master tables, cohort lists,
measurement table). They are kept separate only because the two sources usually live
on different systems. Both can also be set with `INSPECT_DATA_DIR` / `INSPECT_WORK_DIR`,
and the output folder with `INSPECT_OUTPUT_DIR`.

Runtime: a few minutes on a laptop with the full measurement table (≈5 s on the
10-line demo below).

### Smoke test without the restricted measurement data

`samples_exceeding_thresholds_INSPECT.csv` is a per-CT derivative of the restricted
INSPECT imaging data and is not redistributed (see §8). To check that the code runs
without it, save the **10 illustrative lines printed in §3.1** as
`data/samples_exceeding_thresholds_DEMO.csv` — a header plus one complete thoracic
region set for a single CT, the smallest input that satisfies the measurement QC — and
point the script at it:

```bash
python accuracy_screening.py --data-dir data --work-dir data \
    --measurement-csv data/samples_exceeding_thresholds_DEMO.csv --output-dir results_demo
```

With one CT the tables are degenerate (AUC undefined, empty strata) and carry **no
clinical meaning** — the demo only proves that every code path executes and shows the
exact file layout the real measurement export must have.

---

## 2. Repository layout

```
accuracy_screening.py               the whole analysis (single file, no imports from this repo)
requirements.txt
data/                               empty placeholder for the inputs (see §3 and §8)
segmentation/                       six nnU-Net aortic segmentation models + the aorta-seg CLI (see §9)
measurement/                        agreement of automated vs manual diameters (see §10)
```

---

## 3. Inputs

`data/` holds two kinds of files. Three extracts are **obtained from INSPECT** as they
are; everything else is **derived in this project** from those extracts and from the
INSPECT CTs. In particular `samples_exceeding_thresholds_INSPECT.csv` is not a file
INSPECT hands out — it is the output of the segmentation and aortic measurement pipeline
(§9) applied to the INSPECT CTs.

**None of these files are shipped in this repository** (see §8); `data/` is an empty
placeholder. The table is the specification of what has to be put there — the row and
column counts are the ones used in the paper, so they also serve as a sanity check on
your own extracts. Once all of them are in place, the default run needs no flags beyond
`--data-dir data --work-dir data`.

| File | Rows × cols | Role | Origin |
|---|---|---|---|
| `study_mapping_20250611.tsv` | 23,248 × 8 | `image_id` → `person_id` + `procedure_DATETIME` (the anchor date of every CT) | from INSPECT |
| `condition_occurrence.csv` | 84,580 × 19 | TAA ICD codes → `T_diag_first`; PE comorbidity flag | from INSPECT (row subset, see §6) |
| `procedure_occurrence.csv` | 437 × 17 | TEVAR / open thoracic repair → `T_surg_first` | from INSPECT (row subset, see §6) |
| `subset_population_image_id.list` | 21,216 IDs | **Cohort A** — all chest-enhanced CTs with measurements | derived |
| `subset_population_chest_strict_image_id.list` | 20,246 IDs | **Cohort B** — ultra-strict (primary performance cohort) | derived |
| `subset_complete_measurement_ctpa_image_id.list` | 11,651 IDs | **Cohort C** — complete-measurement subset (BMI strata, D4) | derived |
| `samples_exceeding_thresholds_INSPECT.csv` | ~150k × 5 | aortic measurements per CT × region | derived — output of the measurement pipeline (§9) |
| `samples_exceeding_thresholds_DEMO.csv` | 10 lines | illustrative fixture: one CT × one complete thoracic set; smoke test only | the 10 lines in §3.1 |

### 3.1 Measurement table — required schema

Not an INSPECT file: this table is the output of the aortic measurement pipeline run on
the INSPECT CTs (§9); export the INSPECT rows only. The script
also filters `Dataset == 'INSPECT'` itself if the column is present, so a multi-cohort
export is fine.

| Column | Type | Notes |
|---|---|---|
| `Dataset` | str | `INSPECT` for the rows used here |
| `Sample_ID` | str | CT `image_id`, must match `study_mapping_20250611.tsv` |
| `Region` | str | `ascending`, `root`, `arch`, `descending`, `abdominal`, `Zone 1`…`Zone 9` (case-insensitive) |
| `Measured_Value` | float | aortic diameter, mm |
| `Excess_Percentage` | float | % above the age/sex normative reference; a trailing `%` is tolerated |

Reading rules applied to it:

1. `drop_duplicates(['Sample_ID', 'Region'])` — the first row per CT × region wins.
2. Only `image_id`s in the A∪B∪C lists are kept.
3. **Measurement QC** — a CT survives only if it has either

   * a complete **thoracic** set: a `zone` region + `ascending` or `root` + `arch` +
     `descending` + one of `Zone 1`/`Zone 2`/`Zone 3`, **or**
   * a complete **abdominal** set: a `zone` region + `abdominal` + one of
     `Zone 6`/`Zone 7`/`Zone 8`/`Zone 9`.

These 10 lines are exactly that layout (one CT, complete thoracic set); save them as
`data/samples_exceeding_thresholds_DEMO.csv` for the smoke test in §1:

```
Dataset,Sample_ID,Region,Measured_Value,Excess_Percentage
INSPECT,PE4524142,Zone 1,30.0,20.0
INSPECT,PE4524142,Zone 2,28.0,8.0
INSPECT,PE4524142,Zone 3,27.0,6.0
INSPECT,PE4524142,ascending,42.0,60.0
INSPECT,PE4524142,root,40.0,50.0
INSPECT,PE4524142,arch,28.0,10.0
INSPECT,PE4524142,descending,27.0,5.0
INSPECT,PE4524142,zone 4,26.0,4.0
INSPECT,PE4524142,zone 5,26.0,3.0
```

### 3.2 OMOP extracts

`condition_occurrence.csv` and `procedure_occurrence.csv` are **row subsets** of the
institutional OMOP exports (1.6 GB and 1.1 GB), restricted to the 17,769 cohort
patients and to the codes the analysis reads. All original columns are preserved, so
they are drop-in replacements — see §6 for the filters and their validation.

---

## 4. What the script does

**Step 1 — cohorts.** Read the three `image_id` lists; their union is the evaluation
universe.

**Step 2 — measurement table.** Load, deduplicate, restrict to the universe, apply the
completeness QC above.

**Step 3 — universe.** All chest-enhanced CTs from the study mapping that belong to the
universe, resolved to `person_id` + `procedure_DATETIME` (the anchor date `T_CT`).

**Step 4 — gold standard.** For the I71/441 cohort patients:

* `T_diag_first` — earliest condition whose `condition_source_value` starts with
  `I71.1`, `I71.2`, `441.1` or `441.2` (thoracic codes only; abdominal and
  thoraco-abdominal codes are excluded through `EXCLUDE_ICD_PREFIXES`).
* `T_surg_first` — earliest procedure whose `procedure_concept_id` (or
  `procedure_source_concept_id`) is a TEVAR or open thoracic repair concept
  (61 concepts); the type is kept as `TEVAR` / `Open_Thoracic`.

Labels are then assigned per CT at `T_CT`:

| Rule | Condition | Label |
|---|---|---|
| A1-1 | diagnosis + surgery, `T_CT ∈ [T_diag_first − 2 y, T_diag_first]` | 1 |
| A1-2 | diagnosis + surgery, `T_CT ∈ (T_diag_first, T_surg_first]` | 1 |
| A2-1 | surgery without a prior TAA code, `T_CT ∈ [T_surg_first − 2 y, T_surg_first]` | 1 |
| B1 | diagnosis only, `T_CT ∈ [T_diag_first − 2 y, T_diag_first]` | 1 |
| B2 | diagnosis only, `T_CT > T_diag_first` | 1 |
| Neg1 | neither diagnosis nor surgery | 0 (high confidence) |
| Neg2 | `T_CT < min(T_diag_first, T_surg_first) − 5 y` | 0 (high confidence) |
| other | ambiguous timing | 0 for the standard label, `NaN` for the ultra-strict label |

`aortic_aneurysm_at_ct` is the standard label; `label_TAA_ultrastrict` keeps only A1-2
and B2 as positives and the high-confidence negatives as negatives, dropping everything
ambiguous. CTs of patients whose index code is abdominal-primary are forced to
TAA-negative. Cohort B performance is computed on the ultra-strict label.

**Step 5 — rules.** Five rules are evaluated per CT from the region table alone:

| Rule | Ascending / root | Descending | Abdominal |
|---|---|---|---|
| `zone` | any `zone` region with `Excess_Percentage > 50` | | |
| `segments` | `> 45 mm` or `Excess > 50 %` | `Excess > 50 %` | `Excess > 50 %` |
| `D1` (`diameter_1`) | `> 40 mm` | `> 35 mm` | off |
| `D2` (`diameter_2`) | `> 43 mm` | `> 38 mm` | off |
| `D3` (`diameter_3`) | `> 45 mm` | `> 40 mm` | off |
| `D4` (`diameter_4`) | male `> 40` / female `> 36 mm`, or `ASI > 2.2` | male `> 29` / female `> 26 mm`, or `ASI > 1.6` | off |

`ASI` = aortic size index (diameter / BSA); unknown sex falls back to `> 38` / `> 27.5 mm`
(`D4_UNKNOWN_SEX_POLICY = 'fallback'`). Thresholds live only in `THRESHOLD_SPECS`;
`threshold_label()` renders the labels from that table so text and numbers cannot drift
apart, and `is_aneurysm_logic()` refuses ad-hoc thresholds.

**Step 6 — outputs.** Cohorts A/B/C are cut from the per-CT table. Cohort C is
additionally filtered to non-missing BMI / height / weight / BSA, so every Cohort-C
analysis shares one denominator. Analyses: performance (Cohort B), likelihood ratios,
DeLong tests, decision curves, era stratification, BMI stratification (Cohort C),
D4 summary (Cohort C), diameter distributions and progression / surgery rates (full
measurement universe), each also stratified by sex where a `gender` column exists.

---

## 5. Outputs (`--output-dir`, default `results/`)

| File | Content |
|---|---|
| `taa_diagnostic_results.csv` | one row per evaluable CT: labels, all rule predictions, diameters, BMI/BSA, ASI/AHI |
| `taa_cohort{A,B,C}_demo_rawdata.csv` | the per-CT frames the tables are computed from |
| `taa_table{A,B,C}_demographics_patient.csv` / `_ct.csv` | Table 1 per cohort, patient- and CT-level |
| `taa_summary_segments_B.csv`, `taa_summary_diameter_B.csv` | performance of `segments` and of D1–D4 under the alternative cohort definitions |
| `taa_clinical_lr{,_male,_female}.csv` | sensitivity/specificity, likelihood ratios, AUC |
| `taa_delong_results{…}.csv` | DeLong AUC comparisons between rules |
| `taa_dca_netbenefit{…}.csv` | decision-curve net benefit |
| `taa_era_threshold_table{…}.csv`, `taa_era_pr_points{…}.csv`, `taa_era_delta{…}.csv` | era stratification |
| `taa_bmi_stratification{…}.csv` | BMI strata (Cohort C) |
| `taa_threshold4_summary.csv` | D4 (sex-specific + ASI) summary |
| `taa_diameter_distribution.csv`, `taa_diameter_distribution_wide.csv` | diameter distributions by region |
| `taa_surgery_rates.csv`, `taa_diameter_progression.csv`, `taa_progression_summary.csv`, `taa_snapshot_measurements.csv` | growth rates and surgery rates |
| `taa_gold_standard_labels.csv` | written **instead of** the above when the measurement table is absent |

`{…}` is `""`, `_male` or `_female`. The script produces **no figures** — the plots in
the paper were rendered separately from these CSVs.

---

## 6. Building the OMOP extracts

`data/condition_occurrence.csv` and `data/procedure_occurrence.csv` are cut from the raw
institutional OMOP exports by **keeping every column and only dropping rows**, using the
same filters the analysis applies:

* `person_id` in the cohort;
* `condition_source_value` starting with `I71`, `441`, `I26` or `415.1`
  (TAA codes plus the PE comorbidity flag);
* `procedure_concept_id` or `procedure_source_concept_id` among the 61 TEVAR / open
  thoracic repair concepts.

`accuracy_screening.py` applies these filters again when it reads the files, so a wider
extract also works — the subset only keeps the inputs small.

Validation of the two extracts used in the paper against independent reference outputs:

* `T_diag_first` and `T_surg_first` agree for **all 15,704** patients present in the
  reference per-CT table (0 mismatches).
* Running the script on the extracts reproduces `aortic_aneurysm_at_ct`,
  `negative_strict` and `label_TAA_ultrastrict` for **all 19,217** CTs of the reference
  result table (0 mismatches, 355 positives).

---

## 7. Environment

Python ≥ 3.9 with `numpy ≥ 1.24`, `pandas ≥ 2.0`, `scikit-learn ≥ 1.3`,
`scipy ≥ 1.10` (see `requirements.txt`). No GPU, no network access, no image data —
everything is computed from the tabular inputs in `data/`.

---

## 8. Data availability

INSPECT is a credentialed institutional data resource, so **no INSPECT data are
distributed with this repository**: `data/` is an empty placeholder. The only tabular
data shipped is the de-identified measurement-agreement table of §10 (no identifiers,
no demographics).
Three inputs come from INSPECT directly — `study_mapping_20250611.tsv`,
`condition_occurrence.csv` and `procedure_occurrence.csv` — and neither they nor the
tables derived from them may be redistributed here.

The measurement table `samples_exceeding_thresholds_INSPECT.csv` is **not an INSPECT
file**. It is produced in this project by segmenting the INSPECT chest CTs with the six
nnU-Net models (§9) and running the aortic measurement pipeline over the predicted label
maps; it is a per-CT derivative of the restricted imaging data and is likewise not
shipped. To reproduce the analysis:

1. Obtain access to INSPECT through its data-access process and pull the cohort — the
   chest CTs plus the three extracts named above.
2. Derive the cohort lists and the two master tables inside that environment, to the
   shapes and columns listed in §3.
3. Segment the CTs (§9) and run the aortic measurement pipeline on the label maps, then
   write the result as `samples_exceeding_thresholds_INSPECT.csv` in the schema of §3.1.
4. Put all of it in `data/`; no change to the code is needed.

The 10-line demo fixture of §3.1 exists only to let reviewers verify that the code runs;
it never produces publishable numbers.

---

## 9. Segmentation models

`segmentation/` holds the six nnU-Net v2 models that produce the aortic regions this
analysis consumes — three label sets (landing zones, vessel structure, aortic segments),
each trained on contrast-enhanced and on non-contrast chest CT:

![The three label sets: vessel structure (left), landing zones and branches (middle), aortic segments (right)](segmentation/assets/label_overview.png)

| `aorta-seg` task (alias) | dataset (CTA / non-contrast) | labels |
|---|---|---|
| `whole_aorta` (`anno`) | `Dataset630_CTAAnno` / `Dataset730_CTplainAnno` | 23 landing zones + branches |
| `landingzone_aorta` (`mytotalseg`) | `Dataset640_CTAMytotalseg` / `Dataset740_CTplainMytotalseg` | 8 aorta + branches |
| `anatomical_aorta` (`anatmical`) | `Dataset650_CTAAnatmical` / `Dataset750_CTplainAnatmical` | 5 aortic segments |

All six models were trained on 124 cases. The repository ships the nnU-Net metadata
only; the checkpoints are on Zenodo
([`10.5281/zenodo.24916910`](https://doi.org/10.5281/zenodo.24916910), CC BY 4.0),
embargoed until **2027-05-01** (request access on the record during review; open
afterwards). Install `aorta-seg` from `segmentation/`, unpack the Zenodo weights into
the same folder, then run inference (one model per GPU):

```bash
pip install -e segmentation/                          # Python 3.10-3.12, needs a GPU for comfort
aorta-seg --check                                     # status of all six models
aorta-seg -i scan97_image_0000.nii.gz -o preds/ --modality ncct -t all
# -> preds/scan97_image_0000_{whole,landingzone,anatomical}_aorta.nii.gz

# quick look: one fold, GPU 0
aorta-seg -i scan97_image_0000.nii.gz -o preds/ --modality ncct -t all --folds 0 --gpus 0
```

See [`segmentation/README.md`](segmentation/README.md#2-weights-from-zenodo) for the
Zenodo record, access conditions, unpack steps, label tables and inference options. The
predicted label maps are the input of the measurement pipeline that produces
`samples_exceeding_thresholds_INSPECT.csv` (§3.1).

---

## 10. Measurement agreement

`measurement/agreement_statistics.py` compares the automated diameters (CTA and
non-contrast CT) with the manual gold standard, manual readings and a commercial
software, on the 62-case validation table `measurement/merged_data.csv` (one row per
case; identifiers and demographics removed):

```bash
python measurement/agreement_statistics.py measurement/merged_data.csv -o measurement/out/
```

| Output | Content |
|---|---|
| `global_diameter_comparison.csv` | global maximum diameter, 14 method pairs |
| `anatomical_diameter_comparison.csv` | root, ascending, arch, descending, abdominal and Zone 0–9; 80 method pairs (Max / Landmark / Min) |
| `aggreement.csv` | the 22 rows reported in the manuscript (tab-separated, UTF-8 with BOM) |

Every row reports ICC(3,1), Lin's CCC, Pearson r and p, R², MAE, RMSE, mean relative
error, Bias and Bias % (test − reference), the Bland–Altman limits of agreement and the
number of cases with both values. A pair is skipped when either column is absent or
fewer than two cases have both values. Needs only `numpy`, `pandas` and `scipy`
(`requirements.txt`).

