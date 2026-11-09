"""accuracy_screening.py

Diagnostic accuracy of CT-derived thoracic aortic measurements for thoracic
aortic aneurysm (TAA) in the INSPECT cohort.

Pipeline
--------
1. Load the evaluation universe from explicit image_id lists of chest-enhanced
   CTs (cohorts A/B/C, see COHORT_*_IMAGE_ID_LIST).
2. Restrict the aortic measurement table to those CTs and apply measurement QC:
   a CT is kept only if it has a complete thoracic or abdominal region set.
3. Build the TAA gold standard from longitudinal event timing:
     T_diag_first : first TAA-specific ICD code (I71.1/I71.2/441.1/441.2)
     T_surg_first : first thoracic aortic repair (TEVAR or open repair)
   Label rules, evaluated per CT at time T_CT:
     A1-1  T_CT in [T_diag_first - 2y, T_diag_first]     -> positive
     A1-2  T_CT in (T_diag_first, T_surg_first]          -> positive
     A2-1  T_CT in [T_surg_first - 2y, T_surg_first]     -> positive
     B1    T_CT in [T_diag_first - 2y, T_diag_first]     -> positive
     B2    T_CT >  T_diag_first, no surgery              -> positive
     Neg1  no TAA diagnosis and no thoracic surgery      -> strict negative
     Neg2  T_CT < min(T_diag_first, T_surg_first) - 5y   -> strict negative
   Scenario A = diagnosis and surgery, B = diagnosis only, A2 = surgery without
   a prior TAA-specific code.
4. Evaluate the measurement rules: zone, segments and the diameter rules
   declared once in THRESHOLD_SPECS (D1-D3 diameter only, D4 sex- and
   ASI-specific). No threshold value exists outside that table.
5. Write the result tables (accuracy, likelihood ratios, DeLong, decision
   curves, era and BMI strata, baseline characteristics, progression) as CSV.

Usage
-----
    python accuracy_screening.py --data-dir data --work-dir data --output-dir results

All paths can also be set with the INSPECT_DATA_DIR, INSPECT_WORK_DIR and
INSPECT_OUTPUT_DIR environment variables.
"""

import argparse
import math
import os

import numpy as np
import pandas as pd
from operator import ge, gt, le, lt
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

# ==========================================
# 1. Paths and analysis constants
# ==========================================
DATA_DIR   = "data"      # OMOP tables + study mapping
WORK_DIR   = "data"      # master tables, cohort lists, measurement CSV
OUTPUT_DIR = "results"   # every CSV written by this script

# Input files, resolved against the directories above by configure_paths().
MASTER_FILE            = "aortic_I71_441_master_table.csv"           # I71/441 cohort master
CHEST_PAIN_MASTER_FILE = "acute_chest_pain_master_table.csv"         # body metrics for ASI/AHI
EXCEED_PATH            = "samples_exceeding_thresholds_INSPECT.csv"  # aortic measurements
STUDY_MAPPING_FILE     = "study_mapping_20250611.tsv"                # image_id -> person_id + date

# Cohorts are defined by explicit image_id lists, not by row filters.
COHORT_A_IMAGE_ID_LIST = "subset_population_image_id.list"
COHORT_B_IMAGE_ID_LIST = "subset_population_chest_strict_image_id.list"
COHORT_C_IMAGE_ID_LIST = "subset_complete_measurement_ctpa_image_id.list"


def configure_paths(data_dir=None, work_dir=None, output_dir=None,
                    measurement_csv=None, study_mapping=None):
    """Resolve every input/output path against the supplied directories."""
    global DATA_DIR, WORK_DIR, OUTPUT_DIR
    global MASTER_FILE, CHEST_PAIN_MASTER_FILE, EXCEED_PATH, STUDY_MAPPING_FILE
    global COHORT_A_IMAGE_ID_LIST
    global COHORT_B_IMAGE_ID_LIST, COHORT_C_IMAGE_ID_LIST

    DATA_DIR   = os.path.abspath(data_dir   or DATA_DIR)
    WORK_DIR   = os.path.abspath(work_dir   or WORK_DIR)
    OUTPUT_DIR = os.path.abspath(output_dir or OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    MASTER_FILE            = os.path.join(WORK_DIR, MASTER_FILE)
    CHEST_PAIN_MASTER_FILE = os.path.join(WORK_DIR, CHEST_PAIN_MASTER_FILE)
    EXCEED_PATH            = os.path.abspath(measurement_csv) if measurement_csv \
        else os.path.join(WORK_DIR, EXCEED_PATH)
    STUDY_MAPPING_FILE     = os.path.abspath(study_mapping) if study_mapping \
        else os.path.join(DATA_DIR, STUDY_MAPPING_FILE)
    COHORT_A_IMAGE_ID_LIST = os.path.join(WORK_DIR, COHORT_A_IMAGE_ID_LIST)
    COHORT_B_IMAGE_ID_LIST = os.path.join(WORK_DIR, COHORT_B_IMAGE_ID_LIST)
    COHORT_C_IMAGE_ID_LIST = os.path.join(WORK_DIR, COHORT_C_IMAGE_ID_LIST)


# TAA gold-standard temporal window parameters (days)
DIAG_WINDOW_DAYS = 730    # 2 years pre-diagnosis window
SURG_WINDOW_DAYS = 730    # 2 years pre-surgery window
STRICT_NEG_DAYS  = 1825   # 5 years (high-confidence negative threshold)

# TAA-specific ICD prefixes (thoracic only; excludes abdominal / thoracoabdominal)
TAA_ICD_PREFIXES     = ["I71.1", "I71.2", "441.1", "441.2"]
EXCLUDE_ICD_PREFIXES = ["I71.3", "I71.4", "I71.5", "I71.6", "441.3", "441.4", "441.6", "441.7"]
DISSECTION_ICD_PREFIXES = ["I71.0", "441.0"]

# TEVAR concept IDs (thoracic endovascular aortic repair)
TEVAR_CONCEPTS = {
    2107426, 2107427, 2211645, 2211646, 3362101, 44783074,
    602737,  602738,  2727179, 2727178, 2727180, 2726364,
    42894843, 42894844, 42894853, 42894852, 42894856, 42894780,
    42894854, 42894855, 42757225,
}

# Thoracic open repair concept IDs (ascending / arch / descending aorta)
THORACIC_OPEN_REPAIR_CONCEPTS = {
    2107595, 2107596, 2107597,
    45889899, 2107411, 2107410, 42753884,
    2107424, 2107408, 709966, 2107113, 2107425,
    2726501, 2726502, 2726503, 2726504,
    42894830, 42894831, 42894832, 42894833,
    2726660, 2727099, 2727100,
    42894868, 42894869, 42894870, 42894872, 42894873,
    2726820, 42894761, 42894755, 42894760, 42894750,
    927191, 709965, 42735923, 2726047, 2727176, 709967, 42766564,
}
THORACIC_SURGERY_CONCEPTS = TEVAR_CONCEPTS | THORACIC_OPEN_REPAIR_CONCEPTS

# ==========================================
# 2. Diameter-threshold specification (single source of truth)
# ==========================================
# Every diameter rule is declared exactly once, here.
#   asc / desc / abd = None -> that region's criterion is DISABLED; it is printed
#                              as "<Region>=off" in every label, never silently
#                              replaced by a default.
#   *_op                    -> comparison operator applied to the measurement.
# Rules are resolved by name from this table, so a label and the numbers behind
# it cannot drift apart.
THRESHOLD_SPECS = {
    'D1': {
        'logic':  'diameter_1',
        'asc':    40.0, 'asc_op':  '>',
        'desc':   35.0, 'desc_op': '>',
        'abd':    None, 'abd_op':  '>',
        'sex_specific': False,
        'asi_asc': None, 'asi_desc': None, 'asi_op': '>',
    },
    'D2': {
        'logic':  'diameter_2',
        'asc':    43.0, 'asc_op':  '>',
        'desc':   38.0, 'desc_op': '>',
        'abd':    None, 'abd_op':  '>',
        'sex_specific': False,
        'asi_asc': None, 'asi_desc': None, 'asi_op': '>',
    },
    'D3': {
        'logic':  'diameter_3',
        'asc':    45.0, 'asc_op':  '>',
        'desc':   40.0, 'desc_op': '>',
        'abd':    None, 'abd_op':  '>',
        'sex_specific': False,
        'asi_asc': None, 'asi_desc': None, 'asi_op': '>',
    },
    'D4': {
        'logic':  'diameter_4',
        'asc':    None, 'asc_op':  '>',      # sex-specific -> asc_male / asc_female
        'desc':   None, 'desc_op': '>',      # sex-specific -> desc_male / desc_female
        'abd':    None, 'abd_op':  '>',
        'sex_specific': True,
        'asc_male':      40.0, 'asc_female':      36.0,
        'desc_male':     29.0, 'desc_female':     26.0,
        'desc_op_male':  '>', 'desc_op_female':  '>',
        'asi_asc': 2.2, 'asi_desc': 1.6, 'asi_op': '>',
    },
}

# D4 needs sex and ASI, so it is computed only in compute_threshold4_performance(),
# strictly from THRESHOLD_SPECS['D4']. Rows with unknown sex cannot be judged by a
# sex-specific rule; that policy is explicit and always reported.
D4_UNKNOWN_SEX_POLICY   = 'fallback'                   # 'fallback' | 'exclude'
D4_UNKNOWN_SEX_FALLBACK = {'asc': 38.0, 'desc': 27.5}  # applied only by 'fallback'

_CMP = {'>': gt, '>=': ge, '<': lt, '<=': le}

LOGIC_TO_THRESHOLD = {spec['logic']: name for name, spec in THRESHOLD_SPECS.items()}


def spec_for_logic(logic):
    """Return the declared spec for a diameter logic; raise instead of guessing."""
    for spec in THRESHOLD_SPECS.values():
        if spec['logic'] == logic:
            return spec
    raise KeyError(
        f"No THRESHOLD_SPECS entry declares logic '{logic}'. Add it to "
        "THRESHOLD_SPECS rather than passing ad-hoc thresholds.")


def _region_term(region, key, spec):
    limit = spec[key]
    if limit is None:
        return f"{region}=off"
    return f"{region}{spec[f'{key}_op']}{limit:g}"


def threshold_label(name):
    """Self-describing label generated from the spec, so text cannot drift."""
    spec = THRESHOLD_SPECS[name]
    if spec['sex_specific']:
        op, asi_op = spec, spec['asi_op']
        return (f"{name} (Asc: M{op['asc_op']}{op['asc_male']:g}/"
                f"F{op['asc_op']}{op['asc_female']:g} or ASI{asi_op}{op['asi_asc']:g}; "
                f"Desc: M{op['desc_op_male']}{op['desc_male']:g}/"
                f"F{op['desc_op_female']}{op['desc_female']:g} or "
                f"ASI{asi_op}{op['asi_desc']:g}; Abd=off)")
    terms = '/'.join(
        _region_term(region, key, spec)
        for region, key in (('Asc', 'asc'), ('Desc', 'desc'), ('Abd', 'abd'))
    )
    return f"{name} ({terms})"


THRESHOLD_LABELS = {name: threshold_label(name) for name in THRESHOLD_SPECS}
# full display label -> short rule name (D1..D4)
SHORT_LABELS     = {THRESHOLD_LABELS[name]: name for name in THRESHOLD_SPECS}


def labeled_thresholds(columns):
    """
    Ordered {display_label: logic} for every declared rule whose prediction column
    is present.  `columns` may be a DataFrame or any iterable of column names.
    """
    cols = set(columns.columns) if isinstance(columns, pd.DataFrame) else set(columns)
    return {THRESHOLD_LABELS[name]: spec['logic']
            for name, spec in THRESHOLD_SPECS.items()
            if f"pred_{spec['logic']}" in cols}


def threshold_spec_text():
    """Human-readable dump of the specification, printed once per run."""
    lines = ["Declared diameter rules (THRESHOLD_SPECS):"]
    for name, spec in THRESHOLD_SPECS.items():
        lines.append(
            f"  {name}  logic={spec['logic']:<11s}  {THRESHOLD_LABELS[name]}")
    lines.append(
        f"  D4 unknown-sex policy: {D4_UNKNOWN_SEX_POLICY}"
        + (f" (asc>{D4_UNKNOWN_SEX_FALLBACK['asc']:g} / "
           f"desc>{D4_UNKNOWN_SEX_FALLBACK['desc']:g} mm)"
           if D4_UNKNOWN_SEX_POLICY == 'fallback' else ""))
    return "\n".join(lines)


# Rules evaluated per CT. Diameter rules carry no inline thresholds:
# is_aneurysm_logic() resolves them by name from THRESHOLD_SPECS.
logics_config = {
    'zone':     {},
    'segments': {},
    **{spec['logic']: {}
       for spec in THRESHOLD_SPECS.values() if not spec['sex_specific']},
}


# ==========================================
# 3. Measurement prediction logic
# ==========================================
def is_aneurysm_logic(group, logic='zone', thresholds=None):
    """
    Evaluate the measurements of one CT against one rule.

    Diameter rules are resolved by name from THRESHOLD_SPECS; `thresholds` must
    stay None for them (an ad-hoc dict would be a second, hidden rule set).
    """
    prediction = 0
    pred_ascending = pred_descending = pred_abdominal = 0
    trigger_reason = None
    max_measured = group['Measured_Value'].max()
    max_excess   = group['Excess_Percentage'].max() if 'Excess_Percentage' in group.columns else 0

    for _, row in group.iterrows():
        raw_region   = str(row['Region']).strip()
        region_lower = raw_region.lower()
        measured     = row['Measured_Value']
        excess_val   = row['Excess_Percentage'] if pd.notna(row.get('Excess_Percentage')) else 0

        is_positive    = False
        current_reason = None

        if logic == 'zone':
            if 'zone' not in region_lower:
                continue
            if excess_val > 50:
                is_positive    = True
                current_reason = f"{raw_region} Excess > 50% ({excess_val})"

        elif logic == 'segments':
            valid_segments = {'ascending', 'arch', 'descending', 'abdominal', 'root'}
            if region_lower not in valid_segments:
                continue
            is_asc  = region_lower == 'ascending'
            is_root = region_lower == 'root'
            is_desc = region_lower == 'descending'
            is_abd  = region_lower == 'abdominal'

            if is_asc or is_root:
                if pd.notna(measured) and measured > 45:
                    is_positive = True
                    current_reason = f"{raw_region} > 45mm ({measured})"
                    pred_ascending = 1
                elif excess_val > 50:
                    is_positive = True
                    current_reason = f"{raw_region} Excess > 50% ({excess_val})"
                    pred_ascending = 1
            else:
                if excess_val > 50:
                    is_positive = True
                    current_reason = f"{raw_region} Excess > 50% ({excess_val})"
                    if is_desc:
                        pred_descending = 1
                    elif is_abd:
                        pred_abdominal = 1

        elif logic.startswith('diameter_'):
            spec = spec_for_logic(logic)
            if spec['sex_specific']:
                raise ValueError(
                    f"'{logic}' ({LOGIC_TO_THRESHOLD[logic]}) is sex/ASI-specific and "
                    "cannot be evaluated from diameter measurements alone; it is "
                    "computed by compute_threshold4_performance().")
            if thresholds is not None:
                raise ValueError(
                    f"Ad-hoc thresholds were passed for '{logic}'. Diameter rules must "
                    "come from THRESHOLD_SPECS only; pass thresholds=None.")

            is_asc  = region_lower == 'ascending'
            is_root = region_lower == 'root'
            is_desc = region_lower == 'descending'
            is_abd  = region_lower == 'abdominal'

            def _fires(limit, op, value):
                return (limit is not None and pd.notna(value)
                        and _CMP[op](value, limit))

            if (is_asc or is_root) and _fires(spec['asc'], spec['asc_op'], measured):
                is_positive = True
                current_reason = current_reason or (
                    f"Ascending/Root {spec['asc_op']} {spec['asc']:g}mm ({measured})")
                pred_ascending = 1
            if is_desc and _fires(spec['desc'], spec['desc_op'], measured):
                is_positive = True
                current_reason = current_reason or (
                    f"Descending {spec['desc_op']} {spec['desc']:g}mm ({measured})")
                pred_descending = 1
            if is_abd and _fires(spec['abd'], spec['abd_op'], measured):
                is_positive = True
                current_reason = current_reason or (
                    f"Abdominal {spec['abd_op']} {spec['abd']:g}mm ({measured})")
                pred_abdominal = 1

        if is_positive:
            prediction = 1
            if trigger_reason is None:
                trigger_reason = current_reason

    return pd.Series({
        'prediction':       int(prediction),
        'reason':           trigger_reason,
        'max_measured_dia': max_measured,
        'max_excess_pct':   max_excess,
        'pred_ascending':   int(pred_ascending),
        'pred_descending':  int(pred_descending),
        'pred_abdominal':   int(pred_abdominal),
    })


# ==========================================
# 4. Helpers
# ==========================================
def read_filtered_csv(filepath, date_cols, filter_col, filter_values,
                      use_cols=None, chunksize=100_000):
    """Read CSV in chunks, keeping only rows where filter_col is in filter_values."""
    if not os.path.exists(filepath):
        print(f"  Warning: {filepath} not found.")
        return pd.DataFrame()
    kwargs = {"chunksize": chunksize, "low_memory": False}
    if date_cols:
        kwargs["parse_dates"] = date_cols
    if use_cols:
        kwargs["usecols"] = use_cols
    dfs = []
    for chunk in pd.read_csv(filepath, **kwargs):
        if filter_values is not None and filter_col in chunk.columns:
            chunk = chunk[chunk[filter_col].isin(filter_values)]
        if not chunk.empty:
            dfs.append(chunk)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_image_id_list(list_path, label=None):
    """Load a newline-delimited image_id list file."""
    if not os.path.exists(list_path):
        print(f"Warning: image_id list not found at {list_path}")
        return set()
    with open(list_path, 'r') as fh:
        ids = {line.strip() for line in fh if line.strip()}
    prefix = f"{label}: " if label else ""
    print(f"Loaded {len(ids)} {prefix}image IDs from:\n  {list_path}")
    return ids


def select_cohort_by_image_ids(df, image_ids, cohort_name):
    """Return rows whose image_id is present in the supplied cohort list."""
    if df is None or df.empty:
        print(f"  {cohort_name}: no input rows available.")
        return df.iloc[0:0].copy() if df is not None else pd.DataFrame()
    cohort = df[df['image_id'].astype(str).str.strip().isin(image_ids)].copy()
    print(f"  {cohort_name}: {len(cohort):,} CTs | {cohort['person_id'].nunique():,} patients")
    return cohort


# ==========================================
# 5. Data loading
# ==========================================
def load_master_table():
    """Load I71/441 cohort patient-level master table (no CT-level rows needed here)."""
    print("Loading I71/441 cohort master table...")
    df_master = pd.read_csv(MASTER_FILE, low_memory=False)
    for col in ['index_date', 'first_proc_date']:
        if col in df_master.columns:
            df_master[col] = pd.to_datetime(df_master[col], errors='coerce')
    print(f"  Master table: {len(df_master)} patients")
    return df_master


def load_all_chest_cts(chest_ct_ids):
    """
    Build the CT-level table from the study-mapping TSV.

    Only chest-enhanced CTs present in the mapping are returned; a CT without a
    person_id and procedure date cannot be labelled.
    """
    print("\nLoading all chest-enhanced CTs from study mapping...")
    if not os.path.exists(STUDY_MAPPING_FILE):
        print(f"  Warning: study mapping not found at {STUDY_MAPPING_FILE}")
        return pd.DataFrame(columns=['image_id', 'person_id', 'procedure_DATETIME'])

    df_map = pd.read_csv(
        STUDY_MAPPING_FILE, sep='\t',
        usecols=["person_id", "image_id", "procedure_DATETIME"],
        low_memory=False,
    )
    df_map['procedure_DATETIME'] = pd.to_datetime(df_map['procedure_DATETIME'], errors='coerce')
    df_map['image_id'] = df_map['image_id'].astype(str).str.strip()

    n_total = len(df_map)
    if chest_ct_ids:
        df_map = df_map[df_map['image_id'].isin(chest_ct_ids)].copy()
    df_map = df_map.dropna(subset=['procedure_DATETIME'])

    print(f"  Study mapping rows   : {n_total:,}")
    print(f"  After chest-CT filter: {len(df_map):,} records "
          f"({df_map['image_id'].nunique():,} unique images, "
          f"{df_map['person_id'].nunique():,} unique patients)")
    return df_map


def load_measurement_data(chest_ct_ids):
    """Load measurement data, filter to INSPECT chest-enhanced CTs, then apply QC."""
    print("\nLoading measurement data...")
    if not os.path.exists(EXCEED_PATH):
        print("  Measurement file not found.")
        return pd.DataFrame()

    df_meas = pd.read_csv(EXCEED_PATH, low_memory=False)
    if 'Dataset' in df_meas.columns:
        df_meas = df_meas[df_meas['Dataset'] == 'INSPECT'].copy()

    for col in ['Measured_Value', 'Excess_Percentage']:
        if col in df_meas.columns:
            df_meas[col] = pd.to_numeric(
                df_meas[col].astype(str).str.replace('%', '', regex=False), errors='coerce'
            )
    df_meas = df_meas.drop_duplicates(subset=['Sample_ID', 'Region'])

    # --- Step 1: filter to chest-enhanced CTs ---
    df_meas['_sid'] = df_meas['Sample_ID'].astype(str).str.strip()
    n_before = df_meas['_sid'].nunique()
    if chest_ct_ids:
        df_meas = df_meas[df_meas['_sid'].isin(chest_ct_ids)].copy()
    n_after = df_meas['_sid'].nunique()
    print(f"  Chest CT filter : {n_before} -> {n_after} unique samples")

    # --- Step 2: QC - require complete thoracic or abdominal measurements ---
    print("  Applying measurement QC (require complete thoracic or abdominal set)...")
    sample_regions = df_meas.groupby('_sid')['Region'].apply(
        lambda x: set(x.str.lower())
    ).to_dict()
    valid = []
    for sid, regions in sample_regions.items():
        has_zone = any('zone' in r for r in regions)
        has_asc  = 'ascending' in regions or 'root' in regions
        has_arch = 'arch' in regions
        has_desc = 'descending' in regions
        has_z123 = any(r in {'zone 1', 'zone 2', 'zone 3'} for r in regions)
        has_abd  = 'abdominal' in regions
        has_z689 = any(r in {'zone 6', 'zone 7', 'zone 8', 'zone 9'} for r in regions)
        if (has_zone and has_asc and has_arch and has_desc and has_z123) or \
           (has_zone and has_abd and has_z689):
            valid.append(sid)
    df_meas = df_meas[df_meas['_sid'].isin(valid)].drop(columns=['_sid'])
    print(f"  After QC        : {df_meas['Sample_ID'].nunique()} samples")
    return df_meas


# ==========================================
# 6. TAA gold-standard labelling
# ==========================================
def extract_taa_diagnoses(target_pids):
    """Return first TAA-specific ICD diagnosis date per patient (T_diag_first)."""
    cond_path = os.path.join(DATA_DIR, "condition_occurrence.csv")
    print("\nExtracting TAA diagnoses (T_diag_first) from condition_occurrence...")
    use_cols = ["person_id", "condition_source_value", "condition_start_DATE"]
    df_cond  = read_filtered_csv(
        cond_path, ["condition_start_DATE"], "person_id", target_pids, use_cols
    )
    if df_cond.empty:
        return pd.DataFrame(columns=['person_id', 'T_diag_first', 'taa_icd_code'])

    src  = df_cond['condition_source_value'].astype(str)
    mask = (
        src.str.startswith(tuple(TAA_ICD_PREFIXES),     na=False) &
        ~src.str.startswith(tuple(EXCLUDE_ICD_PREFIXES), na=False)
    )
    taa_df = df_cond[mask].sort_values('condition_start_DATE')
    if taa_df.empty:
        return pd.DataFrame(columns=['person_id', 'T_diag_first', 'taa_icd_code'])

    result = (
        taa_df.groupby('person_id').first().reset_index()
        .rename(columns={
            'condition_start_DATE':  'T_diag_first',
            'condition_source_value': 'taa_icd_code',
        })[['person_id', 'T_diag_first', 'taa_icd_code']]
    )
    print(f"  TAA diagnoses: {len(result)} patients")
    print(f"  ICD distribution (top 10):\n"
          f"{taa_df['condition_source_value'].value_counts().head(10).to_string()}")
    return result


def extract_thoracic_surgery(target_pids):
    """Return first thoracic aortic surgery date per patient (T_surg_first)."""
    proc_path = os.path.join(DATA_DIR, "procedure_occurrence.csv")
    print("Extracting thoracic surgeries (T_surg_first) from procedure_occurrence...")
    use_cols = ["person_id", "procedure_concept_id"]

    # Need to find the correct date column safely
    if not os.path.exists(proc_path):
        return pd.DataFrame(columns=['person_id', 'T_surg_first', 'surg_type'])

    first_row = pd.read_csv(proc_path, nrows=0)
    date_col = 'procedure_DATE' if 'procedure_DATE' in first_row.columns else 'procedure_datetime'
    if date_col not in first_row.columns:
        date_col = 'procedure_date'
    use_cols.append(date_col)

    if 'procedure_source_concept_id' in first_row.columns:
        use_cols.append('procedure_source_concept_id')

    df_proc = read_filtered_csv(
        proc_path, [date_col], "person_id", target_pids, use_cols
    )
    if df_proc.empty:
        return pd.DataFrame(columns=['person_id', 'T_surg_first', 'surg_type'])

    mask = df_proc['procedure_concept_id'].isin(THORACIC_SURGERY_CONCEPTS)
    if 'procedure_source_concept_id' in df_proc.columns:
        mask = mask | df_proc['procedure_source_concept_id'].isin(THORACIC_SURGERY_CONCEPTS)
    surg_df = df_proc[mask].sort_values(date_col)
    if surg_df.empty:
        return pd.DataFrame(columns=['person_id', 'T_surg_first', 'surg_type'])

    first = (
        surg_df.groupby('person_id').first().reset_index()
        .rename(columns={
            date_col:               'T_surg_first',
            'procedure_concept_id': 'surg_concept_id',
        })
    )
    first['surg_type'] = first['surg_concept_id'].apply(
        lambda c: 'TEVAR' if c in TEVAR_CONCEPTS else 'Open_Thoracic'
    )
    print(f"  Thoracic surgeries: {len(first)} patients")
    print(f"  Type distribution:\n{first['surg_type'].value_counts().to_string()}")
    return first[['person_id', 'T_surg_first', 'surg_type']]


def assign_gold_standard_labels(df_images, taa_diag, surg_info, df_master):
    """
    Assign gold-standard TAA labels to each CT using vectorised temporal rules.

    Standard label  (aortic_aneurysm_at_ct):
        A1-1, A1-2, A2-1, B1, B2  -> 1;  all others -> 0

    Ultra-strict label  (label_TAA_ultrastrict):
        A1-2  T_CT in (T_diag_first, T_surg_first)          -> 1
        B2    T_CT > T_diag_first  (no surgery)             -> 1
        High-confidence negatives (negative_strict=1)       -> 0
        Everything else (A1-1, A2-*, B1, ambiguous)         -> NaN (excluded)

    Other columns added: negative_strict, has_taa_event, is_dissection, Dataset.
    """
    print("\nAssigning TAA gold-standard labels (vectorised)...")
    df = df_images.copy()
    for col in ['T_diag_first', 'T_surg_first']:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    df = df.merge(taa_diag[['person_id', 'T_diag_first']], on='person_id', how='left')
    df = df.merge(surg_info[['person_id', 'T_surg_first']], on='person_id', how='left')

    T_CT   = df['procedure_DATETIME']
    T_diag = df['T_diag_first']
    T_surg = df['T_surg_first']
    has_diag = T_diag.notna()
    has_surg = T_surg.notna()

    DD = pd.Timedelta(days=DIAG_WINDOW_DAYS)
    SD = pd.Timedelta(days=SURG_WINDOW_DAYS)
    ND = pd.Timedelta(days=STRICT_NEG_DAYS)

    A1      = has_surg &  has_diag & (T_diag <= T_surg)
    A2      = has_surg & (~has_diag | (T_diag > T_surg))
    cond_A1_1 = A1 & (T_CT >= (T_diag - DD)) & (T_CT <= T_diag)
    cond_A1_2 = A1 & (T_CT >  T_diag)         & (T_CT <= T_surg)
    cond_A2_1 = A2 & (T_CT >= (T_surg - SD))  & (T_CT <= T_surg)
    B       = has_diag & ~has_surg
    cond_B1   = B  & (T_CT >= (T_diag - DD)) & (T_CT <= T_diag)
    cond_B2   = B  & (T_CT >  T_diag)

    label = pd.Series(0, index=df.index, dtype=int)
    label[cond_A1_1 | cond_A1_2 | cond_A2_1 | cond_B1 | cond_B2] = 1
    df['aortic_aneurysm_at_ct'] = label

    # High-confidence negatives
    T_anchor   = pd.concat([T_diag.rename('d'), T_surg.rename('s')], axis=1).min(axis=1)
    neg_strict = pd.Series(0, index=df.index, dtype=int)
    neg_strict[~has_diag & ~has_surg] = 1
    neg_strict[(has_diag | has_surg) & (T_CT < (T_anchor - ND)) & (label == 0)] = 1
    df['negative_strict'] = neg_strict

    # ------------------------------------------------------------------
    # Ultra-strict label: only the highest-certainty positives
    #   A1-2  CT strictly between confirmed diagnosis and surgery
    #   B2    CT after confirmed diagnosis (no surgery ever)
    # A2 cases (surgery without prior diagnosis) are EXCLUDED (NaN).
    # High-confidence negatives are included as 0.
    # All other CTs are excluded (NaN).
    # ------------------------------------------------------------------
    us = pd.Series(np.nan, index=df.index, dtype=float)
    us[cond_A1_2] = 1.0          # between diagnosis and surgery
    us[cond_B2]   = 1.0          # after diagnosis, no surgery
    us[(neg_strict == 1) & us.isna()] = 0.0   # strict negatives -> 0
    df['label_TAA_ultrastrict'] = us

    df['has_taa_event'] = (has_diag | has_surg).astype(int)

    # ------------------------------------------------------------------
    # Override: patients whose cohort-entry ICD (index_dx_code) is in
    # EXCLUDE_ICD_PREFIXES (AAA / thoracoabdominal) are NOT TAA-positive,
    # even if they incidentally have a secondary TAA ICD code in their history.
    # The index code represents the clinically dominant aortic condition that
    # brought the patient into the I71/441 cohort.
    # Effect on each column:
    #   aortic_aneurysm_at_ct  -> 0
    #   negative_strict        -> 1  (high-confidence negative)
    #   label_TAA_ultrastrict  -> 0.0 (included as strict negative)
    #   has_taa_event          -> 0
    # ------------------------------------------------------------------
    if 'index_dx_code' in df_master.columns:
        aaa_pids = set(
            df_master.loc[
                df_master['index_dx_code'].astype(str).str.startswith(
                    tuple(EXCLUDE_ICD_PREFIXES), na=False
                ), 'person_id'
            ]
        )
        # Override ALL CTs from excluded-index patients, regardless of
        # whether a secondary TAA code gave them a T_diag_first.
        aaa_mask  = df['person_id'].isin(aaa_pids)
        n_override = int(aaa_mask.sum())
        if n_override > 0:
            df.loc[aaa_mask, 'aortic_aneurysm_at_ct']  = 0
            df.loc[aaa_mask, 'negative_strict']         = 1
            df.loc[aaa_mask, 'label_TAA_ultrastrict']   = 0.0
            df.loc[aaa_mask, 'has_taa_event']           = 0
            print(f"  Override: {n_override} CTs from AAA-primary patients "
                  f"(index_dx_code in EXCLUDE list) -> forced TAA-negative")

    # is_dissection derived from patient's index ICD code
    if 'index_dx_code' in df_master.columns:
        diss_pids = set(
            df_master.loc[
                df_master['index_dx_code'].astype(str).str.startswith(
                    tuple(DISSECTION_ICD_PREFIXES), na=False
                ), 'person_id'
            ]
        )
        df['is_dissection'] = df['person_id'].isin(diss_pids).astype(int)
    else:
        df['is_dissection'] = 0

    df['Dataset'] = 'INSPECT_I71_441'
    df['image_id'] = df['image_id'].astype(str).str.strip()

    n_pos  = int((df['aortic_aneurysm_at_ct'] == 1).sum())
    n_neg  = int((df['aortic_aneurysm_at_ct'] == 0).sum())
    n_sn   = int((df['negative_strict'] == 1).sum())
    total  = n_pos + n_neg
    n_us_pos = int((df['label_TAA_ultrastrict'] == 1).sum())
    n_us_neg = int((df['label_TAA_ultrastrict'] == 0).sum())
    if total > 0:
        print(f"  {total} CTs  |  TAA+ = {n_pos} ({n_pos / total * 100:.1f}%)"
              f"  |  TAA- = {n_neg}  |  High-conf neg = {n_sn}")
    else:
        print(f"  {total} CTs  |  TAA+ = {n_pos} (N/A%)"
              f"  |  TAA- = {n_neg}  |  High-conf neg = {n_sn}")
    print(f"  Label source: A1-1={int(cond_A1_1.sum())}  A1-2={int(cond_A1_2.sum())}"
          f"  A2-1={int(cond_A2_1.sum())}  B1={int(cond_B1.sum())}  B2={int(cond_B2.sum())}")
    print(f"  Ultra-strict: pos={n_us_pos} (A1-2+B2 only)  neg={n_us_neg}  "
          f"excluded={total - n_us_pos - n_us_neg}")
    return df


# ==========================================
# 7. Metrics
# ==========================================
FIXED_ROWS = [
    'Total CTs (n)', 'TAA Cases (n)',
    'Dissection Count', 'Non-Dissection Count', 'Prevalence (CT-level)',
]
VARIABLE_METRICS = [
    'Detected (TAA %)', 'Detected Ascending Num',
    'Detected Descending Num', 'Detected Abdominal Num',
    'Recall rate (RR) / PPV', 'Accuracy', 'Sensitivity (Recall)',
    'Specificity', 'PPV (Precision)', 'NPV', 'F1 Score', 'AUC',
    'TP', 'FP', 'FN', 'TN',
]
DIAMETER_SUFFIXES = {
    name[-1]: (spec['logic'], THRESHOLD_LABELS[name])
    for name, spec in THRESHOLD_SPECS.items() if not spec['sex_specific']
}
COMBINED_ROWS = FIXED_ROWS + [
    f"{metric} {sfx}" for sfx in ['1', '2', '3'] for metric in VARIABLE_METRICS
]


def compute_metrics(df_subset, logic_name):
    df_eval = df_subset.dropna(subset=['aortic_aneurysm_at_ct']).copy()
    n = len(df_eval)
    if n == 0:
        return {k: 'N/A' for k in VARIABLE_METRICS}

    y_true = df_eval['aortic_aneurysm_at_ct'].astype(int)
    y_pred = df_eval[f'pred_{logic_name}'].fillna(0).astype(int)

    detected_num = int((y_pred == 1).sum())
    detected_pct = detected_num / n * 100

    col_asc  = f'pred_asc_{logic_name}'
    col_desc = f'pred_desc_{logic_name}'
    col_abd  = f'pred_abd_{logic_name}'
    det_asc  = int((df_eval[col_asc]  == 1).sum()) if col_asc  in df_eval.columns else 0
    det_desc = int((df_eval[col_desc] == 1).sum()) if col_desc in df_eval.columns else 0
    det_abd  = int((df_eval[col_abd]  == 1).sum()) if col_abd  in df_eval.columns else 0

    gt_pos     = int((y_true == 1).sum())
    prevalence = gt_pos / n * 100

    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
    except ValueError:
        tn = fp = fn = tp = 0

    acc  = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv  = precision_score(y_true, y_pred, zero_division=0)
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1   = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_pred)
    except ValueError:
        auc = 0.0

    return {
        'Detected (TAA %)':        f"{detected_pct:.2f}% ({detected_num}/{n})",
        'Detected Ascending Num':   det_asc,
        'Detected Descending Num':  det_desc,
        'Detected Abdominal Num':   det_abd,
        'Prevalence':               f"{prevalence:.2f}%",
        'Recall rate (RR) / PPV':   f"{sens:.4f} / {ppv:.4f}",
        'Accuracy':                 f"{acc:.4f}",
        'Sensitivity (Recall)':     f"{sens:.4f}",
        'Specificity':              f"{spec:.4f}",
        'PPV (Precision)':          f"{ppv:.4f}",
        'NPV':                      f"{npv:.4f}",
        'F1 Score':                 f"{f1:.4f}",
        'AUC':                      f"{auc:.4f}",
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
    }


# ==========================================
# 8. Result building
# ==========================================
def assign_confusion_column(frame, col_name, gt, pred):
    """
    TP / FP / FN / TN label column, np.nan where the gold standard is missing.
    Built as an object Series because np.select() cannot promote string choices
    with a float default under NumPy 2.x.
    """
    out = pd.Series(np.nan, index=frame.index, dtype=object)
    out[(gt == 1) & (pred == 1)] = 'TP'
    out[(gt == 0) & (pred == 1)] = 'FP'
    out[(gt == 1) & (pred == 0)] = 'FN'
    out[(gt == 0) & (pred == 0)] = 'TN'
    frame[col_name] = out
    return frame


def build_final_results(df_gold, pred_dfs, logics):
    """Merge the gold standard with the measurement predictions of every rule."""
    final = df_gold.copy()
    final['image_id'] = final['image_id'].astype(str).str.strip()

    for logic_name in logics:
        final = final.merge(
            pred_dfs[logic_name], left_on='image_id', right_on='Sample_ID', how='left'
        )
        if 'Sample_ID' in final.columns:
            final.drop(columns=['Sample_ID'], inplace=True)

        for col in [f'pred_{logic_name}',      f'pred_asc_{logic_name}',
                    f'pred_desc_{logic_name}',  f'pred_abd_{logic_name}']:
            if col in final.columns:
                final[col] = final[col].fillna(0).astype(int)

        gt   = final['aortic_aneurysm_at_ct']
        pred = final[f'pred_{logic_name}']
        assign_confusion_column(final, f'conf_{logic_name}', gt, pred)
    return final


def print_simple_results(df, logic_name):
    """Print the confusion matrix and metrics of one rule for one cohort."""
    df_eval = df.dropna(subset=['aortic_aneurysm_at_ct']).copy()
    print(f"\n{'='*20} LOGIC: {logic_name.upper()} {'='*20}")

    y_true = df_eval['aortic_aneurysm_at_ct'].astype(int)
    y_pred = df_eval[f'pred_{logic_name}']

    def _print_cm(yt, yp, label):
        try:
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            tn_, fp_, fn_, tp_ = cm.ravel()
        except ValueError:
            tn_ = fp_ = fn_ = tp_ = 0
        print(f"\n>>> {label}")
        print(f"  CM: TP={tp_}, FP={fp_}, FN={fn_}, TN={tn_}")
        print(f"  Accuracy:    {accuracy_score(yt, yp):.4f}")
        print(f"  Sensitivity: {recall_score(yt, yp, zero_division=0):.4f}")
        print(f"  Specificity: {tn_/(tn_+fp_) if (tn_+fp_)>0 else 0:.4f}")
        print(f"  PPV:         {precision_score(yt, yp, zero_division=0):.4f}")
        print(f"  F1:          {f1_score(yt, yp, zero_division=0):.4f}")

    _print_cm(y_true, y_pred, "ALL I71/441 Chest CTs")

    # High-confidence subset
    hc = df_eval[(df_eval['aortic_aneurysm_at_ct'] == 1) | (df_eval['negative_strict'] == 1)]
    if len(hc) > 0:
        _print_cm(hc['aortic_aneurysm_at_ct'].astype(int), hc[f'pred_{logic_name}'],
                  f"HIGH-CONFIDENCE SUBSET (n={len(hc)})")

    # TAA-confirmed patients only
    taa = df_eval[df_eval['has_taa_event'] == 1]
    if len(taa) > 0:
        _print_cm(taa['aortic_aneurysm_at_ct'].astype(int), taa[f'pred_{logic_name}'],
                  f"TAA CONFIRMED PATIENTS ONLY (n={len(taa)})")

    if logic_name == 'segments':
        for sub_name, sub_col in [
            ('Ascending Thoracic',  f'pred_asc_{logic_name}'),
            ('Descending Thoracic', f'pred_desc_{logic_name}'),
            ('Abdominal',           f'pred_abd_{logic_name}'),
        ]:
            if sub_col not in df_eval.columns:
                continue
            yp_sub = df_eval[sub_col]
            try:
                cm_s = confusion_matrix(y_true, yp_sub, labels=[0, 1])
                tn_s, fp_s, fn_s, tp_s = cm_s.ravel()
            except ValueError:
                tn_s = fp_s = fn_s = tp_s = 0
            print(f"\n    [ {sub_name} ]")
            print(f"    CM: TP={tp_s}, FP={fp_s}, FN={fn_s}, TN={tn_s}")
            print(f"    Sensitivity: {recall_score(y_true, yp_sub, zero_division=0):.4f}  "
                  f"PPV: {precision_score(y_true, yp_sub, zero_division=0):.4f}")
    print("=" * 60)


# ==========================================
# 9. Summary tables
# ==========================================
def _make_ultrastrict_subset(base_df):
    """
    Build the ultra-strict evaluation subset from base_df.

    label_TAA_ultrastrict (set in assign_gold_standard_labels):
        1.0 -> positive (A1-2 or B2)
        0.0 -> high-confidence negative (negative_strict == 1)
        NaN -> excluded (A1-1, A2-*, B1, ambiguous)
    The value is copied into aortic_aneurysm_at_ct so the metric functions work
    unchanged.
    """
    if 'label_TAA_ultrastrict' not in base_df.columns:
        return base_df.iloc[0:0].copy()
    us = base_df[base_df['label_TAA_ultrastrict'].notna()].copy()
    us['aortic_aneurysm_at_ct'] = us['label_TAA_ultrastrict'].astype(int)
    return us


def _define_analysis_groups(df):
    """
    Ordered {column_label: subset} mapping used by every summary table.
    """
    all_cts  = df.copy()
    all_nd   = df[df['is_dissection'] == 0].copy()
    hc       = df[(df['aortic_aneurysm_at_ct'] == 1) | (df['negative_strict'] == 1)].copy()
    hc_nd    = hc[hc['is_dissection'] == 0].copy()
    taa      = df[df['has_taa_event'] == 1].copy()
    taa_nd   = taa[taa['is_dissection'] == 0].copy()

    # Ultra-strict groups: only A1-2/B2 positives + high-confidence negatives
    us       = _make_ultrastrict_subset(df)
    us_nd    = _make_ultrastrict_subset(df[df['is_dissection'] == 0])

    return {
        'I71-441 (All)':                      all_cts,
        'I71-441 (No Dissection)':            all_nd,
        'I71-441 (High-Confidence)':          hc,
        'I71-441 (High-Conf No Dissection)':  hc_nd,
        'I71-441 (TAA Patients)':             taa,
        'I71-441 (TAA Pts No Dissection)':    taa_nd,
        'I71-441 (Ultra-Strict)':             us,
        'I71-441 (Ultra-Strict No Dissection)': us_nd,
    }


def _fixed_row_data(subset_df):
    """Compute the FIXED_ROWS statistics for a given subset."""
    df_ev  = subset_df.dropna(subset=['aortic_aneurysm_at_ct'])
    n_sub  = len(subset_df)
    n_diss = int(subset_df['is_dissection'].sum())
    gt_pos = int((df_ev['aortic_aneurysm_at_ct'].astype(int) == 1).sum())
    n_ev   = len(df_ev)
    return {
        'Total CTs (n)':        n_sub,
        'TAA Cases (n)':        gt_pos,
        'Dissection Count':     n_diss,
        'Non-Dissection Count': n_sub - n_diss,
        'Prevalence (CT-level)': f"{gt_pos / n_ev * 100:.2f}%" if n_ev > 0 else 'N/A',
    }


def build_segments_summary_table(df):
    """Summary table of the segment rule: one column per analysis group."""
    groups     = _define_analysis_groups(df)
    table_data = {}
    rows       = FIXED_ROWS + VARIABLE_METRICS

    for col_label, subset_df in groups.items():
        row_data = _fixed_row_data(subset_df)
        stats    = compute_metrics(subset_df, 'segments')
        for metric in VARIABLE_METRICS:
            row_data[metric] = stats.get(metric, 'N/A')
        table_data[col_label] = row_data

    return pd.DataFrame(table_data, index=rows)


def build_combined_diameter_table(df):
    """Summary table of the diameter rules D1-D3: one column per analysis group."""
    groups     = _define_analysis_groups(df)
    table_data = {}

    for col_label, subset_df in groups.items():
        row_data = _fixed_row_data(subset_df)
        for sfx, (logic_name, _) in DIAMETER_SUFFIXES.items():
            stats = compute_metrics(subset_df, logic_name)
            for metric in VARIABLE_METRICS:
                row_data[f"{metric} {sfx}"] = stats.get(metric, 'N/A')
        table_data[col_label] = row_data

    return pd.DataFrame(table_data, index=COMBINED_ROWS)


# ==========================================
# 10. Clinical statistics: likelihood ratios, DeLong, DCA
# ==========================================

# ---- Standard-normal CDF (no scipy required; falls back to A&S approximation) ----
try:
    from scipy.stats import norm as _scipy_norm
    def _pnorm(z): return float(_scipy_norm.cdf(z))
except ImportError:
    def _pnorm(z):
        """Abramowitz & Stegun approximation of Phi(z)."""
        t = 1.0 / (1.0 + 0.2316419 * abs(z))
        poly = t * (0.319381530 + t * (-0.356563782 +
               t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
        cdf = 1.0 - (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * z * z) * poly
        return float(cdf if z >= 0 else 1.0 - cdf)


def _delong_auc_variance(y_true, y_score):
    """
    DeLong (1988) structural-component AUC variance.
    Returns (auc, variance).  y_score must be continuous.
    """
    y_true  = np.asarray(y_true,  dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n1, n0  = len(pos_idx), len(neg_idx)
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan
    sp, sn = y_score[pos_idx], y_score[neg_idx]
    # Placement values: V10[i] = P(X_i > Y) + 0.5*P(X_i == Y)
    V10 = np.array([np.mean(sp[i] > sn) + 0.5 * np.mean(sp[i] == sn)
                    for i in range(n1)])
    V01 = np.array([np.mean(sp > sn[j]) + 0.5 * np.mean(sp == sn[j])
                    for j in range(n0)])
    auc = float(np.mean(V10))
    var = float(np.var(V10, ddof=1) / n1 + np.var(V01, ddof=1) / n0)
    return auc, var


def delong_test_independent(y_true_a, y_score_a, y_true_b, y_score_b):
    """
    Compare two AUCs from independent samples (different eras / groups).
    Returns (auc_a, auc_b, z_stat, p_value, 95%-CI-of-difference).
    """
    auc_a, var_a = _delong_auc_variance(y_true_a, y_score_a)
    auc_b, var_b = _delong_auc_variance(y_true_b, y_score_b)
    if np.isnan(var_a) or np.isnan(var_b) or (var_a + var_b) == 0:
        return auc_a, auc_b, np.nan, np.nan, (np.nan, np.nan)
    se   = float(np.sqrt(var_a + var_b))
    z    = float((auc_a - auc_b) / se)
    pval = float(2.0 * (1.0 - _pnorm(abs(z))))
    ci   = (round(auc_a - auc_b - 1.96 * se, 4),
            round(auc_a - auc_b + 1.96 * se, 4))
    return round(auc_a, 4), round(auc_b, 4), round(z, 3), round(pval, 4), ci


def analyze_clinical_statistics(final_results, suffix=""):
    """
    Clinical statistics for each era x diameter rule.

    1. Likelihood ratios
         LR+ = Sens / (1 - Spec),  LR- = (1 - Sens) / Spec,
       with 95% CI from the log-normal approximation.

    2. DeLong test for the independent era groups (2006-2010 vs 2011-2022),
       H0: AUC_early == AUC_late.

    3. Decision curve analysis, net benefit on pt in [0.01, 0.50]
         NB_model(pt) = Sens * prev - (1 - Spec) * (1 - prev) * pt / (1 - pt)
         NB_all(pt)   = prev - (1 - prev) * pt / (1 - pt)
         NB_none(pt)  = 0

    Outputs: taa_clinical_lr{suffix}.csv, taa_delong_results{suffix}.csv,
             taa_dca_netbenefit{suffix}.csv
    """
    if final_results is None or final_results.empty:
        print("  No data for clinical statistics.")
        return

    print(f"\n{'#'*70}")
    print("CLINICAL STATISTICS: LR  |  DeLong  |  DCA Net Benefit")
    print(f"{'#'*70}")
    print("  Input cohort is used as-is (no extra No-Dissection filtering).")

    df = final_results.copy()
    df['procedure_DATETIME'] = pd.to_datetime(
        df.get('procedure_DATETIME', pd.NaT), errors='coerce')
    df = df.dropna(subset=['procedure_DATETIME', 'aortic_aneurysm_at_ct'])
    df['year'] = df['procedure_DATETIME'].dt.year

    ERA_MAP = {'2006-2010': (2006, 2010), '2011-2022': (2011, 2022)}
    df['era'] = None
    for ename, (y0, y1) in ERA_MAP.items():
        df.loc[(df['year'] >= y0) & (df['year'] <= y1), 'era'] = ename

    THRESHOLDS = labeled_thresholds(df)
    ERA_ORDER = list(ERA_MAP.keys()) + ['All']

    # ------------------------------------------------------------------ #
    # 1. LR+ / LR-
    # ------------------------------------------------------------------ #
    def _lr_ci(lr, n_pos, n_neg, tp, fp, fn, tn):
        """95% CI for LR using log-normal approximation."""
        if lr <= 0 or np.isinf(lr):
            return np.nan, np.nan
        se_log = np.sqrt(1/max(tp,1) - 1/max(n_pos,1) +
                         1/max(fp,1) - 1/max(n_neg,1))
        lo = np.exp(np.log(lr) - 1.96 * se_log)
        hi = np.exp(np.log(lr) + 1.96 * se_log)
        return round(lo, 3), round(hi, 3)

    print(f"\n{'='*70}")
    print("1. LIKELIHOOD RATIOS (LR+, LR-)")
    print(f"{'='*70}")
    hdr = (f"  {'Era':12s}  {'Threshold':22s}  "
           f"{'Sens':8s}  {'Spec':8s}  "
           f"{'LR+':12s}  {'LR-':12s}")
    print(hdr)
    print("  " + "-"*90)

    lr_rows = []
    for era_label in ERA_ORDER:
        sub = df if era_label == 'All' else df[df['era'] == era_label]
        ev  = sub.dropna(subset=['aortic_aneurysm_at_ct'])
        if len(ev) == 0:
            continue
        n   = len(ev)
        for tl, logic in THRESHOLDS.items():
            col = f'pred_{logic}'
            if col not in ev.columns:
                continue
            yt = ev['aortic_aneurysm_at_ct'].astype(int)
            yp = ev[col].fillna(0).astype(int)
            try:
                tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            except ValueError:
                tn = fp = fn = tp = 0
            n_pos = int(yt.sum()); n_neg = n - n_pos
            sens = tp / max(n_pos, 1)
            spec = tn / max(n_neg, 1)
            lr_p = sens / max(1 - spec, 1e-9)
            lr_m = (1 - sens) / max(spec, 1e-9)
            lo_p, hi_p = _lr_ci(lr_p, n_pos, n_neg, tp, fp, fn, tn)
            lo_m, hi_m = _lr_ci(lr_m, n_pos, n_neg, fn, tn, tp, fp)
            lrp_str = f"{lr_p:.2f} [{lo_p}-{hi_p}]"
            lrm_str = f"{lr_m:.2f} [{lo_m}-{hi_m}]"
            print(f"  {era_label:12s}  {tl:22s}  "
                  f"{sens:.4f}    {spec:.4f}    "
                  f"{lrp_str:20s}  {lrm_str}")
            lr_rows.append(dict(era=era_label, threshold=tl, logic=logic,
                                n=n, n_pos=n_pos, n_neg=n_neg,
                                Sensitivity=round(sens, 4),
                                Specificity=round(spec, 4),
                                LR_plus=round(lr_p, 3),
                                LR_plus_lo=lo_p, LR_plus_hi=hi_p,
                                LR_minus=round(lr_m, 3),
                                LR_minus_lo=lo_m, LR_minus_hi=hi_m))

    if lr_rows:
        pd.DataFrame(lr_rows).to_csv(os.path.join(OUTPUT_DIR, f'taa_clinical_lr{suffix}.csv'),
                                     index=False, encoding='utf-8-sig')
        print(f"\n  Saved: taa_clinical_lr{suffix}.csv")

    # ------------------------------------------------------------------ #
    # 2. DeLong test: 2006-2010 vs 2011-2022
    #   (a) binary AUC from pred_{logic}, matching the era summary table
    #   (b) continuous AUC from max_dia_{logic}, a proper ranking score
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("2. DeLong TEST  (2006-2010  vs  2011-2022,  independent samples)")
    print("   Note: AUC_binary matches taa_era_threshold_table.csv exactly.")
    print("   AUC_continuous uses max measured diameter as a ranked score.")
    print(f"{'='*70}")

    delong_rows = []
    early_df = df[df['era'] == '2006-2010'].dropna(subset=['aortic_aneurysm_at_ct'])
    late_df  = df[df['era'] == '2011-2022'].dropna(subset=['aortic_aneurysm_at_ct'])

    for tl, logic in THRESHOLDS.items():
        pred_col  = f'pred_{logic}'
        cont_col  = f'max_dia_{logic}'
        if cont_col not in df.columns:
            cont_col = f'max_excess_{logic}'

        if pred_col not in df.columns:
            print(f"  {tl:22s}  prediction column missing - skipped.")
            continue

        y_e = early_df['aortic_aneurysm_at_ct'].astype(int).values
        y_l = late_df['aortic_aneurysm_at_ct'].astype(int).values

        # --- (a) Binary AUC (matches era table) ---
        s_e_bin = early_df[pred_col].fillna(0).values
        s_l_bin = late_df[pred_col].fillna(0).values
        auc_e_b, auc_l_b, z_b, p_b, ci_b = delong_test_independent(
            y_e, s_e_bin, y_l, s_l_bin)

        # --- (b) Continuous AUC (proper ROC score) ---
        auc_e_c = auc_l_c = z_c = p_c = np.nan
        ci_c = (np.nan, np.nan)
        if cont_col in df.columns:
            s_e_c = early_df[cont_col].fillna(0).values
            s_l_c = late_df[cont_col].fillna(0).values
            auc_e_c, auc_l_c, z_c, p_c, ci_c = delong_test_independent(
                y_e, s_e_c, y_l, s_l_c)

        def _fmt(v): return f"{v:.4f}" if not np.isnan(v) else 'N/A'
        sig_b = '***' if p_b < 0.001 else '**' if p_b < 0.01 else '*' if p_b < 0.05 else 'ns'
        sig_c = '***' if p_c < 0.001 else '**' if p_c < 0.01 else '*' if p_c < 0.05 else 'ns'

        print(f"\n  Threshold: {tl}")
        print(f"  {'':6s}  {'AUC_early':10s}  {'AUC_late':10s}  "
              f"{'Z':8s}  {'p-value':10s}  sig   95%-CI (diff)")
        print(f"  {'binary':6s}  {_fmt(auc_e_b):10s}  {_fmt(auc_l_b):10s}  "
              f"{_fmt(z_b):8s}  {_fmt(p_b):10s}  {sig_b:3s}  [{ci_b[0]}, {ci_b[1]}]")
        print(f"  {'contns':6s}  {_fmt(auc_e_c):10s}  {_fmt(auc_l_c):10s}  "
              f"{_fmt(z_c):8s}  {_fmt(p_c):10s}  {sig_c:3s}  [{ci_c[0]}, {ci_c[1]}]")

        delong_rows.append(dict(
            threshold=tl, logic=logic,
            # binary (matches era table)
            AUC_early_binary=auc_e_b,  AUC_late_binary=auc_l_b,
            Z_binary=z_b,              p_binary=p_b,
            sig_binary=sig_b,          CI_lo_binary=ci_b[0], CI_hi_binary=ci_b[1],
            # continuous (proper ROC)
            AUC_early_continuous=auc_e_c, AUC_late_continuous=auc_l_c,
            Z_continuous=z_c,             p_continuous=p_c,
            sig_continuous=sig_c,
            CI_lo_continuous=ci_c[0],     CI_hi_continuous=ci_c[1],
        ))

    if delong_rows:
        pd.DataFrame(delong_rows).to_csv(
            os.path.join(OUTPUT_DIR, f'taa_delong_results{suffix}.csv'),
            index=False, encoding='utf-8-sig')
        print(f"\n  Saved: taa_delong_results{suffix}.csv")

    # ------------------------------------------------------------------ #
    # 3. Decision Curve Analysis  -  Net Benefit curves
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("3. DECISION CURVE ANALYSIS  (Net Benefit)")
    print(f"{'='*70}")

    pt_grid   = np.linspace(0.01, 0.50, 200)
    dca_rows  = []

    # Build (sens, spec, prevalence) per era x threshold
    model_params = {}
    for era_label in list(ERA_MAP.keys()) + ['All']:
        sub = df if era_label == 'All' else df[df['era'] == era_label]
        ev  = sub.dropna(subset=['aortic_aneurysm_at_ct'])
        if len(ev) == 0:
            continue
        n     = len(ev)
        prev  = float((ev['aortic_aneurysm_at_ct'].astype(int) == 1).sum()) / n
        for tl, logic in THRESHOLDS.items():
            col = f'pred_{logic}'
            if col not in ev.columns:
                continue
            yt = ev['aortic_aneurysm_at_ct'].astype(int)
            yp = ev[col].fillna(0).astype(int)
            try:
                tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            except ValueError:
                tn = fp = fn = tp = 0
            sens = tp / max(int(yt.sum()), 1)
            spec = tn / max(n - int(yt.sum()), 1)
            model_params[(era_label, tl)] = dict(sens=sens, spec=spec, prev=prev, n=n)

    # Print NB at a few representative pt values
    representative_pts = [0.05, 0.10, 0.15, 0.20, 0.30]
    for era_label in list(ERA_MAP.keys()) + ['All']:
        sub = df if era_label == 'All' else df[df['era'] == era_label]
        ev  = sub.dropna(subset=['aortic_aneurysm_at_ct'])
        if len(ev) == 0:
            continue
        n    = len(ev)
        prev = float((ev['aortic_aneurysm_at_ct'].astype(int) == 1).sum()) / n
        print(f"\n  Era: {era_label}  (prevalence={prev:.3f}, n={n:,})")
        print(f"  {'pt':6s}  {'NB_all':9s}  " +
              "  ".join(f"NB {SHORT_LABELS.get(tl, tl):12s}" for tl in THRESHOLDS))
        print(f"  {'-'*6}  {'-'*9}  " + "  ".join(['-'*16] * len(THRESHOLDS)))

        for pt in representative_pts:
            w       = pt / (1.0 - pt)
            nb_all  = prev - (1 - prev) * w
            parts   = [f"  {pt:.2f}   {nb_all:+.4f}   "]
            for tl, logic in THRESHOLDS.items():
                p_ = model_params.get((era_label, tl))
                if p_ is None:
                    parts.append("  N/A             ")
                    continue
                nb_m = p_['sens'] * p_['prev'] - (1 - p_['spec']) * (1 - p_['prev']) * w
                nb_m = max(nb_m, 0)          # clip to 0 (never worse than treat-none)
                parts.append(f"{nb_m:+.4f}          ")
                dca_rows.append(dict(era=era_label, threshold=tl, logic=logic,
                                     pt=pt, NB_model=round(nb_m, 5),
                                     NB_all=round(max(nb_all, 0), 5),
                                     NB_none=0, prev=round(prev, 4)))
            print("".join(parts))

    # Full grid for CSV
    for (era_label, tl), p_ in model_params.items():
        for pt in pt_grid:
            w      = pt / (1.0 - pt)
            nb_m   = p_['sens'] * p_['prev'] - (1 - p_['spec']) * (1 - p_['prev']) * w
            nb_all = p_['prev'] - (1 - p_['prev']) * w
            dca_rows.append(dict(era=era_label, threshold=tl, logic=THRESHOLDS[tl],
                                 pt=round(pt, 4),
                                 NB_model=round(max(nb_m, 0), 6),
                                 NB_all=round(max(nb_all, 0), 6),
                                 NB_none=0, prev=round(p_['prev'], 4)))

    if dca_rows:
        df_dca = pd.DataFrame(dca_rows).drop_duplicates()
        df_dca.to_csv(os.path.join(OUTPUT_DIR, f'taa_dca_netbenefit{suffix}.csv'),
                      index=False, encoding='utf-8-sig')
        print(f"\n  Saved: taa_dca_netbenefit{suffix}.csv")


# ==========================================
# 11. Era stratification and threshold sensitivity
# ==========================================
ERA_DEFS = {
    '2006-2010': (2006, 2010),
    '2011-2022': (2011, 2022),
    '2023+':     (2023, 9999),
}


def analyze_era_threshold_comparison(final_results, suffix=""):
    """
    Diameter-rule performance across calendar eras.

    Part 1  era x rule metric table (sensitivity, PPV, LR+, specificity, AUC)
    Part 2  delta table: 2011-2022 minus 2006-2010
    Part 3  precision-recall points per era x rule (early and late eras only)

    Outputs: taa_era_threshold_table{suffix}.csv, taa_era_pr_points{suffix}.csv,
             taa_era_delta{suffix}.csv
    """
    if final_results is None or final_results.empty:
        print("  No data available for era analysis.")
        return

    print(f"\n{'#'*70}")
    print("ERA STRATIFICATION & THRESHOLD SENSITIVITY ANALYSIS")
    print(f"{'#'*70}")
    print("  Input cohort is used as-is (no extra No-Dissection filtering).")

    df = final_results.copy()
    df['procedure_DATETIME'] = pd.to_datetime(
        df.get('procedure_DATETIME', pd.NaT), errors='coerce'
    )
    df = df.dropna(subset=['procedure_DATETIME', 'aortic_aneurysm_at_ct'])
    df['year'] = df['procedure_DATETIME'].dt.year

    df['era'] = None
    for era_name, (y0, y1) in ERA_DEFS.items():
        df.loc[(df['year'] >= y0) & (df['year'] <= y1), 'era'] = era_name

    # Declared rules only (D4 included automatically when its column exists)
    diameter_thresholds = labeled_thresholds(df)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _f(v):
        """Parse the leading float out of a formatted metric string."""
        try:
            return float(str(v).split('/')[0].strip().rstrip('%'))
        except Exception:
            return np.nan

    def _lr_plus_from_metrics(m):
        try:
            sens = float(m.get('Sensitivity (Recall)', 'nan'))
            spec = float(m.get('Specificity', 'nan'))
            if np.isnan(sens) or np.isnan(spec):
                return np.nan
            return sens / max(1.0 - spec, 1e-9)
        except Exception:
            return np.nan

    # ------------------------------------------------------------------ #
    # Part 1 - performance table  (uses compute_metrics() for full set)
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("PART 1: Era x Threshold Performance")
    print(f"{'='*70}")

    REQUIRED_METRICS = [
        'Recall rate (RR) / PPV', 'Accuracy',
        'Sensitivity (Recall)', 'Specificity',
        'PPV (Precision)', 'NPV', 'F1 Score', 'AUC',
        'TP', 'FP', 'FN', 'TN',
    ]

    all_rows = []
    era_order = list(ERA_DEFS.keys()) + ['All']

    for era_label in era_order:
        era_df = df if era_label == 'All' else df[df['era'] == era_label]
        ev     = era_df.dropna(subset=['aortic_aneurysm_at_ct'])
        if len(ev) == 0:
            continue
        n_era = len(ev)
        n_pos = int((ev['aortic_aneurysm_at_ct'].astype(int) == 1).sum())
        print(f"\n  Era: {era_label}  "
              f"(n={n_era:,} CTs | TAA+={n_pos} | prev={n_pos/n_era*100:.1f}%)")
        print(f"  {'Threshold':22s}  {'RR/PPV':16s}  {'Accuracy':9s}  "
              f"{'Sensitivity':11s}  {'Specificity':11s}  {'PPV':9s}  "
              f"{'NPV':9s}  {'LR+':9s}  {'AUC':7s}  TP   FP   FN   TN")
        print("  " + "-"*140)

        for thresh_label, logic in diameter_thresholds.items():
            col = f'pred_{logic}'
            if col not in era_df.columns:
                continue
            m = compute_metrics(era_df, logic)
            if m.get('Sensitivity (Recall)', 'N/A') == 'N/A':
                continue
            lr_plus = _lr_plus_from_metrics(m)
            lr_plus_str = f"{lr_plus:.3f}" if not np.isnan(lr_plus) else 'N/A'
            print(f"  {thresh_label:22s}  "
                  f"{m['Recall rate (RR) / PPV']:16s}  "
                  f"{m['Accuracy']:9s}  "
                  f"{m['Sensitivity (Recall)']:11s}  "
                  f"{m['Specificity']:11s}  "
                  f"{m['PPV (Precision)']:9s}  "
                  f"{m['NPV']:9s}  "
                  f"{lr_plus_str:9s}  "
                  f"{m['AUC']:7s}  "
                  f"{m['TP']:4d} {m['FP']:4d} {m['FN']:4d} {m['TN']:4d}")
            all_rows.append(dict(
                era=era_label, threshold=thresh_label, logic=logic,
                n_cts=n_era, n_pos=n_pos,
                **{k: m[k] for k in REQUIRED_METRICS if k in m},
                LR_plus=round(lr_plus, 4) if not np.isnan(lr_plus) else np.nan
            ))

    # ------------------------------------------------------------------ #
    # Part 2 - Delta: 2011-2022 minus 2006-2010
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("PART 2: Delta Analysis  (2011-2022  minus  2006-2010)")
    print(f"{'='*70}")

    # Keys to compare; parse floats from formatted strings via _f()
    metrics_cmp = [
        ('Sensitivity (Recall)', 'Sensitivity'),
        ('PPV (Precision)',       'PPV'),
        ('LR_plus',               'LR+'),
        ('Specificity',           'Specificity'),
        ('Accuracy',              'Accuracy'),
        ('NPV',                   'NPV'),
    ]
    early_map = {r['threshold']: r for r in all_rows if r['era'] == '2006-2010'}
    late_map  = {r['threshold']: r for r in all_rows if r['era'] == '2011-2022'}

    delta_rows = []
    hdr = "  " + f"{'Threshold':22s}" + "".join(f"  delta{short:12s}" for _, short in metrics_cmp)
    print(hdr)
    print("  " + "-"*100)
    for tl in diameter_thresholds:
        if tl not in early_map or tl not in late_map:
            continue
        e, l = early_map[tl], late_map[tl]
        d = {}
        for full, short in metrics_cmp:
            if full == 'LR_plus':
                lv = float(l.get('LR_plus', np.nan))
                evv = float(e.get('LR_plus', np.nan))
                d[short] = round(lv - evv, 4) if not (np.isnan(lv) or np.isnan(evv)) else np.nan
            else:
                d[short] = round(_f(l[full]) - _f(e[full]), 4)
        print("  " + f"{tl:22s}" + "".join(f"  {d[s]:+.4f}         " for _, s in metrics_cmp))
        delta_rows.append(dict(threshold=tl, **{f'delta_{s}': d[s] for _, s in metrics_cmp}))

    # ------------------------------------------------------------------ #
    # Part 3 - Precision-Recall points (early & late only)
    # ------------------------------------------------------------------ #
    pr_rows = [
        dict(era=r['era'], threshold=r['threshold'], logic=r['logic'],
             Recall=_f(r.get('Sensitivity (Recall)', 'nan')),
             Precision=_f(r.get('PPV (Precision)', 'nan')),
             LR_plus=float(r.get('LR_plus', np.nan)),
             Specificity=_f(r.get('Specificity', 'nan')),
             Accuracy=_f(r.get('Accuracy', 'nan')),
             NPV=_f(r.get('NPV', 'nan')),
             AUC=_f(r.get('AUC', 'nan')),
             TP=r.get('TP', None), FP=r.get('FP', None),
             FN=r.get('FN', None), TN=r.get('TN', None),
             n_pos=r.get('n_pos', None), n_cts=r.get('n_cts', None))
        for r in all_rows if r['era'] in ('2006-2010', '2011-2022')
    ]

    # ------------------------------------------------------------------ #
    # Save CSVs
    # ------------------------------------------------------------------ #
    if all_rows:
        pd.DataFrame(all_rows).to_csv(
            os.path.join(OUTPUT_DIR, f'taa_era_threshold_table{suffix}.csv'),
            index=False, encoding='utf-8-sig')
        print(f"\nSaved: taa_era_threshold_table{suffix}.csv")
    if pr_rows:
        pd.DataFrame(pr_rows).to_csv(os.path.join(OUTPUT_DIR, f'taa_era_pr_points{suffix}.csv'),
                                     index=False, encoding='utf-8-sig')
        print(f"Saved: taa_era_pr_points{suffix}.csv")
    if delta_rows:
        pd.DataFrame(delta_rows).to_csv(os.path.join(OUTPUT_DIR, f'taa_era_delta{suffix}.csv'),
                                        index=False, encoding='utf-8-sig')
        print(f"Saved: taa_era_delta{suffix}.csv")


# ==========================================
# 12. Diameter distribution by CT category and period
# ==========================================
def analyze_diameter_distributions(df_meas, df_gold_full, surg_info=None):
    """
    Compute per-region aortic diameter statistics stratified by:
      - CT category : TAA Positive | Healthy (high-conf negative) | Pre-surgery
      - Time period : 2000-2010 | 2011-2022 | 2023+  (plus 'All')

    For each stratum: n, mean (SD), median [Q1-Q3]  in mm.

    Outputs: taa_diameter_distribution.csv, taa_diameter_distribution_wide.csv
    """
    print(f"\n{'#'*70}")
    print("DIAMETER DISTRIBUTION BY CATEGORY AND TIME PERIOD")
    print(f"{'#'*70}")

    # ------------------------------------------------------------------ #
    # 1. Measurement pivot: image_id x region -> max diameter (mm)
    # ------------------------------------------------------------------ #
    KEY_REGIONS = ['ascending', 'root', 'arch', 'descending', 'abdominal']
    mf = df_meas[df_meas['Region'].str.lower().isin(KEY_REGIONS)].copy()
    mf['_region'] = mf['Region'].str.lower().replace('root', 'ascending')
    mf['_sid']    = mf['Sample_ID'].astype(str).str.strip()
    pivot = (
        mf.groupby(['_sid', '_region'])['Measured_Value']
        .max().unstack('_region').reset_index()
        .rename(columns={'_sid': 'image_id'})
    )
    pivot.columns.name = None
    region_cols = [r for r in ['ascending', 'arch', 'descending', 'abdominal']
                   if r in pivot.columns]

    # ------------------------------------------------------------------ #
    # 2. Merge gold-standard labels + scan datetime
    # ------------------------------------------------------------------ #
    gold_cols = ['image_id', 'person_id', 'procedure_DATETIME',
                 'aortic_aneurysm_at_ct', 'negative_strict']
    gold = df_gold_full[[c for c in gold_cols if c in df_gold_full.columns]].copy()
    gold['image_id']           = gold['image_id'].astype(str).str.strip()
    gold['person_id']          = pd.to_numeric(gold['person_id'], errors='coerce')
    gold['procedure_DATETIME'] = pd.to_datetime(gold['procedure_DATETIME'], errors='coerce')

    df = pivot.merge(gold, on='image_id', how='left')
    df = df.dropna(subset=['procedure_DATETIME'])

    # ------------------------------------------------------------------ #
    # 3. Build best-available surgery cutoff per patient
    # ------------------------------------------------------------------ #
    surg_frames = []
    if surg_info is not None and not surg_info.empty:
        s = surg_info[['person_id', 'T_surg_first']].copy()
        s['person_id']   = pd.to_numeric(s['person_id'], errors='coerce')
        s['surg_cutoff'] = pd.to_datetime(s['T_surg_first'], errors='coerce')
        surg_frames.append(s[['person_id', 'surg_cutoff']].dropna())

    if os.path.exists(MASTER_FILE):
        _m = pd.read_csv(MASTER_FILE, low_memory=False,
                         usecols=['person_id', 'first_proc_date'])
        _m['person_id']   = pd.to_numeric(_m['person_id'], errors='coerce')
        _m['surg_cutoff'] = pd.to_datetime(_m['first_proc_date'], errors='coerce')
        surg_frames.append(_m[['person_id', 'surg_cutoff']].dropna())

    if surg_frames:
        surg_best = (
            pd.concat(surg_frames)
            .groupby('person_id')['surg_cutoff'].min()
            .reset_index()
        )
        df['_pid_num'] = pd.to_numeric(df['person_id'], errors='coerce')
        df = df.merge(surg_best, left_on='_pid_num', right_on='person_id',
                      how='left', suffixes=('', '_surg'))
        df.drop(columns=[c for c in ['person_id_surg', '_pid_num'] if c in df.columns],
                inplace=True)
    else:
        df['surg_cutoff'] = pd.NaT

    df['had_surgery']  = df['surg_cutoff'].notna().astype(int)
    df['is_presurgery'] = (
        (df['had_surgery'] == 1) &
        (df['procedure_DATETIME'] <= df['surg_cutoff'])
    )

    # ------------------------------------------------------------------ #
    # 4. CT category flags  (can overlap)
    # ------------------------------------------------------------------ #
    df['cat_taa']     = (df['aortic_aneurysm_at_ct'] == 1).astype(int)
    df['cat_healthy'] = (
        (df.get('negative_strict', pd.Series(0, index=df.index)) == 1) &
        (df['aortic_aneurysm_at_ct'] == 0) &
        (df['had_surgery'] == 0)
    ).astype(int)
    df['cat_presurg'] = df['is_presurgery'].astype(int)

    # ------------------------------------------------------------------ #
    # 5. Time-period column
    # ------------------------------------------------------------------ #
    yr = df['procedure_DATETIME'].dt.year
    df['period'] = pd.cut(
        yr, bins=[1999, 2010, 2022, 9999],
        labels=['2000-2010', '2011-2022', '2023+']
    )

    # ------------------------------------------------------------------ #
    # 6. Stats helper
    # ------------------------------------------------------------------ #
    def _stats(series):
        v = series.dropna()
        if len(v) == 0:
            return dict(n=0, mean=np.nan, sd=np.nan,
                        median=np.nan, q1=np.nan, q3=np.nan)
        return dict(n=int(len(v)),
                    mean=round(float(v.mean()), 1),
                    sd=round(float(v.std()), 1),
                    median=round(float(v.median()), 1),
                    q1=round(float(v.quantile(0.25)), 1),
                    q3=round(float(v.quantile(0.75)), 1))

    # ------------------------------------------------------------------ #
    # 7. Print & collect results
    # ------------------------------------------------------------------ #
    categories = {
        'TAA Positive':           df[df['cat_taa']     == 1],
        'Healthy (High-Conf Neg)': df[df['cat_healthy'] == 1],
        'Pre-surgery':            df[df['cat_presurg'] == 1],
    }
    period_labels = ['2000-2010', '2011-2022', '2023+', 'All']
    all_rows = []

    for cat_name, cat_df in categories.items():
        n_cts = len(cat_df)
        n_pts = cat_df['person_id'].nunique()
        print(f"\n{'='*60}")
        print(f"  Category: {cat_name}  (total: {n_cts:,} CTs, {n_pts:,} patients)")
        print(f"{'='*60}")

        for plabel in period_labels:
            if plabel == 'All':
                sub = cat_df
            else:
                sub = cat_df[cat_df['period'] == plabel]
            if len(sub) == 0:
                continue

            n_sub = len(sub)
            n_sub_pts = sub['person_id'].nunique()
            print(f"\n  Period: {plabel}  (n={n_sub:,} CTs, {n_sub_pts:,} patients)")
            print(f"  {'Region':12s}  {'n':6s}  {'Mean (SD)':22s}  Median [Q1-Q3]")
            print(f"  {'-'*12}  {'-'*6}  {'-'*22}  {'-'*26}")

            for region in region_cols:
                s = _stats(sub[region])
                if s['n'] == 0:
                    continue
                mean_sd  = f"{s['mean']:.1f} ({s['sd']:.1f}) mm"
                med_iqr  = f"{s['median']:.1f} [{s['q1']:.1f}-{s['q3']:.1f}] mm"
                print(f"  {region:12s}  {s['n']:6,d}  {mean_sd:22s}  {med_iqr}")
                all_rows.append({
                    'category':      cat_name,
                    'period':        plabel,
                    'region':        region,
                    'n':             s['n'],
                    'mean_mm':       s['mean'],
                    'sd_mm':         s['sd'],
                    'median_mm':     s['median'],
                    'q1_mm':         s['q1'],
                    'q3_mm':         s['q3'],
                    'mean_SD':       f"{s['mean']:.1f} ({s['sd']:.1f})",
                    'median_IQR':    f"{s['median']:.1f} [{s['q1']:.1f}-{s['q3']:.1f}]",
                })

    # ------------------------------------------------------------------ #
    # 8. Save long-format CSV + wide pivot
    # ------------------------------------------------------------------ #
    if all_rows:
        df_out = pd.DataFrame(all_rows)
        df_out.to_csv(os.path.join(OUTPUT_DIR, 'taa_diameter_distribution.csv'),
                      index=False, encoding='utf-8-sig')
        print(f"\nSaved: taa_diameter_distribution.csv  ({len(df_out)} rows)")

        # Wide pivot for easy copy-paste: rows = categoryxperiod, cols = region stats
        try:
            wide = df_out.pivot_table(
                index=['category', 'period'],
                columns='region',
                values=['n', 'mean_mm', 'sd_mm', 'median_mm', 'q1_mm', 'q3_mm'],
                aggfunc='first'
            )
            wide.columns = ['_'.join(c) for c in wide.columns]
            wide = wide.reset_index()
            wide.to_csv(os.path.join(OUTPUT_DIR, 'taa_diameter_distribution_wide.csv'),
                        index=False, encoding='utf-8-sig')
            print("Saved: taa_diameter_distribution_wide.csv")
        except Exception:
            pass


# ==========================================
# 13. Progression and surgery analysis
# ==========================================
def analyze_progression_and_surgery(df_meas, df_gold_full, all_pred_dfs, logics_config,
                                    surg_info=None):
    """
    Three-part analysis:
      A) Per-threshold detection -> surgical rate
      B) Aortic diameter progression (mm/year) per region (pre-surgery scans only)
      C) Compare mm/year: surgical vs non-surgical groups

    surg_info : output of extract_thoracic_surgery(), used to identify thoracic
                surgery patients and as the pre-surgery cutoff date.

    Outputs: taa_surgery_rates.csv, taa_diameter_progression.csv,
             taa_progression_summary.csv, taa_snapshot_measurements.csv
    """
    print(f"\n{'#'*70}")
    print("PROGRESSION & SURGERY ANALYSIS")
    print(f"{'#'*70}")

    # ------------------------------------------------------------------ #
    # 0. Build surgical outcome lookup
    #    Priority: surg_info (thoracic surgery, already computed)
    #              + MASTER_FILE first_proc_date (any aortic surgery)
    # ------------------------------------------------------------------ #
    # Thoracic surgery from surg_info
    if surg_info is not None and not surg_info.empty:
        surg_info_clean = surg_info[['person_id', 'T_surg_first', 'surg_type']].copy()
        surg_info_clean['person_id'] = surg_info_clean['person_id'].astype(int)
        surg_info_clean['T_surg_first'] = pd.to_datetime(
            surg_info_clean['T_surg_first'], errors='coerce')
    else:
        surg_info_clean = pd.DataFrame(columns=['person_id', 'T_surg_first', 'surg_type'])

    # Any aortic surgery from master table
    master_surg = pd.DataFrame(columns=['person_id', 'first_proc_date', 'first_proc_type'])
    if os.path.exists(MASTER_FILE):
        _m = pd.read_csv(MASTER_FILE, low_memory=False)
        _m['first_proc_date'] = pd.to_datetime(_m['first_proc_date'], errors='coerce')
        master_surg = (
            _m[['person_id', 'first_proc_date', 'first_proc_type']]
            .drop_duplicates('person_id')
            .dropna(subset=['first_proc_date'])
            .copy()
        )
        master_surg['person_id'] = master_surg['person_id'].astype(int)

    # Unified per-patient surgery table (prefer T_surg_first for cutoff date)
    # had_thoracic_surgery: in surg_info
    # had_any_surgery: in master_surg
    thoracic_surg_pids = set(surg_info_clean['person_id'].unique())
    any_surg_pids      = set(master_surg['person_id'].unique())

    print(f"\n  Patients with thoracic surgery (surg_info) : {len(thoracic_surg_pids)}")
    print(f"  Patients with any aortic surgery (master)  : {len(any_surg_pids)}")
    print(f"  Patients with any surgery (union)          : "
          f"{len(thoracic_surg_pids | any_surg_pids)}")

    # Build one lookup df per patient: surgery date for progression cutoff
    #   Use T_surg_first if available, else first_proc_date
    surg_dates = pd.DataFrame(list(thoracic_surg_pids | any_surg_pids),
                               columns=['person_id'])
    surg_dates = surg_dates.merge(
        surg_info_clean[['person_id', 'T_surg_first', 'surg_type']],
        on='person_id', how='left')
    surg_dates = surg_dates.merge(
        master_surg[['person_id', 'first_proc_date', 'first_proc_type']],
        on='person_id', how='left')
    # Best cutoff: T_surg_first if available, else first_proc_date
    surg_dates['surg_cutoff'] = surg_dates['T_surg_first'].combine_first(
        surg_dates['first_proc_date'])
    surg_dates['had_surgery'] = 1

    # ------------------------------------------------------------------ #
    # 1. image_id -> person_id + datetime lookup from df_gold_full
    # ------------------------------------------------------------------ #
    id_map = (
        df_gold_full[['image_id', 'person_id', 'procedure_DATETIME']]
        .drop_duplicates('image_id')
        .copy()
    )
    id_map['image_id']  = id_map['image_id'].astype(str).str.strip()
    id_map['person_id'] = pd.to_numeric(id_map['person_id'], errors='coerce')
    id_map = id_map.dropna(subset=['person_id'])
    id_map['person_id'] = id_map['person_id'].astype(int)

    print(f"\n  Unique patients in evaluation universe : {id_map['person_id'].nunique()}")
    print(f"  Of which in thoracic-surgery set       : "
          f"{id_map['person_id'].isin(thoracic_surg_pids).sum()} CTs  "
          f"({id_map[id_map['person_id'].isin(thoracic_surg_pids)]['person_id'].nunique()} pts)")

    # ------------------------------------------------------------------ #
    # 2. Measurement pivot: image_id x region -> max Measured_Value
    #    Combine ascending + root into a single "ascending" column.
    # ------------------------------------------------------------------ #
    KEY_REGIONS = ['ascending', 'root', 'arch', 'descending', 'abdominal']
    meas_filt = df_meas[df_meas['Region'].str.lower().isin(KEY_REGIONS)].copy()
    meas_filt['_region'] = meas_filt['Region'].str.lower().replace('root', 'ascending')
    meas_filt['_sid']    = meas_filt['Sample_ID'].astype(str).str.strip()

    meas_pivot = (
        meas_filt.groupby(['_sid', '_region'])['Measured_Value']
        .max()
        .unstack('_region')
        .reset_index()
        .rename(columns={'_sid': 'image_id'})
    )
    meas_pivot.columns.name = None
    region_cols = [c for c in ['ascending', 'arch', 'descending', 'abdominal']
                   if c in meas_pivot.columns]

    # Merge with id_map (image_id -> person_id + datetime)
    df_prog = meas_pivot.merge(id_map, on='image_id', how='left')
    df_prog['person_id'] = pd.to_numeric(df_prog['person_id'], errors='coerce')
    df_prog = df_prog.dropna(subset=['person_id'])
    df_prog['person_id'] = df_prog['person_id'].astype(int)

    # Merge surgical info (clean join via reset_index, no type ambiguity)
    df_prog = df_prog.merge(
        surg_dates[['person_id', 'surg_cutoff', 'had_surgery', 'surg_type',
                    'first_proc_type']],
        on='person_id', how='left'
    )
    df_prog['had_surgery']        = df_prog['had_surgery'].fillna(0).astype(int)
    df_prog['procedure_DATETIME'] = pd.to_datetime(df_prog['procedure_DATETIME'])
    df_prog = df_prog.dropna(subset=['procedure_DATETIME'])

    print(f"\n  Rows in measurement table (pre-progression): {len(df_prog)}")
    print(f"  Rows with had_surgery=1: {(df_prog['had_surgery']==1).sum()}")
    print(f"  Patients with measurements: {df_prog['person_id'].nunique()}")
    print(f"  Surgical patients with measurements: "
          f"{df_prog[df_prog['had_surgery']==1]['person_id'].nunique()}")

    # ------------------------------------------------------------------ #
    # 2b. Diagnostic: CT count distribution for surgical patients
    # ------------------------------------------------------------------ #
    surg_prog_rows = df_prog[df_prog['had_surgery'] == 1].copy()

    # Count pre-surgery CTs per surgical patient
    presurg_counts = {}
    for pid, grp in surg_prog_rows.groupby('person_id'):
        cutoff = grp['surg_cutoff'].dropna().min()
        if pd.notna(cutoff):
            n_pre = int((grp['procedure_DATETIME'] <= cutoff).sum())
        else:
            n_pre = len(grp)
        presurg_counts[pid] = n_pre

    ct_series = pd.Series(presurg_counts)
    print("\n  Pre-surgery CT count per surgical patient (for progression eligibility):")
    for k in [1, 2, 3, 4]:
        n = int((ct_series == k).sum())
        print(f"    {k} pre-surgery CT(s) : {n} patients")
    n_5plus = int((ct_series >= 5).sum())
    if n_5plus:
        print(f"    5+ pre-surgery CTs  : {n_5plus} patients")
    n_eligible = int((ct_series >= 2).sum())
    print(f"  -> Eligible for progression (>=2 pre-surgery CTs): {n_eligible} patients")

    # ------------------------------------------------------------------ #
    # 2c. Cross-sectional analysis: last pre-surgery measurement per patient
    #     Does not require serial CTs - captures the "snapshot at surgery"
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print("CROSS-SECTIONAL: last pre-surgery vs non-surgical measurements")
    print(f"{'='*60}")

    snapshot_rows = []
    for pid, grp in df_prog.groupby('person_id'):
        had_surg = int(grp['had_surgery'].max())
        cutoff   = grp['surg_cutoff'].dropna().min() if had_surg else pd.NaT
        proc_t   = (grp['surg_type'].dropna().iloc[0]
                    if had_surg and grp['surg_type'].notna().any()
                    else grp['first_proc_type'].dropna().iloc[0]
                    if had_surg and grp['first_proc_type'].notna().any() else None)

        if had_surg and pd.notna(cutoff):
            sub = grp[grp['procedure_DATETIME'] <= cutoff].sort_values('procedure_DATETIME')
        else:
            sub = grp.sort_values('procedure_DATETIME')

        if sub.empty:
            continue
        last = sub.iloc[-1]   # last pre-surgery scan (or last overall for non-surgical)
        row  = {'person_id': pid, 'had_surgery': had_surg, 'proc_type': proc_t,
                'n_scans_used': len(sub)}
        for region in region_cols:
            # Best (max) measurement across all relevant scans
            val = sub[region].dropna()
            row[f'max_{region}_mm'] = round(float(val.max()), 1) if not val.empty else np.nan
            row[f'last_{region}_mm'] = (round(float(last[region]), 1)
                                        if pd.notna(last[region]) else np.nan)
        snapshot_rows.append(row)

    df_snapshot = pd.DataFrame(snapshot_rows)
    if not df_snapshot.empty:
        for region in region_cols:
            col = f'max_{region}_mm'
            if col not in df_snapshot.columns:
                continue
            surg_vals    = df_snapshot.loc[df_snapshot['had_surgery'] == 1, col].dropna()
            no_surg_vals = df_snapshot.loc[df_snapshot['had_surgery'] == 0, col].dropna()
            print(f"\n  Region: {region.upper()}  (max measurement, last pre-surgery scan)")
            for label, vals in [('Surgical',     surg_vals),
                                 ('Non-surgical', no_surg_vals)]:
                if vals.empty:
                    continue
                print(f"    {label:14s} n={len(vals):5d} | "
                      f"mean={vals.mean():.1f}  sd={vals.std():.1f}  "
                      f"median={vals.median():.1f}  "
                      f"[{vals.quantile(0.25):.1f}, {vals.quantile(0.75):.1f}] mm")

        df_snapshot.to_csv(os.path.join(OUTPUT_DIR, 'taa_snapshot_measurements.csv'),
                           index=False, encoding='utf-8-sig')
        print(f"\n  Saved: taa_snapshot_measurements.csv  ({len(df_snapshot)} patients)")

    # ------------------------------------------------------------------ #
    # 3. Per-patient x region linear slope (mm/year), pre-surgery only
    # ------------------------------------------------------------------ #
    # MIN_YEARS is relaxed for surgical patients (surgery may happen quickly
    # after diagnosis, leaving a short but valid pre-surgery window)
    MIN_SCANS         = 2
    MIN_YEARS         = 0.5    # non-surgical patients
    MIN_YEARS_SURG    = 0.0    # surgical patients: accept any follow-up span

    slope_rows = []
    for pid, grp in df_prog.groupby('person_id'):
        grp = grp.sort_values('procedure_DATETIME').copy()
        had_surg   = int(grp['had_surgery'].max())
        # Use surg_cutoff (best available surgery date) as pre-surgery boundary
        cutoff     = grp['surg_cutoff'].dropna().min() if had_surg else pd.NaT
        proc_type  = (grp['surg_type'].dropna().iloc[0]
                      if had_surg and grp['surg_type'].notna().any()
                      else grp['first_proc_type'].dropna().iloc[0]
                      if had_surg and grp['first_proc_type'].notna().any() else None)

        for region in region_cols:
            sub = grp[['procedure_DATETIME', region]].dropna(subset=[region]).copy()
            # Only pre-surgery scans (inclusive of surgery date)
            if had_surg and pd.notna(cutoff):
                sub = sub[sub['procedure_DATETIME'] <= cutoff]
            if len(sub) < MIN_SCANS:
                continue
            sub = sub.sort_values('procedure_DATETIME')
            t0    = sub['procedure_DATETIME'].iloc[0]
            years = (sub['procedure_DATETIME'] - t0).dt.days.values / 365.25
            vals  = sub[region].values
            min_yrs = MIN_YEARS_SURG if had_surg else MIN_YEARS
            if years[-1] < min_yrs:
                continue
            coeffs = np.polyfit(years, vals, 1)
            slope  = float(coeffs[0])
            slope_rows.append({
                'person_id':       pid,
                'region':          region,
                'had_surgery':     had_surg,
                'proc_type':       proc_type,
                'n_scans':         len(sub),
                'follow_up_years': round(float(years[-1]), 2),
                'mm_per_year':     round(slope, 3),
                'first_value_mm':  round(float(vals[0]), 1),
                'last_value_mm':   round(float(vals[-1]), 1),
            })

    df_slopes = pd.DataFrame(slope_rows)

    # ------------------------------------------------------------------ #
    # 4. Print mm/year summary by region x surgical status
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print("DIAMETER PROGRESSION (mm/year)  -  pre-surgery scans only")
    print(f"  Min {MIN_SCANS} scans, min {MIN_YEARS} yr follow-up")
    print(f"{'='*60}")

    prog_summary_rows = []
    if not df_slopes.empty:
        for region in region_cols:
            rd = df_slopes[df_slopes['region'] == region]
            if rd.empty:
                continue
            print(f"\n  Region: {region.upper()}  (n patients = {rd['person_id'].nunique()})")
            for label, mask in [('Surgical',     rd['had_surgery'] == 1),
                                 ('Non-surgical', rd['had_surgery'] == 0)]:
                grp = rd[mask]['mm_per_year']
                if grp.empty:
                    continue
                print(f"    {label:14s} n={len(grp):4d} | "
                      f"mean={grp.mean():+.2f}  sd={grp.std():.2f}  "
                      f"median={grp.median():+.2f}  "
                      f"[{grp.quantile(0.25):+.2f}, {grp.quantile(0.75):+.2f}] mm/yr")
                prog_summary_rows.append({
                    'region': region, 'group': label,
                    'n': len(grp),
                    'mean_mm_per_year':   round(grp.mean(), 3),
                    'sd_mm_per_year':     round(grp.std(),  3),
                    'median_mm_per_year': round(grp.median(), 3),
                    'q25': round(grp.quantile(0.25), 3),
                    'q75': round(grp.quantile(0.75), 3),
                })
    else:
        print("  No patients with sufficient serial CTs for progression analysis.")

    # ------------------------------------------------------------------ #
    # 5. Per-threshold: detected patients -> surgical rate + mm/year
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print("DETECTION THRESHOLD  ->  SURGICAL RATE  &  mm/year")
    print(f"{'='*60}")

    surgery_rate_rows = []
    for logic_name in logics_config.keys():
        if logic_name not in all_pred_dfs:
            continue
        pred_col = f'pred_{logic_name}'
        preds    = all_pred_dfs[logic_name]
        if pred_col not in preds.columns:
            continue

        detected_ids = (
            preds.loc[preds[pred_col] == 1, 'Sample_ID']
            .astype(str).str.strip().unique()
        )
        # Map image_ids -> person_ids (robust int conversion)
        det_pid_series = (
            id_map[id_map['image_id'].isin(detected_ids)]['person_id']
            .dropna()
        )
        det_pid_series = pd.to_numeric(det_pid_series, errors='coerce').dropna()
        det_persons    = set(det_pid_series.astype(int).unique())

        n_det           = len(det_persons)
        # Use set intersection - no per-element lookup, no type mismatch
        n_thoracic_surg = len(det_persons & thoracic_surg_pids)
        n_any_surg      = len(det_persons & any_surg_pids)

        print(f"\n  Logic: {logic_name}")
        print(f"    Detected patients           : {n_det}")
        if n_det > 0:
            print(f"    Thoracic surgery (surg_info): "
                  f"{n_thoracic_surg} ({n_thoracic_surg/n_det*100:.1f}%)")
            print(f"    Any aortic surgery (master) : "
                  f"{n_any_surg} ({n_any_surg/n_det*100:.1f}%)")
            print(f"    No surgery                  : "
                  f"{n_det - n_any_surg} ({(n_det-n_any_surg)/n_det*100:.1f}%)")
        n_surg = n_any_surg  # use for downstream rows

        # mm/year for detected patients
        if not df_slopes.empty:
            det_slopes = df_slopes[df_slopes['person_id'].isin(det_persons)]
            for region in region_cols:
                rd = det_slopes[det_slopes['region'] == region]
                if rd.empty:
                    continue
                for label, mask in [('Surgical',     rd['had_surgery'] == 1),
                                     ('Non-surgical', rd['had_surgery'] == 0)]:
                    grp = rd[mask]['mm_per_year']
                    if grp.empty:
                        continue
                    print(f"      {region:12s} {label:14s}: "
                          f"mean={grp.mean():+.2f}  sd={grp.std():.2f}  n={len(grp)}")
                    surgery_rate_rows.append({
                        'logic':              logic_name,
                        'region':             region,
                        'group':              label,
                        'n_detected_patients': n_det,
                        'n_surgical':         n_surg,
                        'n_in_group':         len(grp),
                        'mean_mm_per_year':   round(grp.mean(), 3),
                        'sd_mm_per_year':     round(grp.std(),  3),
                        'median_mm_per_year': round(grp.median(), 3),
                    })

    # ------------------------------------------------------------------ #
    # 6. Save CSVs
    # ------------------------------------------------------------------ #
    if not df_slopes.empty:
        df_slopes.to_csv(os.path.join(OUTPUT_DIR, 'taa_diameter_progression.csv'),
                         index=False, encoding='utf-8-sig')
        print(f"\nSaved: taa_diameter_progression.csv  ({len(df_slopes)} patientxregion rows)")

    if surgery_rate_rows:
        pd.DataFrame(surgery_rate_rows).to_csv(os.path.join(OUTPUT_DIR, 'taa_surgery_rates.csv'),
                                               index=False, encoding='utf-8-sig')
        print("Saved: taa_surgery_rates.csv")

    if prog_summary_rows:
        pd.DataFrame(prog_summary_rows).to_csv(
            os.path.join(OUTPUT_DIR, 'taa_progression_summary.csv'),
            index=False, encoding='utf-8-sig')
        print("Saved: taa_progression_summary.csv")


# ==========================================
# 14. Body metrics and ASI/AHI enrichment
# ==========================================
def enrich_with_body_metrics(final_results, df_meas):
    """
    Merge patient body measurements from CHEST_PAIN_MASTER_FILE into final_results,
    add per-region aortic diameters from df_meas, and compute:

      ASI  (Aortic Size Index)   = diameter (cm)  / BSA (m2)
      AHI  (Aortic Height Index) = diameter (cm)  / Height (m)

    Columns added to final_results:
      Body metrics  : Height_cal_m, Weight_kg, BMI_calc, BSA_calc
      Region diams  : dia_ascending_mm, dia_arch_mm, dia_descending_mm, dia_abdominal_mm
      ASI per region: ASI_ascending, ASI_arch, ASI_descending, ASI_abdominal
      AHI per region: AHI_ascending, AHI_arch, AHI_descending, AHI_abdominal

    Surgical guidance thresholds (literature reference only - NOT used as a rule here;
    every rule actually applied is declared in THRESHOLD_SPECS, where D4 uses
    ASI > 2.2 cm/m2 for root/ascending and ASI > 1.6 cm/m2 for descending):
      ASI > 2.75 cm/m2  (Svensson / AATS guidelines, sex-adjusted)
      AHI > 2.7  mm/m   (Bavaria / Penn approach)
    """
    if not os.path.exists(CHEST_PAIN_MASTER_FILE):
        print(f"  Warning: {CHEST_PAIN_MASTER_FILE} not found - body metrics skipped.")
        return final_results

    BODY_COLS = ['person_id', 'Height_cal_m', 'Weight_kg', 'BMI_calc', 'BSA_calc']

    # ------------------------------------------------------------------ #
    # 1. Load body metrics (patient-level)
    # ------------------------------------------------------------------ #
    try:
        header = pd.read_csv(CHEST_PAIN_MASTER_FILE, nrows=0).columns.tolist()
        avail  = [c for c in BODY_COLS if c in header]
        df_body = pd.read_csv(CHEST_PAIN_MASTER_FILE, usecols=avail, low_memory=False)
    except Exception as exc:
        print(f"  Warning: failed to load body metrics - {exc}")
        return final_results

    df_body['person_id'] = pd.to_numeric(df_body['person_id'], errors='coerce')
    df_body = df_body.dropna(subset=['person_id']).copy()
    df_body['person_id'] = df_body['person_id'].astype(int)
    df_body = df_body.drop_duplicates('person_id')

    metric_cols = [c for c in avail if c != 'person_id']
    print(f"\n  Body metrics loaded: {len(df_body):,} patients | "
          f"columns: {metric_cols}")

    # ------------------------------------------------------------------ #
    # 1b. Filter extreme / physiologically implausible values
    #     Values outside the valid range are set to NaN (row kept).
    # ------------------------------------------------------------------ #
    BODY_VALID_RANGES = {
        'BMI_calc':     (10.0,  80.0),   # kg/m2   - WHO: underweight <16, morbid >40
        'Height_cal_m': (1.00,  2.50),   # metres  - < 1 m or > 2.5 m likely data error
        'Weight_kg':    (20.0, 300.0),   # kg
        'BSA_calc':     (0.50,   3.50),  # m2
    }
    print("\n  Extreme-value filter (physiologically implausible -> NaN):")
    for col, (lo, hi) in BODY_VALID_RANGES.items():
        if col not in df_body.columns:
            continue
        raw = pd.to_numeric(df_body[col], errors='coerce')
        df_body[col] = raw
        out_of_range = (raw < lo) | (raw > hi)
        n_invalid = int(out_of_range.sum())
        if n_invalid:
            df_body.loc[out_of_range, col] = np.nan
            print(f"    {col:16s}: {n_invalid:4d} values outside [{lo}, {hi}] -> NaN  "
                  f"(remaining valid: {df_body[col].notna().sum():,})")
        else:
            print(f"    {col:16s}: all {df_body[col].notna().sum():,} values within [{lo}, {hi}]")

    # ------------------------------------------------------------------ #
    # 2. Per-region diameter pivot from df_meas  (image_id x region -> mm)
    # ------------------------------------------------------------------ #
    KEY_REGIONS = ['ascending', 'root', 'arch', 'descending', 'abdominal']
    mf = df_meas[df_meas['Region'].str.lower().isin(KEY_REGIONS)].copy()
    mf['_region'] = mf['Region'].str.lower().replace('root', 'ascending')
    mf['_sid']    = mf['Sample_ID'].astype(str).str.strip()

    pivot = (
        mf.groupby(['_sid', '_region'])['Measured_Value']
        .max().unstack('_region').reset_index()
        .rename(columns={'_sid': 'image_id'})
    )
    pivot.columns.name = None
    region_list = [r for r in ['ascending', 'arch', 'descending', 'abdominal']
                   if r in pivot.columns]
    pivot = pivot.rename(columns={r: f'dia_{r}_mm' for r in region_list})
    pivot['image_id'] = pivot['image_id'].astype(str).str.strip()

    # ------------------------------------------------------------------ #
    # 3. Merge both tables into final_results
    # ------------------------------------------------------------------ #
    fr = final_results.copy()
    fr['image_id']  = fr['image_id'].astype(str).str.strip()
    fr['_pid_num']  = pd.to_numeric(fr.get('person_id', np.nan), errors='coerce')

    # Drop columns that will be re-added to avoid _x/_y conflicts
    for col in metric_cols + [f'dia_{r}_mm' for r in region_list]:
        if col in fr.columns:
            fr.drop(columns=[col], inplace=True)

    # Merge region diameters (CT-level join on image_id)
    fr = fr.merge(pivot, on='image_id', how='left')

    # Merge body metrics (patient-level join on person_id)
    df_body_renamed = df_body.rename(columns={'person_id': '_pid_num'})
    fr = fr.merge(df_body_renamed, on='_pid_num', how='left')
    fr.drop(columns=['_pid_num'], inplace=True)

    # ------------------------------------------------------------------ #
    # 4. Compute ASI and AHI for each region
    # ------------------------------------------------------------------ #
    has_bsa    = 'BSA_calc'    in fr.columns
    has_height = 'Height_cal_m' in fr.columns

    for region in region_list:
        dia_col = f'dia_{region}_mm'
        if dia_col not in fr.columns:
            continue
        dia = fr[dia_col]

        if has_bsa:
            bsa = fr['BSA_calc']
            fr[f'ASI_{region}'] = np.where(
                dia.notna() & bsa.notna() & (bsa > 0),
                (dia / 10.0) / bsa,   # mm -> cm, then /BSA
                np.nan
            ).round(3)

        if has_height:
            ht = fr['Height_cal_m']
            fr[f'AHI_{region}'] = np.where(
                dia.notna() & ht.notna() & (ht > 0),
                (dia / 10.0) / ht,    # mm -> cm, then cm / height(m)
                np.nan
            ).round(3)

    # ------------------------------------------------------------------ #
    # 5. Summary printout
    # ------------------------------------------------------------------ #
    n_with_body = int(fr['BSA_calc'].notna().sum()) if has_bsa else 0
    print(f"  Rows with body metrics merged : {n_with_body:,} / {len(fr):,} CTs")

    for region in region_list:
        dia_col = f'dia_{region}_mm'
        if dia_col not in fr.columns:
            continue
        n_dia = int(fr[dia_col].notna().sum())
        print(f"\n  {region.upper():12s}  (n_dia={n_dia:,})")

        for idx_name, col in [(f'ASI_{region}', f'ASI_{region}'),
                               (f'AHI_{region}', f'AHI_{region}')]:
            if col not in fr.columns:
                continue
            v = fr[col].dropna()
            if len(v) == 0:
                continue
            unit = 'cm/m2' if 'ASI' in col else 'cm/m'
            print(f"    {idx_name:18s}: n={len(v):,}  "
                  f"mean={v.mean():.3f}  sd={v.std():.3f}  "
                  f"median={v.median():.3f} {unit}")

    return fr


# ==========================================
# 15. Baseline characteristics table
# ==========================================
def build_demographic_table(final_results, cohort_label='A', description=''):
    """
    Table 1 for clinical journal publication. Generates BOTH patient-level and CT-level tables.
    cohort_label : 'A', 'B', or 'C' - appended to output filenames.
    description  : free-text note printed in the header.
    Groups  : Overall | TAA Positive | TAA Negative
    Continuous : mean (SD) / median [IQR]  (Mann-Whitney U p-value)
    Categorical: n (%)        (Pearson chi-square p-value)
    Sex column : handles both 1/0 (1=Male) and 'Male'/'Female' strings.
    Outputs : taa_table{cohort_label}_demographics_patient.csv
              taa_table{cohort_label}_demographics_ct.csv
    """
    print(f"\n{'#'*70}")
    print(f"TABLE 1({cohort_label})  -  DEMOGRAPHIC / BASELINE CHARACTERISTICS")
    if description:
        print(f"  Cohort: {description}")
    print(f"{'#'*70}")

    df_ct = final_results.copy()

    BODY_COLS  = ['Height_cal_m', 'Weight_kg', 'BMI_calc', 'BSA_calc']
    MASTER_LOAD = ['person_id', 'gender', 'age_at_index', 'year_of_birth', 'race', 'ethnicity']

    # ------------------------------------------------------------------ #
    # 1. Load additional demographics from CHEST_PAIN_MASTER_FILE into df_ct
    # ------------------------------------------------------------------ #
    if os.path.exists(CHEST_PAIN_MASTER_FILE):
        try:
            hdr = pd.read_csv(CHEST_PAIN_MASTER_FILE, nrows=0).columns.tolist()
            master_hx  = [c for c in hdr if c.startswith('hx_')]
            master_extra = [c for c in hdr
                            if c in MASTER_LOAD + BODY_COLS +
                               ['has_family_history', 'on_antihypertensives']]
            load_cols = list(dict.fromkeys(['person_id'] + master_extra + master_hx))
            dm = pd.read_csv(CHEST_PAIN_MASTER_FILE, usecols=load_cols, low_memory=False)
            dm['person_id'] = pd.to_numeric(dm['person_id'], errors='coerce')
            dm = dm.dropna(subset=['person_id']).drop_duplicates('person_id')

            # Merge into df_ct
            new_cols = [c for c in dm.columns if c not in df_ct.columns or
                        c in ['gender', 'age_at_index', 'year_of_birth', 'race', 'ethnicity']]
            merge_cols = list(dict.fromkeys(['person_id'] + new_cols))
            merge_cols = [c for c in merge_cols if c in dm.columns]
            df_ct = df_ct.merge(dm[merge_cols], on='person_id', how='left',
                                  suffixes=('', '_master'))

            # Prefer master values for demographics
            for col in ['gender', 'age_at_index', 'year_of_birth', 'race', 'ethnicity']:
                mc = col + '_master'
                if mc in df_ct.columns:
                    df_ct[col] = df_ct[col].combine_first(df_ct[mc])
                    df_ct.drop(columns=[mc], inplace=True)
        except Exception as exc:
            print(f"  Warning: could not load master demographics - {exc}")

    # ------------------------------------------------------------------ #
    # 2. Normalise sex column -> is_male (1=male, 0=female, NaN=unknown)
    # ------------------------------------------------------------------ #
    sex_col  = None
    is_male  = None

    for candidate in ['gender', 'sex']:
        if candidate not in df_ct.columns:
            continue
        vals = df_ct[candidate].dropna()
        if len(vals) == 0:
            continue
        # Numeric 1/0 encoding
        uniq = set(vals.astype(str).str.strip().str.lower().unique())
        if uniq <= {'1', '0', '1.0', '0.0'}:
            is_male = pd.to_numeric(df_ct[candidate], errors='coerce') == 1
            sex_col = candidate
            print(f"  Sex column '{candidate}': numeric encoding (1=Male, 0=Female)")
        elif uniq & {'male', 'female', 'm', 'f'}:
            s = df_ct[candidate].astype(str).str.lower().str.strip()
            is_male = s.str.startswith('m') & ~s.str.startswith('f')
            sex_col = candidate
            print(f"  Sex column '{candidate}': string encoding")
        if sex_col:
            break

    if is_male is not None:
        df_ct['_is_male'] = is_male.astype('Int64')
    else:
        print("  Warning: sex/gender column not found or unrecognisable.")
        df_ct['_is_male'] = pd.NA

    # ------------------------------------------------------------------ #
    # 3. Extract PE (Pulmonary Embolism) flag
    # ------------------------------------------------------------------ #
    PE_ICD_PREFIXES = ['I26', '415.1']
    if 'hx_PE' not in df_ct.columns:
        cond_path = os.path.join(DATA_DIR, 'condition_occurrence.csv')
        if os.path.exists(cond_path):
            try:
                print("  Extracting pulmonary embolism (PE) flag from condition_occurrence...")
                pe_pids = set()
                reader  = pd.read_csv(
                    cond_path,
                    usecols=['person_id', 'condition_source_value'],
                    chunksize=100_000, low_memory=False)
                cohort_pids_set = set(df_ct['person_id'].astype(int).unique())
                for chunk in reader:
                    chunk = chunk[chunk['person_id'].isin(cohort_pids_set)]
                    if chunk.empty:
                        continue
                    src  = chunk['condition_source_value'].astype(str)
                    mask = src.str.startswith(tuple(PE_ICD_PREFIXES), na=False)
                    pe_pids.update(chunk.loc[mask, 'person_id'].astype(int).unique())
                df_ct['hx_PE'] = df_ct['person_id'].astype(int).isin(pe_pids).astype(int)
            except Exception as exc:
                print(f"  Warning: PE extraction failed - {exc}")
                df_ct['hx_PE'] = 0
        else:
            print("  Note: condition_occurrence.csv not found; hx_PE set to 0.")
            df_ct['hx_PE'] = 0

    # ------------------------------------------------------------------ #
    # 4. Create patient-level DataFrame
    # ------------------------------------------------------------------ #
    agg_spec = {'aortic_aneurysm_at_ct': 'max'}
    for col in df_ct.columns:
        if col in ['person_id', 'aortic_aneurysm_at_ct']: continue
        if col.startswith('hx_') or col == '_is_male':
            agg_spec[col] = 'max'
        else:
            # For demographics like age, BMI, etc, take the first value
            agg_spec[col] = 'first'

    df_pat = df_ct.groupby('person_id', as_index=False).agg(agg_spec)

    # ------------------------------------------------------------------ #
    # 5. Helper Functions for Rows
    # ------------------------------------------------------------------ #
    def _chi2_pvalue(a_bin, b_bin):
        a = pd.to_numeric(a_bin, errors='coerce').dropna().astype(int)
        b = pd.to_numeric(b_bin, errors='coerce').dropna().astype(int)
        if len(a) == 0 or len(b) == 0:
            return 'N/A'
        try:
            from scipy.stats import chi2_contingency
            ct = pd.crosstab(
                pd.concat([a, b], ignore_index=True),
                pd.Series([0]*len(a) + [1]*len(b)))
            chi2, p, _, _ = chi2_contingency(ct, correction=False)
        except ImportError:
            n   = len(a) + len(b)
            a1  = int(a.sum()); a0 = len(a) - a1
            b1  = int(b.sum()); b0 = len(b) - b1
            R1  = a1 + b1; R0 = a0 + b0; Ca = len(a); Cb = len(b)
            def e(r, c): return r * c / n
            def term(o, ex): return (o - ex)**2 / ex if ex > 0 else 0
            chi2 = (term(a1, e(R1, Ca)) + term(a0, e(R0, Ca)) +
                    term(b1, e(R1, Cb)) + term(b0, e(R0, Cb)))
            p = float(np.exp(-0.5 * chi2) *
                      (1 + chi2/2 + chi2**2/8 + chi2**3/48))
            p = max(0.0, min(1.0, p))
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def _chi2_multicat_pvalue(a_cat, b_cat):
        a = a_cat.dropna().astype(str)
        b = b_cat.dropna().astype(str)
        if len(a) == 0 or len(b) == 0:
            return 'N/A'
        all_levels = sorted(set(a.unique()) | set(b.unique()))
        if len(all_levels) < 2:
            return 'N/A'
        try:
            from scipy.stats import chi2_contingency
            ct = pd.DataFrame({
                'pos': a.value_counts(),
                'neg': b.value_counts(),
            }).reindex(all_levels).fillna(0)
            _, p, _, _ = chi2_contingency(ct, correction=False)
        except Exception:
            return 'N/A'
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def _mwu_pvalue(a_cont, b_cont):
        a = pd.to_numeric(a_cont, errors='coerce').dropna()
        b = pd.to_numeric(b_cont, errors='coerce').dropna()
        if len(a) < 3 or len(b) < 3:
            return 'N/A'
        try:
            from scipy.stats import mannwhitneyu
            _, p = mannwhitneyu(a, b, alternative='two-sided')
        except ImportError:
            n1, n2 = len(a), len(b)
            U = sum((a_val > b_val) + 0.5*(a_val == b_val)
                    for a_val in a for b_val in b)
            mu_U = n1 * n2 / 2
            sigma_U = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
            z = (U - mu_U) / sigma_U if sigma_U > 0 else 0
            def _pnorm(z): return 0.5 * (1 + math.erf(z / np.sqrt(2)))
            p = float(2 * (1 - _pnorm(abs(z))))
        if p < 0.001:
            return '<0.001'
        return f'{p:.3f}'

    def _fmt_cont(series):
        v = pd.to_numeric(series, errors='coerce').dropna()
        if len(v) == 0:
            return 'N/A'
        mean_val = v.mean()
        sd_val = v.std()
        med_val = v.median()
        q1 = v.quantile(0.25)
        q3 = v.quantile(0.75)
        return f'{mean_val:.1f} ({sd_val:.1f}) / {med_val:.1f} [{q1:.1f}-{q3:.1f}]'

    def _fmt_cat(series, ref_val=1):
        v = pd.to_numeric(series, errors='coerce').dropna()
        if len(v) == 0:
            return 'N/A'
        n = int((v == ref_val).sum())
        return f'{n:,} ({n / len(v) * 100:.1f}%)'

    def _fmt_cat_level(series, level):
        v = series.dropna().astype(str)
        if len(v) == 0:
            return 'N/A'
        n = int((v == str(level)).sum())
        return f'{n:,} ({n / len(v) * 100:.1f}%)'

    CONT_VARS = [
        ('age_at_index', 'Age (years)'),
        ('BMI_calc',     'BMI (kg/m2)'),
        ('Height_cal_m', 'Height (m)'),
        ('Weight_kg',    'Weight (kg)'),
        ('BSA_calc',     'BSA (m2)'),
    ]

    COMORB_DISPLAY = {
        'hx_PE':                    'Pulmonary embolism (PE)',
        'hx_Hypertension':          'Hypertension',
        'hx_Diabetes':              'Diabetes mellitus',
        'hx_Hyperlipidemia':        'Hyperlipidemia / dyslipidemia',
        'hx_CAD':                   'Coronary artery disease',
        'hx_HeartFailure':          'Heart failure',
        'hx_AtrialFibrillation':    'Atrial fibrillation',
        'hx_PAD':                   'Peripheral artery disease',
        'hx_Stroke_CVD':            'Stroke / cerebrovascular disease',
        'hx_COPD':                  'COPD',
        'hx_Smoking':               'Smoking history',
        'hx_CKD':                   'Chronic kidney disease',
        'hx_Obesity':               'Obesity',
        'hx_Marfan':                'Marfan syndrome',
        'hx_Ehlers_Danlos':         'Ehlers-Danlos syndrome',
        'hx_Bicuspid_Aortic_Valve': 'Bicuspid aortic valve',
    }

    # Collect ALL hx_ columns actually present
    for col in df_pat.columns:
        if col.startswith('hx_') and col not in COMORB_DISPLAY:
            COMORB_DISPLAY[col] = col.replace('hx_', '').replace('_', ' ')

    # ------------------------------------------------------------------ #
    # 6. Generator for table rows (so we can do both patient & CT level)
    # ------------------------------------------------------------------ #
    def _generate_table(df_input, target_col, level_desc):
        pos    = df_input[df_input[target_col] == 1].copy()
        neg    = df_input[df_input[target_col] == 0].copy()
        groups = {'Overall': df_input, 'TAA Positive': pos, 'TAA Negative': neg}
        ns     = {g: len(v) for g, v in groups.items()}

        rows = []
        def _row(section, variable, stats_dict, pval, test):
            rows.append({'Section': section, 'Variable': variable,
                         **stats_dict, 'p_value': pval, 'test': test})

        print(f"\n  --- {level_desc.upper()}-LEVEL STATISTICS ---")
        hdr_g = '  '.join(f'{g} (n={ns[g]:,})' for g in groups)
        print(f"\n  {'Variable':42s}  {hdr_g}  p-value   test")
        print("  " + "=" * 160)

        # Overview
        ct_total = len(df_ct)
        ct_pos   = int((pd.to_numeric(df_ct['aortic_aneurysm_at_ct'],
                                      errors='coerce').fillna(0).astype(int) == 1).sum())
        ct_neg   = ct_total - ct_pos
        pt_total = len(df_pat)
        pt_pos   = int((pd.to_numeric(df_pat['aortic_aneurysm_at_ct'],
                                      errors='coerce').fillna(0).astype(int) == 1).sum())
        pt_neg   = pt_total - pt_pos

        ov_rows = [
            ('CT count, n',
             {'Overall': f'{ct_total:,}', 'TAA Positive': f'{ct_pos:,}',
              'TAA Negative': f'{ct_neg:,}'}, '', ''),
            ('Patient count, n',
             {'Overall': f'{pt_total:,}', 'TAA Positive': f'{pt_pos:,}',
              'TAA Negative': f'{pt_neg:,}'}, '', ''),
            ('TAA prevalence (CT-level), %',
             {'Overall': f'{(ct_pos/max(1,ct_total)*100):.1f}%',
              'TAA Positive': '100.0%', 'TAA Negative': '0.0%'}, '', ''),
            ('TAA prevalence (patient-level), %',
             {'Overall': f'{(pt_pos/max(1,pt_total)*100):.1f}%',
              'TAA Positive': '100.0%', 'TAA Negative': '0.0%'}, '', ''),
        ]
        for lbl, stats, pval, test in ov_rows:
            _row('Cohort overview', lbl, stats, pval, test)

        # Continuous
        for col, label in CONT_VARS:
            if col not in df_input.columns: continue
            stats = {g: _fmt_cont(v[col]) for g, v in groups.items()}
            pval  = _mwu_pvalue(pos[col], neg[col])
            _row('Continuous', label, stats, pval, 'Mann-Whitney U')
            print(f"  {label:42s}  "
                  + "  ".join(f"{stats[g]:38s}" for g in groups) + f"  {pval}  (MWU)")

        # Sex
        if '_is_male' in df_input.columns:
            m_stats = {g: _fmt_cat(v['_is_male'], ref_val=1) for g, v in groups.items()}
            f_stats = {g: _fmt_cat(v['_is_male'], ref_val=0) for g, v in groups.items()}
            s_pval  = _chi2_pvalue(pos['_is_male'], neg['_is_male'])

            _row('Demographics', 'Sex', {g: '' for g in groups}, '', '')
            _row('Demographics', '  Male, n (%)', m_stats, s_pval, 'Chi-square')
            print(f"  {'  Male, n (%)':42s}  "
                  + "  ".join(f"{m_stats[g]:38s}" for g in groups) + f"  {s_pval}")
            _row('Demographics', '  Female, n (%)', f_stats, '', '')

        # Race / Ethnicity
        for col, title in [('race', 'Race'), ('ethnicity', 'Ethnicity')]:
            if col not in df_input.columns: continue
            for grp_df in groups.values():
                grp_df[col] = grp_df[col].astype(str).str.strip()
                grp_df.loc[grp_df[col].isin(['', 'nan', 'None']), col] = np.nan
            levels = [lv for lv in groups['Overall'][col].dropna().value_counts().index.tolist()]
            if not levels: continue

            p_multi = _chi2_multicat_pvalue(pos[col], neg[col])
            _row('Demographics', title, {g: '' for g in groups}, p_multi, 'Chi-square')
            for idx, lv in enumerate(levels):
                stats_lv = {g: _fmt_cat_level(v[col], lv) for g, v in groups.items()}
                row_p = p_multi if idx == 0 else ''
                _row('Demographics', f'  {lv}, n (%)', stats_lv, row_p,
                     'Chi-square (multi-category)')

        # Other cat
        OTHER_CAT = [('on_antihypertensives', 'On antihypertensive therapy, n (%)'),
                     ('has_family_history',   'Family history of aortic disease, n (%)')]
        for col, label in OTHER_CAT:
            if col not in df_input.columns: continue
            s = {g: _fmt_cat(v[col]) for g, v in groups.items()}
            pv = _chi2_pvalue(pos[col], neg[col])
            _row('Demographics', label, s, pv, 'Chi-square')

        # Comorbidities
        for col, label in COMORB_DISPLAY.items():
            if col not in df_input.columns: continue
            for grp_df in groups.values():
                grp_df[col] = pd.to_numeric(grp_df[col], errors='coerce')
            s   = {g: _fmt_cat(v[col]) for g, v in groups.items()}
            pv  = _chi2_pvalue(pos[col], neg[col])
            _row('Comorbidities', f'  {label}, n (%)', s, pv, 'Chi-square')

        return pd.DataFrame(rows)

    # Output both tables
    df_out_pat = _generate_table(df_pat, 'aortic_aneurysm_at_ct', 'Patient')
    out_file_pat = os.path.join(
        OUTPUT_DIR, f'taa_table{cohort_label}_demographics_patient.csv')
    df_out_pat.to_csv(out_file_pat, index=False, encoding='utf-8-sig')
    print(f"\n  Saved: {os.path.basename(out_file_pat)}")

    df_out_ct = _generate_table(df_ct, 'aortic_aneurysm_at_ct', 'CT')
    out_file_ct = os.path.join(OUTPUT_DIR, f'taa_table{cohort_label}_demographics_ct.csv')
    df_out_ct.to_csv(out_file_ct, index=False, encoding='utf-8-sig')
    print(f"  Saved: {os.path.basename(out_file_ct)}")

    df_ct.drop(columns=['_is_male'], inplace=True, errors='ignore')
    df_pat.drop(columns=['_is_male'], inplace=True, errors='ignore')


# ==========================================
# 16. Rule D4: sex-specific diameter and ASI
# ==========================================
def compute_threshold4_performance(final_results):
    """
    Rule D4, taken verbatim from THRESHOLD_SPECS['D4'] (never re-typed here):
      Root/Ascending : male > 40 mm, female > 35 mm, OR ASI_ascending > 2.2 cm/m2
      Descending     : male >= 29 mm, female > 26 mm, OR ASI_descending > 1.6 cm/m2
      Abdominal      : off (not part of D4)

    Region flags are built from the region-specific criteria only, so
    pred_asc_diameter_4 / pred_desc_diameter_4 keep the same meaning as the
    D1-D3 region flags.

    Rows with unknown sex cannot be judged by the sex-specific rule.  This is
    governed by D4_UNKNOWN_SEX_POLICY ('fallback' = apply the declared
    D4_UNKNOWN_SEX_FALLBACK cutoffs, 'exclude' = leave them unflagged) and is
    always reported, never applied silently.  Rows whose ASI is undeterminable
    (missing BSA) are counted in d4_asi_undetermined so the evaluation sample of
    the diameter rule and the ASI rule are never conflated.

    Adds pred_*_diameter_4 columns to final_results.
    Output: taa_threshold4_summary.csv
    """
    spec = THRESHOLD_SPECS['D4']
    print(f"\n{'#'*70}")
    print("THRESHOLD 4 (D4) - computed strictly from THRESHOLD_SPECS['D4']")
    print(f"{'#'*70}")
    print(f"  {THRESHOLD_LABELS['D4']}")

    fr = final_results.copy()

    has_dia = 'dia_ascending_mm' in fr.columns
    has_asi = 'ASI_ascending'    in fr.columns

    if not has_dia and not has_asi:
        print("  Required columns (dia_ascending_mm / ASI_ascending) not found.")
        print("  Run enrich_with_body_metrics() first. Skipping threshold 4.")
        return final_results

    # ---- load gender if not already in final_results ----
    gender_col = next((c for c in ['gender', 'sex'] if c in fr.columns), None)
    if gender_col is None and os.path.exists(CHEST_PAIN_MASTER_FILE):
        try:
            hdr = pd.read_csv(CHEST_PAIN_MASTER_FILE, nrows=0).columns.tolist()
            if 'gender' in hdr:
                gdf = pd.read_csv(CHEST_PAIN_MASTER_FILE,
                                  usecols=['person_id', 'gender'], low_memory=False)
                gdf['person_id'] = pd.to_numeric(gdf['person_id'], errors='coerce')
                gdf = gdf.dropna(subset=['person_id']).drop_duplicates('person_id')
                fr['_pid_g'] = pd.to_numeric(fr.get('person_id', np.nan), errors='coerce')
                fr = fr.merge(gdf.rename(columns={'person_id': '_pid_g'}),
                              on='_pid_g', how='left').drop(columns=['_pid_g'])
                gender_col = 'gender'
        except Exception as exc:
            print(f"  Warning: could not load gender - {exc}")

    if gender_col is None:
        raise RuntimeError(
            "D4 is sex-specific but no gender/sex column is available. Refusing to "
            "fall back to a non-sex-specific cutoff, which would silently change the "
            "definition behind the label. Provide CHEST_PAIN_MASTER_FILE with a "
            "'gender' column, or merge sex into final_results before calling this.")

    sex = fr[gender_col].astype(str).str.strip().str.lower()
    male_mask    = sex.str.startswith('m') & ~sex.str.startswith('f')
    female_mask  = sex.str.startswith('f')
    unknown_mask = ~(male_mask | female_mask)
    n_unknown    = int(unknown_mask.sum())

    n_dia_asc  = int(fr['dia_ascending_mm'].notna().sum())  if has_dia  else 0
    n_dia_desc = (int(fr['dia_descending_mm'].notna().sum())
                  if 'dia_descending_mm' in fr.columns else 0)
    n_asi_asc  = int(fr['ASI_ascending'].notna().sum())     if has_asi  else 0
    n_asi_desc = (int(fr['ASI_descending'].notna().sum())
                  if 'ASI_descending' in fr.columns else 0)
    print(f"  Coverage: sex known={len(fr) - n_unknown:,}/{len(fr):,} | "
          f"dia_asc={n_dia_asc:,} | dia_desc={n_dia_desc:,} | "
          f"ASI_asc={n_asi_asc:,} | ASI_desc={n_asi_desc:,}")
    if len(fr) and n_unknown == len(fr):
        print("  WARNING: not a single row carries a usable sex value (did the gender "
              "merge fail?). D4 is therefore being evaluated without any sex-specific "
              "criterion, which does NOT match the D4 definition.")

    # ---- sex-specific diameter criteria (spec-driven) ----
    pred_asc  = pd.Series(0, index=fr.index, dtype=int)
    pred_desc = pd.Series(0, index=fr.index, dtype=int)

    if has_dia:
        dia_asc = fr['dia_ascending_mm']
        pred_asc |= (male_mask   & dia_asc.notna()
                     & _CMP[spec['asc_op']](dia_asc, spec['asc_male'])).astype(int)
        pred_asc |= (female_mask & dia_asc.notna()
                     & _CMP[spec['asc_op']](dia_asc, spec['asc_female'])).astype(int)
        if n_unknown:
            if D4_UNKNOWN_SEX_POLICY == 'fallback':
                print(f"  Note: {n_unknown:,} rows have unknown sex -> applying declared "
                      f"fallback asc>{D4_UNKNOWN_SEX_FALLBACK['asc']:g} mm.")
                pred_asc |= (unknown_mask & dia_asc.notna()
                             & _CMP['>'](dia_asc, D4_UNKNOWN_SEX_FALLBACK['asc'])).astype(int)
            else:
                print(f"  Note: {n_unknown:,} rows have unknown sex -> excluded from the "
                      f"D4 diameter criteria (policy='{D4_UNKNOWN_SEX_POLICY}').")

    if 'dia_descending_mm' in fr.columns:
        dia_desc = fr['dia_descending_mm']
        pred_desc |= (male_mask   & dia_desc.notna()
                      & _CMP[spec['desc_op_male']](dia_desc, spec['desc_male'])).astype(int)
        pred_desc |= (female_mask & dia_desc.notna()
                      & _CMP[spec['desc_op_female']](dia_desc, spec['desc_female'])).astype(int)
        if n_unknown and D4_UNKNOWN_SEX_POLICY == 'fallback':
            pred_desc |= (unknown_mask & dia_desc.notna()
                          & _CMP['>'](dia_desc, D4_UNKNOWN_SEX_FALLBACK['desc'])).astype(int)

    # ---- sex-independent ASI criteria (spec-driven) ----
    if has_asi and 'ASI_ascending' in fr.columns:
        pred_asc |= (fr['ASI_ascending'].notna()
                     & _CMP[spec['asi_op']](fr['ASI_ascending'], spec['asi_asc'])).astype(int)
    if 'ASI_descending' in fr.columns:
        pred_desc |= (fr['ASI_descending'].notna()
                      & _CMP[spec['asi_op']](fr['ASI_descending'], spec['asi_desc'])).astype(int)

    # Rows where the ASI arm could not be judged at all (missing BSA) and the
    # diameter arm was negative: reported, so the two arms' samples stay distinct.
    if 'BSA_calc' in fr.columns:
        no_bsa = fr['BSA_calc'].isna()
        fr['d4_asi_undetermined'] = (
            no_bsa & (pred_asc == 0) & (pred_desc == 0)).astype(int)
        n_undet = int(fr['d4_asi_undetermined'].sum())
        if n_undet:
            print(f"  Note: {n_undet:,} rows negative by diameter but without BSA "
                  f"(ASI undeterminable) -> flagged in d4_asi_undetermined.")
    else:
        print("  Note: BSA_calc not found; ASI undeterminability cannot be reported.")

    fr['pred_asc_diameter_4']  = pred_asc
    fr['pred_desc_diameter_4'] = pred_desc
    fr['pred_abd_diameter_4']  = 0          # Abd=off in THRESHOLD_SPECS['D4']
    pred4 = (pred_asc | pred_desc).astype(int)
    fr['pred_diameter_4'] = pred4

    gt_vals = fr['aortic_aneurysm_at_ct']
    assign_confusion_column(fr, 'conf_diameter_4', gt_vals, pred4)

    n_det = int(pred4.sum())
    print(f"\n  CTs flagged by threshold 4: {n_det:,}")
    for g_label, g_mask in (('Male', male_mask), ('Female', female_mask),
                            ('Unknown', unknown_mask)):
        print(f"    {g_label}: {int(pred4[g_mask].sum()):,} of "
              f"{int(g_mask.sum()):,} CTs flagged")

    # ---- summary table ----
    groups = _define_analysis_groups(fr)
    print(f"\n  Rule: {THRESHOLD_LABELS['D4']}")
    print(f"  {'Group':42s}  {'n':7s}  {'TAA+':6s}  "
          f"{'RR/PPV':16s}  {'Accuracy':9s}  {'Sensitivity':11s}  "
          f"{'Specificity':11s}  {'PPV':9s}  {'NPV':9s}  "
          f"{'F1':9s}  {'AUC':7s}  TP   FP   FN   TN")
    print("  " + "-"*160)

    summary_rows = []
    for gname, sub in groups.items():
        ev = sub.dropna(subset=['aortic_aneurysm_at_ct'])
        n     = len(ev)
        n_pos = int((ev['aortic_aneurysm_at_ct'].astype(int) == 1).sum()) if n > 0 else 0
        if n == 0:
            continue
        m = compute_metrics(ev, 'diameter_4')
        if m.get('Sensitivity (Recall)', 'N/A') == 'N/A':
            continue
        print(f"  {gname:42s}  {n:7,d}  {n_pos:6d}  "
              f"{m['Recall rate (RR) / PPV']:16s}  "
              f"{m['Accuracy']:9s}  "
              f"{m['Sensitivity (Recall)']:11s}  "
              f"{m['Specificity']:11s}  "
              f"{m['PPV (Precision)']:9s}  "
              f"{m['NPV']:9s}  "
              f"{m['F1 Score']:9s}  "
              f"{m['AUC']:7s}  "
              f"{m['TP']:4d} {m['FP']:4d} {m['FN']:4d} {m['TN']:4d}")
        summary_rows.append({
            'Rule': THRESHOLD_LABELS['D4'],
            'Group': gname, 'n': n, 'n_pos': n_pos,
            'ASI_undetermined': (int(ev['d4_asi_undetermined'].sum())
                                 if 'd4_asi_undetermined' in ev.columns else 0),
            **m})

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(OUTPUT_DIR, 'taa_threshold4_summary.csv'),
                                          index=False, encoding='utf-8-sig')
        print("\n  Saved: taa_threshold4_summary.csv")

    return fr


# ==========================================
# 17. BMI stratification
# ==========================================
def analyze_bmi_stratification(final_results, suffix=""):
    """
    Stratify CT-level data by BMI category and compare diagnostic performance
    across thresholds, focusing on whether higher BMI is associated with
    higher miss rate (FN rate = 1 - Sensitivity).

    BMI categories: <18.5 | 18.5-25 | 25-30 | 30-35 | >=35
    Rules evaluated: all declared diameter rules (D1-D4) whose column exists.
    Output: taa_bmi_stratification{suffix}.csv
    """
    print(f"\n{'#'*70}")
    print("BMI STRATIFICATION  -  Miss Rate (FN Rate) by BMI Category")
    print(f"{'#'*70}")

    fr = final_results.copy()
    if 'BMI_calc' not in fr.columns:
        print("  BMI_calc not in final_results - skipping BMI stratification.")
        return

    fr = fr.dropna(subset=['aortic_aneurysm_at_ct', 'BMI_calc']).copy()

    BMI_BINS   = [-np.inf, 18.5, 25.0, 30.0, 35.0, np.inf]
    BMI_LABELS = ['<18.5', '18.5-25', '25-30', '30-35', '>=35']
    fr['_bmi_cat'] = pd.Categorical(
        pd.cut(fr['BMI_calc'], bins=BMI_BINS, labels=BMI_LABELS),
        categories=BMI_LABELS, ordered=True)

    THRESHOLDS = labeled_thresholds(fr)

    # Helper to safely parse float from compute_metrics() formatted string
    def _mf(v):
        try:
            return float(str(v).split('/')[0].strip().rstrip('%'))
        except Exception:
            return np.nan

    # ---- print + collect stats ----
    all_rows = []
    for tl, logic in THRESHOLDS.items():
        pred_col = f'pred_{logic}'
        if pred_col not in fr.columns:
            continue

        print(f"\n  Threshold: {tl}")
        print(f"  {'BMI':12s}  {'n':7s}  {'TAA+':6s}  "
              f"{'RR/PPV':16s}  {'Accuracy':9s}  {'Sensitivity':11s}  "
              f"{'Specificity':11s}  {'PPV':9s}  {'NPV':9s}  "
              f"{'F1':9s}  {'AUC':7s}  FN_rate   TP   FP   FN   TN")
        print("  " + "-"*160)

        for bmi_cat in BMI_LABELS:
            sub = fr[fr['_bmi_cat'] == bmi_cat]
            ev  = sub.dropna(subset=['aortic_aneurysm_at_ct'])
            n_ev  = len(ev)
            if n_ev < 10:
                continue
            n_pos = int(ev['aortic_aneurysm_at_ct'].astype(int).sum())
            if n_pos == 0:
                continue

            m = compute_metrics(ev, logic)
            if m.get('Sensitivity (Recall)', 'N/A') == 'N/A':
                continue

            # FN rate = 1 - Sensitivity
            sens_f   = _mf(m['Sensitivity (Recall)'])
            fn_rate  = round(1.0 - sens_f, 4) if not np.isnan(sens_f) else np.nan

            print(f"  {bmi_cat:12s}  {n_ev:7,d}  {n_pos:6d}  "
                  f"{m['Recall rate (RR) / PPV']:16s}  "
                  f"{m['Accuracy']:9s}  "
                  f"{m['Sensitivity (Recall)']:11s}  "
                  f"{m['Specificity']:11s}  "
                  f"{m['PPV (Precision)']:9s}  "
                  f"{m['NPV']:9s}  "
                  f"{m['F1 Score']:9s}  "
                  f"{m['AUC']:7s}  "
                  f"{fn_rate!s:9s}  "
                  f"{m['TP']:4d} {m['FP']:4d} {m['FN']:4d} {m['TN']:4d}")

            all_rows.append(dict(
                threshold=tl, logic=logic, bmi_cat=bmi_cat,
                n_cts=n_ev, n_pos=n_pos,
                **{k: m[k] for k in [
                    'Recall rate (RR) / PPV', 'Accuracy',
                    'Sensitivity (Recall)', 'Specificity',
                    'PPV (Precision)', 'NPV', 'F1 Score', 'AUC',
                    'TP', 'FP', 'FN', 'TN',
                ] if k in m},
                FN_rate=fn_rate,
            ))

    # ---- trend summary ----
    if all_rows:
        df_bmi = pd.DataFrame(all_rows)
        df_bmi['_bmi_ord'] = pd.Categorical(
            df_bmi['bmi_cat'], categories=BMI_LABELS, ordered=True)
        df_bmi.sort_values(['threshold', '_bmi_ord'], inplace=True)
        df_bmi.drop(columns=['_bmi_ord'], inplace=True)
        df_bmi.to_csv(os.path.join(OUTPUT_DIR, f'taa_bmi_stratification{suffix}.csv'),
                      index=False, encoding='utf-8-sig')
        print(f"\n  Saved: taa_bmi_stratification{suffix}.csv")

        print("\n  FN Rate (1 - Sensitivity) trend across BMI categories:")
        for tl in THRESHOLDS:
            sub = df_bmi[df_bmi['threshold'] == tl]
            if len(sub) < 2:
                continue
            vals = sub.set_index('bmi_cat')['FN_rate']
            trend = ' -> '.join(
                f"{bmi_cat}: {vals[bmi_cat]:.3f}"
                for bmi_cat in BMI_LABELS if bmi_cat in vals.index
            )
            first = vals.iloc[0];  last = vals.iloc[-1]
            direction = (f"(up) +{last - first:.3f}" if last > first
                         else f"(down) {last - first:.3f}")
            print(f"    {tl:28s}: {trend}  [{direction}]")


# ==========================================
# 18. Entry point
# ==========================================

def main(argv=None):
    """Run the full evaluation and write the result tables."""
    parser = argparse.ArgumentParser(
        description="TAA screening accuracy from CT aortic measurements (INSPECT cohort).")
    parser.add_argument("--data-dir", default=os.environ.get("INSPECT_DATA_DIR", DATA_DIR),
                        help="OMOP tables and study mapping")
    parser.add_argument("--work-dir", default=os.environ.get("INSPECT_WORK_DIR", WORK_DIR),
                        help="master tables, cohort image_id lists, measurement CSV")
    parser.add_argument("--output-dir", default=os.environ.get("INSPECT_OUTPUT_DIR", OUTPUT_DIR),
                        help="directory for every CSV written")
    parser.add_argument("--measurement-csv", default=None,
                        help="override the aortic measurement table path")
    parser.add_argument("--study-mapping", default=None,
                        help="override the study mapping TSV path")
    args = parser.parse_args(argv)
    configure_paths(args.data_dir, args.work_dir, args.output_dir,
                    measurement_csv=args.measurement_csv,
                    study_mapping=args.study_mapping)

    # --- Step 1: Load cohort image_id lists ---
    print("=" * 70)
    print("TAA Diagnostic Accuracy Evaluation (image_id-list driven cohorts)")
    print("=" * 70)
    print(f"  data dir   : {DATA_DIR}")
    print(f"  work dir   : {WORK_DIR}")
    print(f"  output dir : {OUTPUT_DIR}")
    print(f"  measurements: {EXCEED_PATH}")
    print(threshold_spec_text())
    print("=" * 70)
    cohort_A_ids = load_image_id_list(COHORT_A_IMAGE_ID_LIST, label='Cohort A')
    cohort_B_ids = load_image_id_list(COHORT_B_IMAGE_ID_LIST, label='Cohort B')
    cohort_C_ids = load_image_id_list(COHORT_C_IMAGE_ID_LIST, label='Cohort C')
    all_cohort_ids = cohort_A_ids | cohort_B_ids | cohort_C_ids
    print(f"Using {len(all_cohort_ids):,} unique image IDs across A/B/C "
          f"for the evaluation universe.")

    # --- Step 2: Load measurement data filtered to the union of cohort image IDs ---
    df_meas = load_measurement_data(all_cohort_ids)

    # --- Step 3: Load ALL chest CTs from study mapping ---
    # This is the evaluation universe: every chest-enhanced CT resolved to person_id + date.
    df_all_chest = load_all_chest_cts(all_cohort_ids)

    # --- Step 4: Load I71/441 cohort master table (patient-level metadata only) ---
    df_master   = load_master_table()
    target_pids = set(df_master['person_id'].unique())
    cohort_pids_in_chest = set(df_all_chest['person_id'].unique()) & target_pids
    print(f"\nI71/441 cohort patients in chest-CT list: {len(cohort_pids_in_chest):,} "
          f"(out of {len(target_pids):,} total cohort patients)")

    # --- Step 5: Extract TAA diagnoses and surgeries for the full I71/441 cohort ---
    taa_diag  = extract_taa_diagnoses(target_pids)
    surg_info = extract_thoracic_surgery(target_pids)

    has_diag_set = set(taa_diag['person_id'])
    has_surg_set = set(surg_info['person_id'])
    print("\nI71/441 patient classification:")
    print(f"  Scenario A (diagnosis + surgery) : {len(has_diag_set & has_surg_set)}")
    print(f"  Scenario B (diagnosis only)       : {len(has_diag_set - has_surg_set)}")
    print(f"  Surgery only (no ICD TAA code)    : {len(has_surg_set - has_diag_set)}")
    n_neither = len(target_pids - has_diag_set - has_surg_set)
    print(f"  Neither (high-conf negative class) : {n_neither}")

    # --- Step 6: Assign gold-standard labels to ALL chest CTs ---
    # df_all_chest contains every chest CT (I71/441 or not).
    # assign_gold_standard_labels merges T_diag_first / T_surg_first by person_id.
    # CTs whose person_id has no TAA event receive label=0, negative_strict=1 (Neg1 rule)
    # automatically -- no manual fillna needed.
    df_labeled = assign_gold_standard_labels(df_all_chest, taa_diag, surg_info, df_master)

    # Restrict gold standard to CTs that also have measurement data
    if not df_meas.empty:
        meas_ids = set(df_meas['Sample_ID'].astype(str).str.strip().unique())
        df_labeled['image_id'] = df_labeled['image_id'].astype(str).str.strip()
        n_before = len(df_labeled)
        df_gold_full = df_labeled[df_labeled['image_id'].isin(meas_ids)].copy()
        print(f"\nRestricted to CTs with measurements: {n_before:,} -> {len(df_gold_full):,}")
        n_pos_u = int((df_gold_full['aortic_aneurysm_at_ct'] == 1).sum())
        n_neg_u = int((df_gold_full['aortic_aneurysm_at_ct'] == 0).sum())
        print(f"  Final universe: {len(df_gold_full):,} CTs | TAA+={n_pos_u} | TAA-={n_neg_u}")
        print(f"  Positive rate : {n_pos_u / len(df_gold_full) * 100:.2f}%")
    else:
        df_gold_full = df_labeled.copy()
        print("\nNo measurement data; evaluation uses all labelled chest CTs.")

    # --- Step 7: Pre-compute measurement predictions for all logics ---
    if not df_meas.empty:
        print("\nPre-computing measurement predictions for all logics...")
        all_pred_dfs = {}
        for logic_name in logics_config:
            pred_df = df_meas.groupby('Sample_ID')[
                ['Region', 'Measured_Value', 'Excess_Percentage']
            ].apply(lambda g: is_aneurysm_logic(g, logic=logic_name))

            pred_df = pred_df.rename(columns={
                'prediction':       f'pred_{logic_name}',
                'reason':           f'reason_{logic_name}',
                'max_measured_dia': f'max_dia_{logic_name}',
                'max_excess_pct':   f'max_excess_{logic_name}',
                'pred_ascending':   f'pred_asc_{logic_name}',
                'pred_descending':  f'pred_desc_{logic_name}',
                'pred_abdominal':   f'pred_abd_{logic_name}',
            }).reset_index()
            all_pred_dfs[logic_name] = pred_df

        print("Predictions computed for all logics.")

        # --- Step 8: Build final per-CT evaluation DataFrame ---
        final_results = build_final_results(df_gold_full, all_pred_dfs, logics_config.keys())

        n_gold = len(final_results)
        n_gold_pos = int((final_results['aortic_aneurysm_at_ct'] == 1).sum())
        print(f"\nFinal evaluation set: {n_gold} CTs | TAA+={n_gold_pos} "
              f"| TAA-={n_gold - n_gold_pos}")

        # --- Enrich with body metrics (Height/Weight/BMI/BSA) + region diameters + ASI/AHI ---
        print("\nEnriching final_results with body metrics and ASI/AHI indices...")
        final_results = enrich_with_body_metrics(final_results, df_meas)

        # --- Threshold 4: Sex-specific + ASI (adds pred_diameter_4 to final_results) ---
        final_results = compute_threshold4_performance(final_results)

        # --- Save full per-CT results ---
        final_results.to_csv(os.path.join(OUTPUT_DIR, 'taa_diagnostic_results.csv'),
                             index=False, encoding='utf-8-sig')
        print("Saved: taa_diagnostic_results.csv")

        # ==========================================================================
        # COHORT DEFINITIONS (driven by explicit image_id lists)
        # ==========================================================================
        cohort_A = select_cohort_by_image_ids(final_results, cohort_A_ids, 'Cohort A')
        cohort_B = select_cohort_by_image_ids(final_results, cohort_B_ids, 'Cohort B')
        cohort_C = select_cohort_by_image_ids(final_results, cohort_C_ids, 'Cohort C')

        print("\n  Cohort summary (pre-filter):")
        for label, frame in (('A', cohort_A), ('B', cohort_B), ('C', cohort_C)):
            print(f"    {label} (image_id list) : {len(frame):,} CTs, "
                  f"{frame['person_id'].nunique():,} patients")

        # Cohort C is documented as the "complete-measurement" subset (no missing
        # BMI/height/weight/BSA). The image_id list alone is not sufficient to
        # guarantee body-metric completeness, so enforce it here so that every
        # Cohort-C analysis (demographics table C, BMI stratification, Threshold 4)
        # shares the same denominator and taa_bmi_stratification.csv's n_cts matches
        # the Cohort C CT count.
        if len(cohort_C) > 0:
            required_cols = ['BMI_calc', 'Height_cal_m', 'Weight_kg', 'BSA_calc']
            missing_any = [c for c in required_cols if c not in cohort_C.columns]
            if missing_any:
                print(f"  Warning: Cohort C missing columns: {missing_any}")
            else:
                n_before = len(cohort_C)
                cohort_C = cohort_C[
                    cohort_C['BMI_calc'].notna() &
                    cohort_C['Height_cal_m'].notna() &
                    cohort_C['Weight_kg'].notna() &
                    cohort_C['BSA_calc'].notna()
                ].copy()
                print(f"  Cohort C completeness filter: {n_before:,} -> {len(cohort_C):,} CTs "
                      f"(removed {n_before - len(cohort_C):,} with missing body metrics)")

        cohort_A.to_csv(os.path.join(OUTPUT_DIR, 'taa_cohortA_demo_rawdata.csv'),
                        encoding='utf-8-sig')
        cohort_B.to_csv(os.path.join(OUTPUT_DIR, 'taa_cohortB_demo_rawdata.csv'),
                        encoding='utf-8-sig')
        cohort_C.to_csv(os.path.join(OUTPUT_DIR, 'taa_cohortC_demo_rawdata.csv'),
                        encoding='utf-8-sig')

        # ==========================================================================
        # TABLE 1s  (three separate demographic tables)
        # ==========================================================================
        build_demographic_table(
            cohort_A, cohort_label='A',
            description='All chest-enhanced CTs with aortic measurements (full universe)')
        build_demographic_table(
            cohort_B, cohort_label='B',
            description='Ultra-strict cohort: A1-2/B2 positives + high-confidence negatives '
                        '(used for diagnostic performance, era stratification, DCA)')
        build_demographic_table(
            cohort_C, cohort_label='C',
            description='Complete-measurement subset of B: no missing age/BMI/height/weight/BSA '
                        '(used for BMI stratification and Threshold 4 analysis)')

        # ==========================================================================
        # DIAGNOSTIC PERFORMANCE  (Cohort B)
        # ==========================================================================
        print(f"\n{'#'*70}")
        print("DIAGNOSTIC PERFORMANCE  (Cohort B: ultra-strict)")
        print(f"{'#'*70}")
        print("  Note: cohort B = Ultra-strict (includes dissection and non-dissection).")
        print("        No No-Dissection filter is applied to cohort B analyses.")

        for logic_name in ['zone', 'segments']:
            print_simple_results(cohort_B, logic_name)

        print(f"\n{'='*20} LOGIC: SEGMENTS (Summary, Cohort B) {'='*20}")
        seg_table = build_segments_summary_table(cohort_B)
        print(seg_table.to_string())
        seg_table.to_csv(os.path.join(OUTPUT_DIR, 'taa_summary_segments_B.csv'),
                         encoding='utf-8-sig')
        print("\nSaved: taa_summary_segments_B.csv")

        print(f"\n{'='*20} LOGIC: DIAMETER (Combined, Cohort B) {'='*20}")
        for sfx, (logic_name, lbl) in DIAMETER_SUFFIXES.items():
            print(f"  Suffix ({sfx}): {lbl}")
        diam_table = build_combined_diameter_table(cohort_B)
        print(diam_table.to_string())
        diam_table.to_csv(os.path.join(OUTPUT_DIR, 'taa_summary_diameter_B.csv'),
                          encoding='utf-8-sig')
        print("\nSaved: taa_summary_diameter_B.csv")

        # ==========================================================================
        # ERA STRATIFICATION + CLINICAL STATISTICS  (Cohort B)
        # ==========================================================================
        def run_stratified(func, df, name):
            print(f"\n{'='*70}\nRunning {name} - OVERALL\n{'='*70}")
            func(df, suffix="")

            gender_col = next((c for c in ['gender', 'sex'] if c in df.columns), None)
            if gender_col:
                sex_series = df[gender_col].astype(str).str.lower()
                m_mask = sex_series.str.startswith('m') & ~sex_series.str.startswith('f')
                f_mask = sex_series.str.startswith('f')

                df_m = df[m_mask]
                df_f = df[f_mask]

                if len(df_m) > 0:
                    print(f"\n{'='*70}\nRunning {name} - MALE\n{'='*70}")
                    func(df_m.copy(), suffix="_male")
                if len(df_f) > 0:
                    print(f"\n{'='*70}\nRunning {name} - FEMALE\n{'='*70}")
                    func(df_f.copy(), suffix="_female")
            else:
                print(f"  Gender column not found in df. Skipping sex-stratified {name}.")

        run_stratified(analyze_clinical_statistics, cohort_B, "CLINICAL STATISTICS / DCA")
        run_stratified(analyze_era_threshold_comparison, cohort_B, "ERA STRATIFICATION")

        # ==========================================================================
        # BMI STRATIFICATION + THRESHOLD 4  (Cohort C)
        # ==========================================================================
        print(f"\n{'#'*70}")
        print("BMI STRATIFICATION + THRESHOLD 4  (Cohort C: complete measurements)")
        print(f"{'#'*70}")

        run_stratified(analyze_bmi_stratification, cohort_C, "BMI STRATIFICATION")

        # ==========================================================================
        # ADDITIONAL ANALYSES  (full measurement universe)
        # ==========================================================================
        analyze_diameter_distributions(df_meas, df_gold_full, surg_info=surg_info)
        analyze_progression_and_surgery(
            df_meas, df_gold_full, all_pred_dfs, logics_config,
            surg_info=surg_info,
        )

    else:
        # No measurement data: save gold-standard labels only
        df_gold_full.to_csv(os.path.join(OUTPUT_DIR, 'taa_gold_standard_labels.csv'),
                            index=False, encoding='utf-8-sig')
        print("Saved: taa_gold_standard_labels.csv (gold-standard labels only, no measurements)")

    print("\n" + "=" * 70)
    print("Evaluation complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
