"""Legacy diabetes, heart, and kidney serving feature metadata.

The legacy models consume label-encoded files produced by the preprocessing
notebook, which does not persist its encoder mappings. Code-to-label tables
below were recovered by pairing `*_token_standardized.csv` with
`*_encoded.csv` row by row (one-to-one for every feature). They describe the
codes the models were trained on and nothing beyond that.
"""

from __future__ import annotations

from app.services.feature_specs import (
    SOURCE_PROCESSED_PAIR,
    SOURCE_REPOSITORY,
    SOURCE_UCI,
    FeatureGroup,
    FeatureOption,
    FeatureSpec,
    choices,
)

UCI_HEART_UNITS = "UCI Heart Disease variable table"
UCI_CKD_UNITS = "UCI Chronic Kidney Disease variable table"

# ---------------------------------------------------------------- diabetes
DIABETES_GROUPS: tuple[FeatureGroup, ...] = (
    FeatureGroup("history", "Demographics and history"),
    FeatureGroup(
        "measurements",
        "Measurements",
        "Field names come from the training file. It has no file-specific codebook, so units are not verified.",
    ),
)

_DIABETES_UNITS_NOTE = "No file-specific codebook; units and valid ranges are not verified."
_DIABETES_ZERO_CAUTION = (
    "Zero values appear in the training file. Whether zero means a missing measurement is unresolved."
)

DIABETES_FEATURES: dict[str, FeatureSpec] = {
    "Pregnancies": FeatureSpec(
        name="Pregnancies",
        label="Pregnancies",
        description="Number of pregnancies recorded.",
        group="history",
        kind="number",
        step=1,
        integer=True,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "Glucose": FeatureSpec(
        name="Glucose",
        label="Glucose",
        description="Glucose measurement as named in the training file.",
        group="measurements",
        kind="number",
        step=1,
        value_note=_DIABETES_UNITS_NOTE,
        caution=_DIABETES_ZERO_CAUTION,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "BloodPressure": FeatureSpec(
        name="BloodPressure",
        label="Blood pressure",
        description="Blood pressure measurement as named in the training file.",
        group="measurements",
        kind="number",
        step=1,
        value_note=_DIABETES_UNITS_NOTE,
        caution=_DIABETES_ZERO_CAUTION,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "SkinThickness": FeatureSpec(
        name="SkinThickness",
        label="Skin thickness",
        description="Skin-fold thickness measurement as named in the training file.",
        group="measurements",
        kind="number",
        step=1,
        value_note=_DIABETES_UNITS_NOTE,
        caution=_DIABETES_ZERO_CAUTION,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "Insulin": FeatureSpec(
        name="Insulin",
        label="Insulin",
        description="Insulin measurement as named in the training file.",
        group="measurements",
        kind="number",
        step=1,
        value_note=_DIABETES_UNITS_NOTE,
        caution=_DIABETES_ZERO_CAUTION,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "BMI": FeatureSpec(
        name="BMI",
        label="Body mass index",
        description="Body mass index.",
        group="measurements",
        kind="number",
        step=0.1,
        value_note=_DIABETES_UNITS_NOTE,
        caution=_DIABETES_ZERO_CAUTION,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "DiabetesPedigreeFunction": FeatureSpec(
        name="DiabetesPedigreeFunction",
        label="Diabetes pedigree function",
        description="Family-history score named DiabetesPedigreeFunction in the training file.",
        group="history",
        kind="number",
        step=0.001,
        value_note=_DIABETES_UNITS_NOTE,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
    "Age": FeatureSpec(
        name="Age",
        label="Age",
        description="Age in years.",
        group="history",
        kind="number",
        unit="years",
        unit_source="Feature name; no codebook for this file",
        step=1,
        integer=True,
        source=SOURCE_REPOSITORY,
        observed_stats=True,
    ),
}

# ------------------------------------------------------------------- heart
HEART_GROUPS: tuple[FeatureGroup, ...] = (
    FeatureGroup("demographics", "Demographics and source", "Age, sex, and the contributing data source."),
    FeatureGroup("resting", "Symptoms and resting measures"),
    FeatureGroup("exercise", "Exercise test"),
    FeatureGroup("imaging", "Imaging and thalassemia"),
)

_HEART_ENCODED_NOTE = (
    "Encoded value: the notebook label-encodes this field and does not store the mapping. "
    "Labels shown were recovered by pairing the processed files."
)
_HEART_UNIT_CAUTION = (
    "Units follow the UCI Heart Disease documentation; the local CSV is not tied to a specific UCI release."
)
_HEART_ZERO_CAUTION = "Zero values appear in the training file; their meaning (for example missing) is unresolved."

HEART_FEATURES: dict[str, FeatureSpec] = {
    "age": FeatureSpec(
        name="age",
        label="Age",
        description="Age in years.",
        group="demographics",
        kind="number",
        unit="years",
        unit_source=UCI_HEART_UNITS,
        step=1,
        integer=True,
        source=SOURCE_UCI,
        observed_stats=True,
    ),
    "sex": FeatureSpec(
        name="sex",
        label="Sex",
        description="Sex recorded in the source data.",
        group="demographics",
        kind="choice",
        options=choices((0, "Female"), (1, "Male")),
        value_note=_HEART_ENCODED_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "dataset": FeatureSpec(
        name="dataset",
        label="Data source site",
        description="Contributing database that recorded the case.",
        group="demographics",
        kind="choice",
        options=choices((0, "Cleveland"), (1, "Hungary"), (2, "Switzerland"), (3, "VA Long Beach")),
        value_note=_HEART_ENCODED_NOTE,
        caution="The data source site is a predictor in the saved schema, so the model can learn site differences.",
        source=SOURCE_PROCESSED_PAIR,
    ),
    "cp": FeatureSpec(
        name="cp",
        label="Chest pain type",
        description="Type of chest pain recorded.",
        group="resting",
        kind="choice",
        options=choices(
            (0, "Asymptomatic"),
            (1, "Atypical angina"),
            (2, "Non-anginal pain"),
            (3, "Typical angina"),
        ),
        value_note=_HEART_ENCODED_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "trestbps": FeatureSpec(
        name="trestbps",
        label="Resting blood pressure",
        description="Resting blood pressure on admission to the hospital.",
        group="resting",
        kind="number",
        unit="mm Hg",
        unit_source=UCI_HEART_UNITS,
        step=1,
        value_note=_HEART_UNIT_CAUTION,
        caution=_HEART_ZERO_CAUTION,
        source=SOURCE_UCI,
        observed_stats=True,
    ),
    "chol": FeatureSpec(
        name="chol",
        label="Serum cholesterol",
        description="Serum cholesterol.",
        group="resting",
        kind="number",
        unit="mg/dl",
        unit_source=UCI_HEART_UNITS,
        step=1,
        value_note=_HEART_UNIT_CAUTION,
        caution=_HEART_ZERO_CAUTION,
        source=SOURCE_UCI,
        observed_stats=True,
    ),
    "fbs": FeatureSpec(
        name="fbs",
        label="Fasting blood sugar above 120 mg/dl",
        description="Whether fasting blood sugar exceeded 120 mg/dl.",
        group="resting",
        kind="choice",
        options=choices((0, "False"), (1, "True")),
        value_note=_HEART_ENCODED_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "restecg": FeatureSpec(
        name="restecg",
        label="Resting ECG result",
        description="Resting electrocardiographic result.",
        group="resting",
        kind="choice",
        options=choices((0, "LV hypertrophy"), (1, "Normal"), (2, "ST-T abnormality")),
        value_note=_HEART_ENCODED_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "thalch": FeatureSpec(
        name="thalch",
        label="Maximum heart rate achieved",
        description="Maximum heart rate achieved during the exercise test (UCI name: thalach).",
        group="exercise",
        kind="number",
        step=1,
        value_note=_HEART_UNIT_CAUTION,
        source=SOURCE_UCI,
        observed_stats=True,
    ),
    "exang": FeatureSpec(
        name="exang",
        label="Exercise-induced angina",
        description="Whether exercise induced angina.",
        group="exercise",
        kind="choice",
        options=choices((0, "False"), (1, "True")),
        value_note=_HEART_ENCODED_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "oldpeak": FeatureSpec(
        name="oldpeak",
        label="ST depression (exercise vs rest)",
        description="ST depression induced by exercise relative to rest.",
        group="exercise",
        kind="number",
        step=0.1,
        source=SOURCE_UCI,
        observed_stats=True,
    ),
    "slope": FeatureSpec(
        name="slope",
        label="Slope of peak exercise ST segment",
        description="Slope of the peak exercise ST segment.",
        group="exercise",
        kind="choice",
        options=choices((0, "Downsloping"), (1, "Flat"), (2, "Upsloping")),
        value_note=_HEART_ENCODED_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "ca": FeatureSpec(
        name="ca",
        label="Major vessels colored by fluoroscopy",
        description="Number of major vessels (0 to 3) colored by fluoroscopy.",
        group="imaging",
        kind="choice",
        options=choices((0, "0 vessels"), (1, "1 vessel"), (2, "2 vessels"), (3, "3 vessels")),
        value_note="Count recorded in the source data; no encoding is applied.",
        source=SOURCE_UCI,
    ),
    "thal": FeatureSpec(
        name="thal",
        label="Thalassemia",
        description="Thalassemia test result category.",
        group="imaging",
        kind="choice",
        options=choices((0, "Fixed defect"), (1, "Normal"), (2, "Reversable defect")),
        value_note=_HEART_ENCODED_NOTE + " The source spelling \"reversable\" is kept.",
        source=SOURCE_PROCESSED_PAIR,
    ),
}

# ------------------------------------------------------------------ kidney
KIDNEY_GROUPS: tuple[FeatureGroup, ...] = (
    FeatureGroup("demographics", "Age"),
    FeatureGroup("urinalysis", "Urinalysis"),
    FeatureGroup("blood_chemistry", "Blood chemistry"),
    FeatureGroup("hematology", "Blood counts"),
    FeatureGroup("history", "History and symptoms"),
    FeatureGroup(
        "local_fields",
        "Additional local fields",
        "These fields are not defined by the UCI codebook; their meaning is unresolved in the repository.",
    ),
)

_KIDNEY_BIN_NOTE = (
    "Binned value: the processed file stores a numeric range, and the model receives its label-encoded code. "
    "Codes are not in numeric order. Only bins observed in the training data are offered."
)
_KIDNEY_BINARY_NOTE = (
    "Encoded 0/1 value. The repository does not document what 0 and 1 mean for this field."
)
_KIDNEY_UCI_UNIT_NOTE = "Reference unit from the UCI CKD variable table; the local file's units are not verified."

# (code, bin token) tuples ordered by bin value; ">=" replaces the file's "\u2265".
KIDNEY_BINS: dict[str, tuple[tuple[int, str], ...]] = {
    "age": (
        (8, "< 12"), (0, "12 - 20"), (1, "20 - 27"), (2, "27 - 35"), (3, "35 - 43"),
        (4, "43 - 51"), (5, "51 - 59"), (6, "59 - 66"), (7, "66 - 74"), (9, ">= 74"),
    ),
    "sg": ((3, "< 1.007"), (0, "1.009 - 1.011"), (1, "1.015 - 1.017"), (2, "1.019 - 1.021"), (4, ">= 1.023")),
    "al": ((3, "< 0"), (0, "1 - 1"), (1, "2 - 2"), (2, "3 - 3"), (4, ">= 4")),
    "su": ((4, "< 0"), (0, "1 - 2"), (1, "2 - 2"), (2, "3 - 4"), (3, "4 - 4"), (5, ">= 4")),
    "bgr": (
        (8, "< 112"), (0, "112 - 154"), (1, "154 - 196"), (2, "196 - 238"), (3, "238 - 280"),
        (4, "280 - 322"), (5, "322 - 364"), (6, "364 - 406"), (7, "406 - 448"), (9, ">= 448"),
    ),
    "bu": (
        (6, "< 48.1"), (4, "48.1 - 86.2"), (5, "86.2 - 124.3"), (0, "124.3 - 162.4"),
        (1, "162.4 - 200.5"), (2, "200.5 - 238.6"), (3, "238.6 - 276.7"), (7, ">= 352.9"),
    ),
    "sod": (
        (7, "< 118"), (0, "118 - 123"), (1, "123 - 128"), (2, "128 - 133"), (3, "133 - 138"),
        (4, "138 - 143"), (5, "143 - 148"), (6, "148 - 153"), (8, ">= 158"),
    ),
    "sc": (
        (5, "< 3.65"), (2, "3.65 - 6.8"), (3, "6.8 - 9.95"), (4, "9.95 - 13.1"),
        (0, "13.1 - 16.25"), (1, "16.25 - 19.4"), (6, ">= 28.85"),
    ),
    "pot": ((2, "< 7.31"), (1, "7.31 - 11.72"), (0, "38.18 - 42.59"), (3, ">= 42.59")),
    "hemo": (
        (8, "< 6.1"), (5, "6.1 - 7.4"), (6, "7.4 - 8.7"), (7, "8.7 - 10"), (0, "10 - 11.3"),
        (1, "11.3 - 12.6"), (2, "12.6 - 13.9"), (3, "13.9 - 15.2"), (4, "15.2 - 16.5"), (9, ">= 16.5"),
    ),
    "pcv": (
        (8, "< 17.9"), (0, "17.9 - 21.8"), (1, "21.8 - 25.7"), (2, "25.7 - 29.6"), (3, "29.6 - 33.5"),
        (4, "33.5 - 37.4"), (5, "37.4 - 41.3"), (6, "41.3 - 45.2"), (7, "45.2 - 49.1"), (9, ">= 49.1"),
    ),
    "rbcc": (
        (7, "< 2.69"), (0, "2.69 - 3.28"), (1, "3.28 - 3.87"), (2, "3.87 - 4.46"), (3, "4.46 - 5.05"),
        (4, "5.05 - 5.64"), (5, "5.64 - 6.23"), (6, "6.23 - 6.82"), (8, ">= 7.41"),
    ),
    "wbcc": (
        (7, "< 4980"), (4, "4980 - 7360"), (5, "7360 - 9740"), (6, "9740 - 12120"), (0, "12120 - 14500"),
        (1, "14500 - 16880"), (2, "16880 - 19260"), (3, "19260 - 21640"), (8, ">= 24020"),
    ),
    "grf": (
        (8, "< 26.6175"), (5, "26.6175 - 51.7832"), (6, "51.7832 - 76.949"), (7, "76.949 - 102.115"),
        (0, "102.115 - 127.281"), (1, "127.281 - 152.446"), (2, "152.446 - 177.612"),
        (3, "177.612 - 202.778"), (4, "202.778 - 227.944"), (9, ">= 227.944"),
    ),
}

KIDNEY_STAGE_OPTIONS: tuple[tuple[int, str], ...] = ((0, "s1"), (1, "s2"), (2, "s3"), (3, "s4"), (4, "s5"))


def _bin_options(feature: str) -> tuple[FeatureOption, ...]:
    return tuple(FeatureOption(value=code, label=f"{token}  (code {code})") for code, token in KIDNEY_BINS[feature])


def _binned(
    name: str,
    label: str,
    description: str,
    group: str,
    *,
    unit: str | None = None,
) -> FeatureSpec:
    return FeatureSpec(
        name=name,
        label=label,
        description=description,
        group=group,
        kind="choice",
        options=_bin_options(name),
        unit=unit,
        unit_source=UCI_CKD_UNITS if unit else None,
        value_note=_KIDNEY_BIN_NOTE + (f" {_KIDNEY_UCI_UNIT_NOTE}" if unit else ""),
        source=SOURCE_PROCESSED_PAIR,
    )


def _binary(name: str, label: str, description: str, group: str) -> FeatureSpec:
    return FeatureSpec(
        name=name,
        label=label,
        description=description,
        group=group,
        kind="choice",
        options=choices((0, "Encoded 0"), (1, "Encoded 1")),
        value_note=_KIDNEY_BINARY_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    )


KIDNEY_FEATURES: dict[str, FeatureSpec] = {
    "bp (Diastolic)": FeatureSpec(
        name="bp (Diastolic)",
        label="bp (Diastolic), local field",
        description="Locally named blood-pressure field stored as an encoded 0/1 value.",
        group="local_fields",
        kind="choice",
        options=choices((0, "Encoded 0"), (1, "Encoded 1")),
        value_note=_KIDNEY_BINARY_NOTE,
        source=SOURCE_PROCESSED_PAIR,
    ),
    "bp limit": FeatureSpec(
        name="bp limit",
        label="bp limit, local field",
        description="Locally named blood-pressure limit field stored as an encoded 0/1/2 value.",
        group="local_fields",
        kind="choice",
        options=choices((0, "Encoded 0"), (1, "Encoded 1"), (2, "Encoded 2")),
        value_note="Encoded 0/1/2 value. The repository does not document what these codes mean.",
        source=SOURCE_PROCESSED_PAIR,
    ),
    "sg": _binned("sg", "Specific gravity", "Urine specific gravity (binned).", "urinalysis"),
    "al": _binned("al", "Albumin", "Urine albumin (binned).", "urinalysis"),
    "rbc": _binary("rbc", "Red blood cells (urine)", "Red blood cells in urine.", "urinalysis"),
    "su": _binned("su", "Sugar", "Urine sugar (binned).", "urinalysis"),
    "pc": _binary("pc", "Pus cell", "Pus cells in urine.", "urinalysis"),
    "pcc": _binary("pcc", "Pus cell clumps", "Pus cell clumps in urine.", "urinalysis"),
    "ba": _binary("ba", "Bacteria", "Bacteria in urine.", "urinalysis"),
    "bgr": _binned("bgr", "Blood glucose (random)", "Random blood glucose (binned).", "blood_chemistry", unit="mgs/dl"),
    "bu": _binned("bu", "Blood urea", "Blood urea (binned).", "blood_chemistry", unit="mgs/dl"),
    "sod": _binned("sod", "Sodium", "Serum sodium (binned).", "blood_chemistry", unit="mEq/L"),
    "sc": _binned("sc", "Serum creatinine", "Serum creatinine (binned).", "blood_chemistry", unit="mgs/dl"),
    "pot": _binned("pot", "Potassium", "Serum potassium (binned).", "blood_chemistry", unit="mEq/L"),
    "hemo": _binned("hemo", "Hemoglobin", "Hemoglobin (binned).", "hematology", unit="gms"),
    "pcv": _binned("pcv", "Packed cell volume", "Packed cell volume (binned).", "hematology"),
    "rbcc": _binned("rbcc", "Red blood cell count", "Red blood cell count (binned).", "hematology", unit="millions/cmm"),
    "wbcc": _binned("wbcc", "White blood cell count", "White blood cell count (binned).", "hematology", unit="cells/cmm"),
    "htn": _binary("htn", "Hypertension", "History of hypertension.", "history"),
    "dm": _binary("dm", "Diabetes mellitus", "History of diabetes mellitus.", "history"),
    "cad": _binary("cad", "Coronary artery disease", "History of coronary artery disease.", "history"),
    "appet": _binary("appet", "Appetite", "Appetite assessment.", "history"),
    "pe": _binary("pe", "Pedal edema", "Pedal edema.", "history"),
    "ane": _binary("ane", "Anemia", "Anemia indicator.", "history"),
    "grf": FeatureSpec(
        name="grf",
        label="GRF (local field)",
        description="Locally added field whose definition is unresolved in the repository (binned).",
        group="local_fields",
        kind="choice",
        options=_bin_options("grf"),
        value_note=_KIDNEY_BIN_NOTE,
        caution="This field is not defined by the UCI CKD codebook; its relationship to the target is unresolved.",
        source=SOURCE_PROCESSED_PAIR,
    ),
    "stage": FeatureSpec(
        name="stage",
        label="Stage (local field)",
        description="Locally added stage field whose definition is unresolved in the repository.",
        group="local_fields",
        kind="choice",
        options=tuple(FeatureOption(value=code, label=f"{token}  (code {code})") for code, token in KIDNEY_STAGE_OPTIONS),
        value_note="Encoded value: the notebook label-encodes the stage tokens s1 to s5.",
        caution="This field is not defined by the UCI CKD codebook; its relationship to the target is unresolved.",
        source=SOURCE_PROCESSED_PAIR,
    ),
    "age": _binned("age", "Age", "Age (binned).", "demographics", unit="years"),
}
