from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    input_file: str
    target_column: str
    group_column: str | None = None


DATASET_CONFIGS = {
    "diabetes": DatasetConfig(
        name="diabetes",
        input_file="diabetes_encoded.csv",
        target_column="Outcome",
    ),
    "heart": DatasetConfig(
        name="heart",
        input_file="heart_disease_uci_encoded.csv",
        target_column="num",
    ),
    "kidney": DatasetConfig(
        name="kidney",
        input_file="ckd-dataset-v2_encoded.csv",
        target_column="class",
    ),
    "brfss_diabetes": DatasetConfig(
        name="brfss_diabetes",
        input_file="brfss_diabetes.csv",
        target_column="target",
    ),
    "brfss_heart": DatasetConfig(
        name="brfss_heart",
        input_file="brfss_heart.csv",
        target_column="target",
    ),
    "brfss_kidney": DatasetConfig(
        name="brfss_kidney",
        input_file="brfss_kidney.csv",
        target_column="target",
    ),
    "uci_liver": DatasetConfig(
        name="uci_liver",
        input_file="uci_liver.csv",
        target_column="liver_disease",
    ),
    "uci_parkinsons": DatasetConfig(
        name="uci_parkinsons",
        input_file="uci_parkinsons.csv",
        target_column="status",
        group_column="subject_id",
    ),
    "uci_breast": DatasetConfig(
        name="uci_breast",
        input_file="uci_breast.csv",
        target_column="malignant",
    ),
    "nhanes_anemia": DatasetConfig(
        name="nhanes_anemia",
        input_file="nhanes_anemia.csv",
        target_column="anemia",
    ),
}

LEGACY_DATASET_NAMES = ("diabetes", "heart", "kidney")
BRFSS_DATASET_NAMES = ("brfss_diabetes", "brfss_heart", "brfss_kidney")
PUBLIC_BENCHMARK_DATASET_NAMES = ("uci_liver", "uci_parkinsons", "uci_breast", "nhanes_anemia")
BRFSS_CATEGORICAL_FEATURES = (
    "GENHLTH",
    "EXERANY2",
    "_SMOKER3",
    "SEXVAR",
    "EDUCA",
    "INCOME3",
    "EMPLOY1",
    "_RACE",
    "PERSDOC3",
    "MEDCOST1",
    "CHECKUP1",
)
DATASET_CATEGORICAL_FEATURES = {
    "uci_liver": ("Gender",),
    "nhanes_anemia": ("RIAGENDR", "RIDRETH3"),
}


def get_input_path(data_dir: Path, dataset_name: str) -> Path:
    return data_dir / DATASET_CONFIGS[dataset_name].input_file
