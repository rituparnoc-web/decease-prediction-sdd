"""Prepare separate public benchmarks for diseases not covered by the main cohorts."""

from __future__ import annotations

import json
import argparse
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.file_utils import sha256_file as _sha256
from src.training.experiment_safety import VersionedRun


UCI_SOURCES = {
    "uci_liver": {
        "filename": "uci_ilpd_225.zip",
        "url": "https://archive.ics.uci.edu/static/public/225/ilpd+indian+liver+patient+dataset.zip",
        "member": "Indian Liver Patient Dataset (ILPD).csv",
        "citation": "UCI Machine Learning Repository, ILPD, DOI 10.24432/C5D02C",
        "license": "CC BY 4.0 (as stated by UCI)",
    },
    "uci_parkinsons": {
        "filename": "uci_parkinsons_174.zip",
        "url": "https://archive.ics.uci.edu/static/public/174/parkinsons.zip",
        "member": "parkinsons.data",
        "citation": "UCI Machine Learning Repository, Parkinsons, DOI 10.24432/C59C74",
        "license": "CC BY 4.0 (as stated by UCI)",
    },
    "uci_breast": {
        "filename": "uci_wdbc_17.zip",
        "url": "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
        "member": "wdbc.data",
        "citation": "UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic), DOI 10.24432/C5DW2B",
        "license": "CC BY 4.0 (as stated by UCI)",
    },
}

NHANES_SOURCES = {
    "demographics": {
        "filename": "nhanes_2021_2023_DEMO_L.xpt",
        "url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.xpt",
    },
    "complete_blood_count": {
        "filename": "nhanes_2021_2023_CBC_L.xpt",
        "url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/CBC_L.xpt",
    },
}

ILPD_COLUMNS = (
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Proteins",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
    "liver_disease_source_code",
)
WDBC_FEATURES = (
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
)
WDBC_COLUMNS = (
    "id",
    "diagnosis_source_code",
    *(f"{feature}_{statistic}" for statistic in ("mean", "se", "worst") for feature in WDBC_FEATURES),
)
NHANES_FEATURE_COLUMNS = (
    "RIDAGEYR",
    "RIAGENDR",
    "RIDRETH3",
    "LBXWBCSI",
    "LBXLYPCT",
    "LBXMOPCT",
    "LBXNEPCT",
    "LBXEOPCT",
    "LBXBAPCT",
    "LBDLYMNO",
    "LBDMONO",
    "LBDNENO",
    "LBDEONO",
    "LBDBANO",
    "LBXRBCSI",
    "LBXHCT",
    "LBXMCVSI",
    "LBXMC",
    "LBXMCHSI",
    "LBXRDW",
    "LBXPLTSI",
    "LBXMPSI",
    "LBXNRBC",
)


def _read_zip_csv(path: Path, member: str, header: int | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset archive was not found: {path}")
    with zipfile.ZipFile(path) as archive:
        if member not in archive.namelist():
            raise ValueError(f"Expected {member!r} inside dataset archive {path}.")
        with archive.open(member) as stream:
            return pd.read_csv(stream, header=header)


def prepare_uci_liver(path: Path) -> pd.DataFrame:
    frame = _read_zip_csv(path, UCI_SOURCES["uci_liver"]["member"])
    if frame.shape[1] != len(ILPD_COLUMNS):
        raise ValueError(f"ILPD schema changed: expected 11 columns, found {frame.shape[1]}.")
    frame.columns = ILPD_COLUMNS
    target = pd.to_numeric(frame.pop("liver_disease_source_code"), errors="coerce")
    frame["liver_disease"] = target.map({1: 1, 2: 0}).astype("Int64")
    return frame


def prepare_uci_parkinsons(path: Path) -> pd.DataFrame:
    frame = _read_zip_csv(path, UCI_SOURCES["uci_parkinsons"]["member"], header=0)
    if "name" not in frame or "status" not in frame:
        raise ValueError("Parkinson's data must contain recording name and status columns.")
    frame["subject_id"] = frame["name"].astype(str).str.rsplit("_", n=1).str[0]
    frame = frame.drop(columns=["name"])
    frame["status"] = pd.to_numeric(frame["status"], errors="coerce").astype("Int64")
    subject_label_counts = frame.groupby("subject_id")["status"].nunique(dropna=True)
    if (subject_label_counts > 1).any():
        raise ValueError("Parkinson's status is inconsistent within a subject group.")
    return frame


def prepare_uci_breast(path: Path) -> pd.DataFrame:
    frame = _read_zip_csv(path, UCI_SOURCES["uci_breast"]["member"])
    if frame.shape[1] != len(WDBC_COLUMNS):
        raise ValueError(f"WDBC schema changed: expected 32 columns, found {frame.shape[1]}.")
    frame.columns = WDBC_COLUMNS
    frame["malignant"] = frame.pop("diagnosis_source_code").map({"M": 1, "B": 0}).astype("Int64")
    return frame


def prepare_nhanes_anemia(demographics_path: Path, cbc_path: Path) -> pd.DataFrame:
    if not demographics_path.exists() or not cbc_path.exists():
        missing = [str(path) for path in (demographics_path, cbc_path) if not path.exists()]
        raise FileNotFoundError(f"NHANES source files were not found: {missing}")

    demographics = pd.read_sas(demographics_path, format="xport")
    cbc = pd.read_sas(cbc_path, format="xport")
    required_demo = {"SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "RIDEXPRG"}
    required_cbc = {"SEQN", "LBXHGB", "WTPH2YR", *NHANES_FEATURE_COLUMNS[3:]}
    missing_demo = sorted(required_demo - set(demographics.columns))
    missing_cbc = sorted(required_cbc - set(cbc.columns))
    if missing_demo or missing_cbc:
        raise ValueError(f"NHANES schema is missing demographics={missing_demo}, CBC={missing_cbc}.")

    frame = demographics.loc[:, ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "RIDEXPRG"]].merge(
        cbc.loc[:, ["SEQN", "LBXHGB", "WTPH2YR", *NHANES_FEATURE_COLUMNS[3:]]],
        on="SEQN",
        how="inner",
        validate="one_to_one",
    )
    age = pd.to_numeric(frame["RIDAGEYR"], errors="coerce")
    sex = pd.to_numeric(frame["RIAGENDR"], errors="coerce")
    hemoglobin = pd.to_numeric(frame["LBXHGB"], errors="coerce")
    adult = (age >= 20) & sex.isin([1, 2]) & hemoglobin.notna()

    # Pregnancy status is collected for women aged 20-44; exclude pregnancy and unresolved status.
    pregnancy_screened = sex.eq(2) & age.between(20, 44)
    not_pregnant = pd.to_numeric(frame["RIDEXPRG"], errors="coerce").eq(2)
    eligible = adult & (~pregnancy_screened | not_pregnant)
    frame = frame.loc[eligible].copy()
    age = age.loc[eligible]
    sex = sex.loc[eligible]
    hemoglobin = hemoglobin.loc[eligible]

    frame["anemia"] = np.where(
        sex.eq(1),
        hemoglobin < 13.0,
        hemoglobin < 12.0,
    ).astype("int8")
    frame["_SURVEY_WEIGHT"] = pd.to_numeric(frame.pop("WTPH2YR"), errors="coerce")
    frame = frame.loc[:, [*NHANES_FEATURE_COLUMNS[:1], *NHANES_FEATURE_COLUMNS[1:3], *NHANES_FEATURE_COLUMNS[3:], "_SURVEY_WEIGHT", "anemia"]]
    return frame.reset_index(drop=True)


def prepare_public_disease_datasets(
    data_dir: Path = Path("data/external"),
    output_dir: Path = Path("data/processed"),
    manifest_path: Path = Path("reports/public-disease-dataset-preparation.json"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        "uci_liver": prepare_uci_liver(data_dir / UCI_SOURCES["uci_liver"]["filename"]),
        "uci_parkinsons": prepare_uci_parkinsons(data_dir / UCI_SOURCES["uci_parkinsons"]["filename"]),
        "uci_breast": prepare_uci_breast(data_dir / UCI_SOURCES["uci_breast"]["filename"]),
        "nhanes_anemia": prepare_nhanes_anemia(
            data_dir / NHANES_SOURCES["demographics"]["filename"],
            data_dir / NHANES_SOURCES["complete_blood_count"]["filename"],
        ),
    }
    source_files = {
        **{name: data_dir / details["filename"] for name, details in UCI_SOURCES.items()},
        **{name: data_dir / details["filename"] for name, details in NHANES_SOURCES.items()},
    }
    target_columns = {
        "uci_liver": "liver_disease",
        "uci_parkinsons": "status",
        "uci_breast": "malignant",
        "nhanes_anemia": "anemia",
    }
    outputs: dict[str, Any] = {}
    for dataset_name, frame in datasets.items():
        path = output_dir / f"{dataset_name}.csv"
        frame.to_csv(path, index=False)
        target = frame[target_columns[dataset_name]]
        outputs[dataset_name] = {
            "output_file": str(path),
            "output_sha256": _sha256(path),
            "rows": int(len(frame)),
            "columns": frame.columns.tolist(),
            "target": target_columns[dataset_name],
            "class_counts": {
                str(label): int(count)
                for label, count in target.value_counts(dropna=False).sort_index().items()
            },
            "missing_cells": int(frame.isna().sum().sum()),
            "subject_groups": (
                int(frame["subject_id"].nunique()) if "subject_id" in frame.columns else None
            ),
        }

    manifest = {
        "preparation_configuration": {
            "source_directory": str(data_dir),
            "output_directory": str(output_dir),
            "target_columns": target_columns,
        },
        "sources": {
            name: {
                **details,
                "sha256": _sha256(source_files[name]),
                "bytes": int(source_files[name].stat().st_size),
            }
            for name, details in {**UCI_SOURCES, **NHANES_SOURCES}.items()
        },
        "targets": {
            "uci_liver": "UCI Selector 1 (liver disease) => 1; Selector 2 => 0.",
            "uci_parkinsons": "UCI status: 1 Parkinson's; 0 healthy. Repeated recordings grouped by subject_id.",
            "uci_breast": "WDBC diagnosis M (malignant) => 1; B (benign) => 0.",
            "nhanes_anemia": (
                "NHANES 2021-2023 adults aged 20+ with CBC hemoglobin; WHO adult cutoffs "
                "<13.0 g/dL for males and <12.0 g/dL for females. Exclude women aged 20-44 "
                "unless NHANES pregnancy status is explicitly not pregnant. This is a threshold-derived "
                "cross-sectional label, not a future anemia prediction."
            ),
        },
        "datasets": outputs,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public benchmark datasets and provenance manifest.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/external"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifest", type=Path, default=Path("reports/public-disease-dataset-preparation.json"))
    parser.add_argument("--experiment-id")
    parser.add_argument("--experiment-root", type=Path)
    args = parser.parse_args()
    if bool(args.experiment_id) != bool(args.experiment_root):
        raise ValueError("--experiment-id and --experiment-root must be provided together.")
    versioned_run = None
    if args.experiment_id:
        if args.output_dir != Path("data/processed") or args.manifest != Path("reports/public-disease-dataset-preparation.json"):
            raise ValueError("Versioned preparation fixes output paths inside the experiment; omit output path overrides.")
        if not args.experiment_root.is_dir():
            raise FileNotFoundError(f"Experiment root directory does not exist: {args.experiment_root}")
        sources = {
            **{name: args.data_dir / details["filename"] for name, details in UCI_SOURCES.items()},
            **{name: args.data_dir / details["filename"] for name, details in NHANES_SOURCES.items()},
        }
        versioned_run = VersionedRun(
            args.experiment_root, args.experiment_id, "public_benchmark_dataset_preparation",
            ["uci_liver", "uci_parkinsons", "uci_breast", "nhanes_anemia"],
            {f"source_{name}": path for name, path in sources.items()},
            {
                "prepared_csvs": [
                    f"processed/{name}.csv"
                    for name in ("uci_liver", "uci_parkinsons", "uci_breast", "nhanes_anemia")
                ],
                "source_manifest": "reports/public-disease-dataset-preparation.json",
            },
            metadata={
                "source_dataset_version": "Dataset-specific source revisions and citations recorded in output provenance manifest.",
                "target_definition": {
                    "uci_liver": "UCI Selector 1 => 1; Selector 2 => 0.",
                    "uci_parkinsons": "UCI status retained; subject_id parsed from recording name.",
                    "uci_breast": "WDBC diagnosis M => 1; B => 0.",
                    "nhanes_anemia": "Age/sex/pregnancy eligible adults; hemoglobin thresholds unchanged.",
                },
                "split_strategy": "Not applicable: dataset preparation.",
                "random_seed": "Not applicable: deterministic recoding and joins.",
                "model_family": "Not applicable: dataset preparation.",
                "selection_metric": "Not applicable: dataset preparation.",
                "calibration_configuration": "Not applicable: dataset preparation.",
                "classification_threshold": "Not applicable: dataset preparation.",
                "field_status": {
                    "source_dataset_version": "available_per_source",
                    "source_checksum": "available_per_source",
                    "prepared_input_checksum": "not_applicable",
                    "target_definition": "available",
                    "feature_schema": "available_in_output_manifest",
                    "excluded_features": "available_in_output_manifest",
                    "split_strategy": "not_applicable",
                    "split_fingerprints": "not_applicable",
                    "random_seed": "not_applicable",
                    "model_family": "not_applicable",
                    "hyperparameters": "not_applicable",
                    "selection_metric": "not_applicable",
                    "calibration_configuration": "not_applicable",
                    "classification_threshold": "not_applicable",
                },
                "unknown_reasons": {},
            },
            protected_input_directories=[args.data_dir],
        )
        output_dir = versioned_run.output_path("processed")
        manifest_path = versioned_run.output_path("reports/public-disease-dataset-preparation.json")
    else:
        output_dir = args.output_dir
        manifest_path = args.manifest
    try:
        result = prepare_public_disease_datasets(
            data_dir=args.data_dir,
            output_dir=output_dir,
            manifest_path=manifest_path,
        )
        if versioned_run is not None:
            versioned_run.verify_inputs_unchanged()
            versioned_run.update({
                "source_checksum": {name: details["sha256"] for name, details in result["sources"].items()},
                "prepared_input_checksum": None,
                "feature_schema": {name: details["columns"] for name, details in result["datasets"].items()},
                "excluded_features": {
                    name: details["target"] for name, details in result["datasets"].items()
                },
            })
            versioned_run.finalize("completed")
    except Exception as error:
        if versioned_run is not None:
            versioned_run.finalize("failed", error)
        raise
    print(json.dumps(result["datasets"], indent=2))


if __name__ == "__main__":
    main()