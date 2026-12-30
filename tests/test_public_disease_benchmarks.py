from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from src.features.public_disease_benchmarks import (
    NHANES_FEATURE_COLUMNS,
    UCI_SOURCES,
    prepare_nhanes_anemia,
    prepare_uci_liver,
    prepare_uci_parkinsons,
)


def _archive(path: Path, member: str, content: str) -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr(member, content)


def test_liver_preparation_preserves_duplicate_rows_and_maps_labels(tmp_path: Path) -> None:
    path = tmp_path / "liver.zip"
    row = "50,Male,1.0,0.2,100,20,30,7.0,3.0,0.75,1\n"
    _archive(
        path,
        UCI_SOURCES["uci_liver"]["member"],
        row + row + "60,Female,0.8,0.1,110,25,35,6.0,2.0,,2\n",
    )

    frame = prepare_uci_liver(path)

    assert frame["liver_disease"].tolist() == [1, 1, 0]
    assert frame.duplicated().sum() == 1
    assert pd.isna(frame.loc[2, "Albumin_and_Globulin_Ratio"])


def test_parkinsons_recording_suffix_is_removed_and_labels_must_agree(tmp_path: Path) -> None:
    path = tmp_path / "parkinsons.zip"
    member = UCI_SOURCES["uci_parkinsons"]["member"]
    _archive(path, member, "name,status,voice\nphon_R01_S01_1,1,1.0\nphon_R01_S01_2,1,2.0\n")

    frame = prepare_uci_parkinsons(path)

    assert frame["subject_id"].tolist() == ["phon_R01_S01", "phon_R01_S01"]
    assert "name" not in frame.columns

    _archive(path, member, "name,status,voice\nphon_R01_S01_1,1,1.0\nphon_R01_S01_2,0,2.0\n")
    with pytest.raises(ValueError, match="status is inconsistent"):
        prepare_uci_parkinsons(path)


def _nhanes_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    demographics = pd.DataFrame(
        {
            "SEQN": range(1, 9),
            "RIDAGEYR": [30, 30, 30, 30, 30, 50, 19, 30],
            "RIAGENDR": [1, 1, 2, 2, 2, 2, 1, 2],
            "RIDRETH3": [1] * 8,
            "RIDEXPRG": [None, None, 2, 2, 1, None, None, None],
        }
    )
    cbc = pd.DataFrame({column: [1.0] * 8 for column in NHANES_FEATURE_COLUMNS[3:]})
    cbc["SEQN"] = range(1, 9)
    cbc["LBXHGB"] = [12.9, 13.0, 11.9, 12.0, 10.0, 11.0, 10.0, 10.0]
    cbc["WTPH2YR"] = [2.0] * 8
    return demographics, cbc


def test_anemia_thresholds_eligibility_and_target_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo_path, cbc_path = tmp_path / "demo.xpt", tmp_path / "cbc.xpt"
    demo_path.touch()
    cbc_path.touch()
    demo, cbc = _nhanes_frames()
    monkeypatch.setattr(pd, "read_sas", lambda path, **_kwargs: demo if path == demo_path else cbc)

    frame = prepare_nhanes_anemia(demo_path, cbc_path)

    assert frame["anemia"].tolist() == [1, 0, 1, 0, 1]
    assert "LBXHGB" not in frame
    assert "SEQN" not in frame
    assert frame["_SURVEY_WEIGHT"].tolist() == [2.0] * 5


def test_anemia_missing_pregnancy_field_has_actionable_schema_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo_path, cbc_path = tmp_path / "demo.xpt", tmp_path / "cbc.xpt"
    demo_path.touch()
    cbc_path.touch()
    demo, cbc = _nhanes_frames()
    demo = demo.drop(columns="RIDEXPRG")
    monkeypatch.setattr(pd, "read_sas", lambda path, **_kwargs: demo if path == demo_path else cbc)

    with pytest.raises(ValueError, match="missing demographics=.*RIDEXPRG"):
        prepare_nhanes_anemia(demo_path, cbc_path)
