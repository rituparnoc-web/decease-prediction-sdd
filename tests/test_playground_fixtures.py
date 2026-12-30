"""Keeps the frontend test fixtures aligned with the live playground API.

The fixtures under app/web/src/test/fixtures are recorded API responses. If the
backend contract or a serving artifact changes, regenerate them with
`python scripts/export_playground_fixtures.py`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_playground_fixtures.py"
FIXTURES = ROOT / "app" / "web" / "src" / "test" / "fixtures"


@pytest.fixture(scope="module")
def exporter():
    spec = importlib.util.spec_from_file_location("export_playground_fixtures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_fixtures_match_the_live_api(exporter) -> None:
    assert exporter.find_drift(FIXTURES) == []


def test_fixture_export_is_deterministic_and_read_only(exporter, tmp_path: Path) -> None:
    exporter.write_fixtures(tmp_path)
    assert exporter.find_drift(tmp_path) == []
    assert {path.name for path in tmp_path.glob("*.json")} == {path.name for path in FIXTURES.glob("*.json")}


def test_stale_fixtures_are_detected(exporter, tmp_path: Path) -> None:
    exporter.write_fixtures(tmp_path)
    health = tmp_path / "health.json"
    payload = json.loads(health.read_text(encoding="utf-8"))
    payload["api_version"] = "0"
    health.write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "extra.json").write_text("{}", encoding="utf-8")
    assert exporter.find_drift(tmp_path) == ["extra.json", "health.json"]


def test_fixtures_hold_only_reference_data_and_sample_outputs() -> None:
    for path in FIXTURES.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert "Traceback" not in text and "\\\\Users" not in text and "C:\\\\" not in text, path.name
