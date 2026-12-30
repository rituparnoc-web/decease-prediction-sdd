"""Export recorded playground API responses as frontend test fixtures.

The fixtures are read-only snapshots of the live API: reference data for the six
serving tasks plus one sample prediction per task. They never contain
user-entered data and nothing in the repository's models or datasets is written.

    python scripts/export_playground_fixtures.py           # rewrite the fixtures
    python scripts/export_playground_fixtures.py --check   # exit 1 if they drifted
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "app" / "web" / "src" / "test" / "fixtures"


def _dump(payload: Any) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n"


def build_fixtures() -> dict[str, str]:
    """Return file name -> JSON text for every fixture, taken from the live API."""
    warnings.simplefilter("ignore", DeprecationWarning)
    from fastapi.testclient import TestClient

    from app.api.main import create_app

    client = TestClient(create_app(warm_up=False), base_url="http://localhost")

    def get(path: str) -> Any:
        response = client.get(path)
        response.raise_for_status()
        return response.json()

    fixtures: dict[str, str] = {
        "health.json": _dump(get("/api/health")),
    }
    tasks = get("/api/tasks")
    fixtures["tasks.json"] = _dump(tasks)

    for task in tasks["tasks"]:
        task_id = task["id"]
        schema = get(f"/api/tasks/{task_id}/schema")
        fixtures[f"schema-{task_id}.json"] = _dump(schema)
        fixtures[f"metadata-{task_id}.json"] = _dump(get(f"/api/tasks/{task_id}/metadata"))
        response = client.post(
            "/api/predict",
            json={"task_id": task_id, "features": schema["samples"][0]["features"]},
        )
        response.raise_for_status()
        fixtures[f"predict-{task_id}.json"] = _dump(response.json())
    return fixtures


def write_fixtures(out_dir: Path = DEFAULT_OUT) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = build_fixtures()
    for name, text in fixtures.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return sorted(fixtures)


def find_drift(out_dir: Path = DEFAULT_OUT) -> list[str]:
    """Names of fixtures that are missing, stale, or no longer produced by the API."""
    fixtures = build_fixtures()
    drift = [
        name
        for name, text in fixtures.items()
        if not (out_dir / name).is_file() or (out_dir / name).read_text(encoding="utf-8") != text
    ]
    existing = {path.name for path in out_dir.glob("*.json")} if out_dir.is_dir() else set()
    return sorted(set(drift) | (existing - set(fixtures)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify committed fixtures instead of writing them")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="fixture directory")
    args = parser.parse_args(argv)

    if args.check:
        drift = find_drift(args.out)
        if drift:
            print("Fixtures out of date: " + ", ".join(drift))
            return 1
        print("Fixtures match the live API.")
        return 0

    written = write_fixtures(args.out)
    print(f"Wrote {len(written)} fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
