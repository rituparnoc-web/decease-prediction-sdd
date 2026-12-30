"""Typed descriptions of model input features used to build schema-driven forms.

Every entry records where its label, unit, or value meaning comes from so the
interface never presents an unverified mapping as fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FeatureKind = Literal["number", "choice"]

SOURCE_CDC_CODEBOOK = "cdc_brfss_2024_codebook"
SOURCE_PROCESSED_PAIR = "processed_file_pairing"
SOURCE_UCI = "uci_reference"
SOURCE_REPOSITORY = "repository_documentation"


@dataclass(frozen=True)
class FeatureOption:
    value: int
    label: str


@dataclass(frozen=True)
class FeatureGroup:
    id: str
    label: str
    description: str | None = None


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    description: str
    group: str
    kind: FeatureKind
    source: str
    unit: str | None = None
    options: tuple[FeatureOption, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    integer: bool = False
    enforce_bounds: bool = False
    value_note: str | None = None
    caution: str | None = None
    unit_source: str | None = None
    observed_stats: bool = False

    def option_values(self) -> tuple[int, ...]:
        return tuple(option.value for option in self.options)


def choices(*pairs: tuple[int, str]) -> tuple[FeatureOption, ...]:
    return tuple(FeatureOption(value=value, label=label) for value, label in pairs)
