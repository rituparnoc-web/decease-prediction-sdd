# Legacy Dataset Provenance and Current Artifact Observations

Observed on 2026-12-30. This is a non-destructive manifest, not proof of
historical training inputs. `[VERIFIED]` means checked in accessible code,
configuration, or files; `[DOCUMENTED]` means reported by an external source;
`[UNRESOLVED]` means the evidence is insufficient.

## Source identity and access

Direct reads of all three files in `data/raw/` were blocked by the environment's
storage policy. Their contents, raw-file checksums, and row counts were not
reverified for this manifest. Do not treat checksums of prepared files as raw
source checksums or attempt to infer restricted file contents.

| Configured task and raw path | Publisher, exact name, release, URL, download date, license | Relevant independent source information |
|---|---|---|
| Diabetes: `data/raw/diabetes.csv` | **[UNRESOLVED]** Exact publisher, upstream copy, release, download date and usage terms are not established. The prior assessment describes a Pima-style benchmark, but that does not identify this particular CSV. Raw SHA-256 unavailable. | No authoritative, file-specific codebook or zero-sentinel policy was established. Do not infer this CSV's license or zero semantics from a similarly named dataset. |
| Heart: `data/raw/heart_disease_uci.csv` | **[UNRESOLVED]** Exact upstream copy, transformation history, release, download date and license are not established. Raw SHA-256 unavailable. | **[DOCUMENTED]** [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), DOI `10.24432/C52P4X`, describes four contributing databases and a `num` diagnosis field; UCI states CC BY 4.0 for its release. The precise relationship to the local CSV is unverified, so its terms cannot automatically be assigned to that CSV. |
| Kidney: `data/raw/ckd-dataset-v2.csv` | **[UNRESOLVED]** Exact publisher, upstream copy, additional feature definitions, release, download date and license are not established. Raw SHA-256 unavailable. | **[DOCUMENTED]** [UCI Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease), DOI `10.24432/C5G020`, describes a 24-feature CKD dataset and states CC BY 4.0 for its release. It does not establish the provenance or construction of this project's `stage`, `grf`, or `affected` fields. |

Obtain authorized access and the exact upstream archive, version, terms,
codebook, and transformation history before asserting identity, permissions,
or raw checksums. The previous state report is a historical assessment, not
evidence that blocked files were read in this phase.

## Configured features and targets

- **[VERIFIED]** Diabetes uses prepared target `Outcome` and eight inputs:
  `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`,
  `DiabetesPedigreeFunction`, and `Age`. Physiological measurements at zero
  merit source-specific review, but their missing/sentinel meaning is
  **[UNRESOLVED]**. Existing inference and training behavior is unchanged.
- **[VERIFIED]** Heart uses prepared `num` as five classes 0-4 and excludes
  `id`; the schema includes demographic, chest-pain, ECG, exercise, vessel,
  and thal-related variables plus a dataset/site field. The independent UCI
  description is informative but does not prove local label lineage.
- **[VERIFIED]** Kidney uses prepared `class`; serving labels map 0 to `ckd`
  and 1 to `notckd`. The saved schema excludes `affected` and retains 27
  features, including `stage`, `grf`, and clinical/laboratory-like fields.
  Their exact upstream definitions, measurement timing, and relationship to
  target creation are **[UNRESOLVED]**.

The notebook label-encodes non-null categorical columns before training; it
does not persist encoder mappings. Numeric-looking encoded values cannot be
assumed to be measurements on the original clinical scale.

**[DOCUMENTED]** The independent UCI CKD codebook defines `hemo` as hemoglobin,
`pcv` as packed cell volume, `sc` as serum creatinine, and `class` as
`ckd`/`notckd`. It does not define this project's added `stage`, `grf` or
`affected`; neither common field names nor these descriptions prove local
lineage or independence from the local target.

**[DOCUMENTED]** [NIDDK diabetes testing guidance](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)
describes clinical blood-glucose tests but is not a codebook for the local
CSV. No authoritative local units, valid ranges or zero-sentinel conventions
were recovered. Existing inference ranges are warning thresholds, not verified
measurement validity ranges. Once the source codebook is obtained, a separate
versioned sensitivity experiment may compare unchanged inputs against only
source-confirmed missing-value recodes, fitting imputation on training folds.
Such recoding could change model input semantics and requires a separately
trained artifact; it has not been performed or approved here.

## Current prepared inputs and selected serving artifacts

**[VERIFIED]** SHA-256 values below are current accessible file observations,
not recorded historical training hashes. A current checksum alone does not
prove which input or source produced a saved model.

| Task | Prepared input SHA-256 | Selected serving artifact SHA-256 |
|---|---|---|
| diabetes | `123ce738f394095a201da0f65c5e174cdcb19cdf5ec1535aee65e2b0e1e2aae2` | `8ce821300ee15771505270563340dd7b5029a870a05509cf97bbbbfde7b79d04` |
| heart | `a1f2f412ab274a5e3ce2bc534a980ecf250a613efdb0c3b7e383a83e80cf3e7e` | `b23eebb5435909e9ed3a5f56efb9cba8c9a05fe7aeebd1345c74d5fde9d58d13` |
| kidney | `181f8471eeafd0998ba38737b02acfde3740d3f05dadf8de394bc305e7cdd922` | `ea5cc55822d7a37021f489cd400ea27f226b0bcacb24416faa223e0977daeafc` |

Prepared paths and target columns are in `src/training/config.py`; selected
legacy artifacts are `models/<task>/logistic_pipeline.joblib`. Existing legacy
`train_config.json` files do not contain input hashes or split fingerprints,
so the historical relationship to these current files is **[UNRESOLVED]**.
See `docs/reports/PHASE-1-IMPLEMENTATION-REPORT.md` for BRFSS/public metadata,
environment findings, and verification.
