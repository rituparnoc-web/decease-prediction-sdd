# Research Inference Playground: Implementation Report

Application: **Disease Classification Research Playground**. Research and educational use only. Not a clinical diagnosis, not clinical decision support, and not clinically validated.

Evidence labels: **[VERIFIED]** observed by running a command or inspecting the rendered application in this work; **[DOCUMENTED]** stated by repository documentation or source I read but did not re-derive; **[INFERRED]** reasoned from verified facts; **[UNRESOLVED]** not established.

## 1. Executive Summary

- [VERIFIED] A local web application now demonstrates the six existing serving models through interactive inference: legacy diabetes, heart and kidney, and BRFSS 2024 diabetes, heart disease/heart attack and kidney disease.
- [VERIFIED] It is a thin FastAPI layer (`app/api`) over a service layer (`app/services`) that calls `run_prediction` from `src/inference/predict.py`, plus a React/TypeScript interface (`app/web`). Preprocessing, class mapping, probability calculation and the BRFSS threshold rule are not reimplemented.
- [VERIFIED] Ten sample inputs across the six tasks produced the same class and bit-identical probabilities through the live API and the real command-line interface (section 14).
- [VERIFIED] No model, dataset, schema, configuration, threshold, report or evaluation code was changed. A pre-implementation hash snapshot of 229 protected files shows `changed=[]`, `removed=[]` after the work; the six serving-model hashes are identical (section 16).
- [VERIFIED] Final results: full Python suite 279 passed and 1 skipped (baseline 124 passed and 1 skipped plus 155 new tests); frontend 138 tests passed in 10 files (97 in 8 files before the color theme addition in section 21); TypeScript typecheck clean; production build succeeds.
- [VERIFIED] The final full-suite run found one real routing defect (a wrong method on an API route returned 404 instead of 405 once the frontend was built). It was fixed and covered by a test (section 14).
- A System/Light/Dark color theme switch was added after the original delivery (section 21). It changes presentation only.
- Nothing was committed or pushed during implementation. The playground was committed later at the user's request; the theme switch (section 21) was uncommitted when it was verified.

## 2. Architecture

```
Browser (React SPA, hash routes)
   |  JSON over same origin
FastAPI app (app/api/main.py)  - localhost only, Host allow-list, no CORS, size limit, security headers
   |
PlaygroundService (app/services/playground.py)
   |-- tasks.py / artifacts.py        task registry, artifact availability and hashes
   |-- legacy_features.py, brfss_features.py, feature_specs.py   verified feature metadata
   |-- validation.py                  request-level checks before inference
   |-- presenters.py                  schema, metadata, result presentation
   v
src/inference/predict.py::run_prediction   (unchanged; loads saved pipelines, schemas, thresholds)
   v
models/<dataset>/...   (read only)
```

- [VERIFIED] The same process serves the built interface from `app/web/dist` when it exists; otherwise `/` returns a "web interface not built" page. A static mount subclass (`_WebMount`) deliberately declines `/api` paths so the API keeps its own 404 and 405 semantics.
- [VERIFIED] No database, authentication, cloud service or persistence. Nothing submitted is written or logged (error logs record only the task id prefix and the exception type).
- [DOCUMENTED] The static report pages in `app/ui/` are unchanged.

## 3. Technology Stack

| Layer | Choice |
| --- | --- |
| Backend | FastAPI 0.170.5, Starlette 1.11.2, Pydantic 2.14.4, uvicorn 0.58.0 (`requirements-app.txt`, layered on `requirements-serving.txt`) |
| Inference | Existing `src/inference/predict.py`, joblib pipelines (unchanged) |
| Frontend | React 19, TypeScript 5.9, Vite 7, plain CSS with design tokens |
| Fonts | `@fontsource-variable/inter`, `@fontsource-variable/source-serif-4` (self-hosted, no CDN) |
| Tests | pytest, FastAPI TestClient (httpx); Vitest 4, Testing Library, jest-dom, axe-core, jsdom |
| Runtime | Python 3.14.3 (`.venv`), Node 20.19.3 / npm 10.8.2 [VERIFIED in this environment] |

- [VERIFIED] The frontend has two runtime dependencies beyond React (the two font packages). No UI kit, router, state library or chart library.
- [UNRESOLVED] `requirements-app.txt` pins the packages observed in the tested environment. A clean-environment installation from that file was not performed.

## 4. UI Design Decisions

- **Direction.** A restrained academic style: deep navy header and hero, soft off-white page background, white cards, muted teal as the single action accent, and a subtle blue for informational elements. Source Serif 4 for headings, Inter for interface text, system monospace for feature names and codes.
- **Tokens.** All colors, spacing, radii and shadows are CSS custom properties in `app/web/src/styles/tokens.css`; stylesheets are split by concern (`base`, `layout`, `components`, `forms`, `pages`, `results`). Components use semantic tokens (for example `--surface`, `--text`, `--accent-text`) so a theme is one block of overrides.
- **Color themes.** Light (the original appearance), Dark and System, chosen with a header switch. Details, contrast values and verification are in section 21.
- **Structure.** Four pages with a sticky top navigation: Overview, Research Inference, Model Information, About the Research. The inference page is a guided sequence (choose a task, provide inputs, read the model output); at 1100 px and wider the form and a sticky result panel sit side by side, and below that they stack.
- **Restraint.** Animation is limited to short opacity and transform transitions. Probabilities use plain horizontal bars with numeric labels, with no risk gauges, red/green coding or alarming iconography.
- **Language.** Result copy uses "Model classification", "Estimated class probability", "Research model output" and "Not a clinical diagnosis". No label is presented as "healthy" or "diseased", and probabilities are never called clinical risk (checked by a backend test and frontend tests).
- **Hardcoding.** Task names, feature lists, categories, samples, thresholds, metrics and limitations come from the API. The interface hardcodes only presentation copy (page text, About content).
- [VERIFIED] Palette contrast values are in section 11.

## 5. Supported Tasks

| Task id | Family | Task | Features | Serving artifact |
| --- | --- | --- | --- | --- |
| `legacy-diabetes` | Legacy | Diabetes | 8 | `models/diabetes/logistic_pipeline.joblib` |
| `legacy-heart` | Legacy | Heart disease (5 classes) | 14 | `models/heart/logistic_pipeline.joblib` |
| `legacy-kidney` | Legacy | Chronic kidney disease | 27 | `models/kidney/logistic_pipeline.joblib` |
| `brfss-diabetes` | BRFSS 2024 | Self-reported diabetes | 15 | `models/brfss_diabetes/selected_pipeline.joblib` |
| `brfss-heart` | BRFSS 2024 | Self-reported heart disease or heart attack | 15 | `models/brfss_heart/selected_pipeline.joblib` |
| `brfss-kidney` | BRFSS 2024 | Self-reported kidney disease | 15 | `models/brfss_kidney/selected_pipeline.joblib` |

- [VERIFIED] The selected task determines the form fields, validation, artifact, labels, probability behavior, threshold behavior and warnings. Tasks are grouped by family and chosen with a keyboard-operable radio-card picker; the interface does not merge schemas or imply a shared population.
- [VERIFIED] BRFSS serving model: sigmoid-calibrated, access-augmented HistGradientBoosting with the validation-selected threshold. Legacy: baseline logistic regression with `pipeline.predict`.
- [VERIFIED] Public benchmark candidates and comparison leaders are not served (backend test `test_public_benchmark_tasks_are_not_served`; the registry contains exactly these six tasks).
- [VERIFIED] The legacy kidney schema excludes the `affected` target proxy, as in the existing safeguards.

## 6. Backend API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Status (`ok` or `degraded`) and per-task artifact availability |
| `GET /api/tasks` | The six tasks grouped by family |
| `GET /api/tasks/{task_id}/schema` | Ordered features with types, categories, descriptions, units where verified, and sample inputs |
| `GET /api/tasks/{task_id}/metadata` | Dataset, target definition, model, threshold policy, saved evaluation metrics with split and row count, limitations |
| `POST /api/predict` | `{"task_id", "features"}` returns class, probabilities, threshold, warnings, disclaimer, model and schema identifiers |

Error body, [VERIFIED] on the live server:

```json
{"error": {"code": "validation_error", "message": "The request is not valid. Review the highlighted fields.", "fields": [{"field": "_AGEG5YR", "code": "invalid_type", "message": "Enter a number, or leave this value blank."}]}}
```

| Situation | Status | Code |
| --- | --- | --- |
| Unknown task | 404 | `unknown_task` |
| Invalid or missing input | 422 | `validation_error` |
| Missing artifact / schema mismatch | 503 | `missing_artifact` / `schema_mismatch` |
| Body too large / no length | 413 / 411 | `payload_too_large` / `length_required` |
| Unknown route / wrong method | 404 / 405 | `not_found` / `method_not_allowed` |
| Unexpected failure | 500 | `internal_error` |
| Unlisted `Host` header | 400 | plain "Invalid host header" |

- [VERIFIED] Responses never contain filesystem paths or tracebacks (a regex check runs over every error response in the backend tests). Model identity is the artifact file name plus SHA-256, not a path.
- [VERIFIED] Defaults: binds `127.0.0.1`, Host allow-list `localhost` and `127.0.0.1`, no CORS middleware (a cross-origin preflight returned 405 with no `Access-Control-Allow-Origin`), 16 KiB body limit, `Cache-Control: no-store` on API responses, `nosniff` and `no-referrer`, and a Content-Security-Policy on served pages.
- [VERIFIED] `python -m app.api` warns when started on a non-loopback host.
- [DOCUMENTED] The CSP keeps `style-src 'unsafe-inline'` because React sets inline styles; scripts are restricted to `'self'`.

## 7. Schema-Driven Forms

- [VERIFIED] Forms render from `GET /api/tasks/{id}/schema` in the saved feature order. A frontend test asserts the submitted object follows schema order; a mutation test (reversing the order in `toRequestFeatures`) made 2 tests fail, and the change was reverted.
- [VERIFIED] Field controls: bounded numeric inputs, selects for categories (with the encoded value shown next to each option), grouped sections, short descriptions, units only where sourced, and inline error messages tied to the field with `aria-describedby`.
- [DOCUMENTED] BRFSS labels and value codes follow the CDC 2024 BRFSS codebook. The models consume the project's prepared values, so only codes retained by preparation are offered. "Don't know" and "refused" codes become a blank input, and raw BRFSS codes are not silently transformed.
- [DOCUMENTED] Legacy categorical mappings are not persisted by the preprocessing notebook. They were recovered by pairing each `*_token_standardized.csv` with its `*_encoded.csv` row by row (one-to-one for every feature) and describe only the codes the models were trained on. Legacy diabetes has no file-specific codebook, so units and ranges are flagged as unverified, and the zero-value semantics remain unresolved as already documented in the repository.
- [VERIFIED] Missing values follow the existing inference rules (blank is allowed and reported as an informational warning). Out-of-range legacy values warn but are accepted; out-of-range BRFSS prepared values and non-numeric or non-finite values are rejected; unknown features and missing keys are reported by name.
- [VERIFIED] "Load sample input" and "Reset" are available. Samples come from the repository's inference samples (legacy) or are labelled synthetic (BRFSS: `synthetic-a` and `synthetic-b`). Samples fill the form and still pass through validation.

## 8. Prediction Results

The result panel shows, in order:

1. Task information (task, family, model family).
2. The model classification with the human-readable label and the encoded class id, plus plain-language wording.
3. Estimated class probabilities as bars with numbers; for BRFSS tasks the validation-selected threshold, the class-1 probability, and whether the threshold was met, with an explanation that class 1 can be predicted below probability 0.5.
4. Warnings (input notes, model limitation) and the research disclaimer: "Research model output for demonstration only. Not a clinical diagnosis and not clinical decision support."
5. Model metadata: artifact name and hash, schema hash, feature count, and the evaluation context (split, row count, metrics, decision rule).

- [VERIFIED] BRFSS rule reproduced on every sample: class 1 if and only if `P(class 1) >= decision_thresholds.selected.threshold`. Thresholds: diabetes 0.23353865235848908, heart 0.19664839566370437, kidney 0.11527058866416934. Example: BRFSS heart `synthetic-b` has `P1 = 0.425020`, below 0.5 but above 0.196648, so class 1 is predicted.
- [VERIFIED] Legacy heart (five classes) shows all five probabilities and the existing baseline-model warning exactly once.
- [VERIFIED] Result state is not shown as current when inputs change after a run: a stale banner appears (frontend test).

## 9. Model Metadata

- [VERIFIED] The Model Information page is built from the metadata endpoint: dataset and target definition, serving-model identity and hash, decision rule and threshold policy, calibration, training provenance, historical evaluation, bootstrap and subgroup results, the input feature schema, and known limitations.
- [VERIFIED] Metrics are read from the saved `metrics.json` and `train_config.json` artifacts and always labelled with their split and row count. Test-split rows: legacy diabetes 116, heart 138, kidney 30; BRFSS diabetes 66,291, heart 67,870, kidney 68,354.
- [VERIFIED] Alternate decision rules in the training outputs are shown in a collapsed section and labelled "not served". Nothing was invented, and there is no cross-task ranking or leaderboard.
- [DOCUMENTED] Existing comparison reports contain test metrics for multiple candidates. They are not shown as selection evidence, and no candidate is exposed for inference.

## 10. Research Limitations

The About page and each task's metadata state the limits that AGENTS.md requires:

- BRFSS targets are **self-reported prior diagnoses**, not future disease onset. Healthcare access and checkup variables can act as proxies for prior diagnosis. Current BRFSS training is unweighted.
- Legacy datasets are **dataset-specific benchmark classifications** whose source identity and licensing remain unresolved in the repository documentation.
- **CKD** historical perfect performance remains insufficient evidence of clinical reliability.
- **Legacy heart** is a five-class task with limited minority-class support and modest macro F1.
- **Public benchmark candidates** are candidate-only and are not serving models.
- Probabilities are model scores, not clinical risk; BRFSS 2023 results for the frozen 2024 models are historical cross-year transportability, not prospective validation.
- The interface does not collect, store or transmit submitted records beyond the local request.

[VERIFIED] A backend test checks the kidney and heart limitation statements, and a frontend test checks that the About page renders them.

## 11. Accessibility

- [VERIFIED] Semantic landmarks (header, nav, main, footer), a skip link, one `h1` per page, labelled form controls, `aria-describedby` for hints and errors, `role="alert"` or `role="status"` for state messages, and focus moved to results and errors after actions.
- [VERIFIED] Keyboard: navigation, task selection, form completion, sample loading and submission are operable by keyboard (frontend keyboard tests). Visible focus ring (`#1f5fbf`, `#8fd3ff` on dark) was inspected in the browser.
- [VERIFIED] Results are never communicated by color alone (labels, numbers and text accompany every bar and badge).
- [VERIFIED] `prefers-reduced-motion`: transition duration measured at 1e-06 s with the preference on versus 0.18 s off.
- [VERIFIED] axe-core runs (with `color-contrast` disabled because jsdom has no layout) on every view and state: no violations. `src/test/axe-sanity.test.tsx` proves the helper does detect violations (missing image alt, unlabeled input).
- [VERIFIED] Scrollable tables and matrices are focusable regions with accessible names.
- [VERIFIED] Contrast was computed by script because axe cannot measure it in jsdom:

| Pair | Ratio |
| --- | --- |
| Body text on white / page background | 15.21 / 14.03 |
| Muted text on white / background | 7.58 / 6.99 |
| Subtle text on white / background / slate-100 | 5.51 / 5.08 / 4.90 |
| Teal-700 on white / background | 5.47 / 5.05 |
| White on teal-700 (primary button) | 5.47 |
| White on navy-900 | 17.23 |
| Teal-800 on teal-50 | 6.89 |
| Blue-800 on blue-100 | 7.18 |
| Amber-800 on amber-50 | 7.42 |
| Red-800 on red-50 / red-100 | 7.51 / 6.22 |
| Info alert / caveat text | 10.85 / 10.11 |
| Hero body / muted / title / eyebrow | 8.10 / 6.15 / 5.63 / 7.16 |
| Top bar / footer / footer accent | 13.6 / 11.72 / 11.82 |

All text pairs are at least 4.5:1. Non-text: focus ring on white 6.09 and on dark 11.37; alert icons 5.09, 6.57 and 6.84; form-control border 3.85 (at least 3:1); radio ring 5.51. The amber alert border (2.27) and card borders are decorative only. A first control border (slate-300) measured 1.48:1 and was darkened to `#748399`.

## 12. Responsive Design

- [VERIFIED] Inspected in Chromium at desktop, tablet and 390 px mobile widths, with no horizontal page overflow at 390 px after the fixes below.
- [VERIFIED] Mobile fixes made after inspection: two-column pill navigation at 820 px and below; a styled sample selector; the task-picker details collapsed by default on mobile; scroll regions for the confusion matrix, subgroup tables and schema table (focusable and labelled); a visible caption on each confusion matrix block; reduced matrix padding at 520 px and below; and the darker control border above.
- [VERIFIED] Desktop is the primary layout: a two-column inference workspace (form and sticky result panel) at 1100 px and wider, collapsing to a single column on narrower screens.

## 13. Tests Added

| File | Tests | Covers |
| --- | --- | --- |
| `tests/test_playground_catalog.py` | 69 | Feature catalogs vs saved schemas and feature order, sample files vs CLI samples, label maps, category semantics |
| `tests/test_playground_api.py` | 82 | Endpoints, schemas, metadata, recorded predictions, CLI parity (in-process and subprocess), BRFSS thresholds, validation and error paths, missing artifact, host and CORS policy, body limits, OpenAPI surface, static serving |
| `tests/test_playground_fixtures.py` | 4 | Frontend fixtures match the live API (drift check) |
| `app/web/src/lib/lib.test.ts` | 12 | Routing, formatting, form model, request feature order |
| `app/web/src/api/client.test.ts` | 12 | Endpoints, caching, error mapping, timeout, network failure, abort, malformed responses |
| `app/web/src/App.test.tsx` | 12 | Dashboard, navigation, skip link, loading, unreachable and 500 states, About |
| `app/web/src/InferencePage.test.tsx` | 30 | Task selection, dynamic forms for all six tasks, samples and reset, validation, submission, loading, stale result, 422, 503, network, 500 |
| `app/web/src/pages/ModelInformationPage.test.tsx` | 12 | Model information rendering and limits |
| `app/web/src/components/ProbabilityBars.test.tsx` | 5 | Probability bars |
| `app/web/src/a11y.test.tsx` | 14 | axe on all views and states (including the dark theme), keyboard behavior |
| `app/web/src/test/axe-sanity.test.tsx` | 1 | The axe helper detects violations |
| `app/web/src/lib/theme.test.ts` | 29 | Theme parsing and resolution, storage (including blocked storage), system query, applying the theme, and that `public/theme-init.js` agrees with the library for every stored and system combination |
| `app/web/src/components/ThemeSwitch.test.tsx` | 11 | Switch semantics, persistence, System clearing the stored value, live OS follow, arrow-key operation, blocked storage, cross-tab sync, header placement |

Backend tests use the saved serving models read-only (no retraining) and temporary directories for error cases such as missing artifacts. Frontend tests use JSON fixtures exported from the live API by `scripts/export_playground_fixtures.py` (20 files; `--check` detects drift) and a mocked `fetch`.

## 14. Verification Results

All commands were run from the repository root unless stated.

| Check | Command | Result |
| --- | --- | --- |
| Baseline suite (before changes) | `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning` | 124 passed, 1 skipped |
| Backend (new) | `.\.venv\Scripts\python.exe -m pytest tests\test_playground_api.py tests\test_playground_catalog.py tests\test_playground_fixtures.py -q -p no:cacheprovider -W ignore::DeprecationWarning` | 155 passed |
| Full suite (final) | same as baseline | **279 passed, 1 skipped**, 1 third-party deprecation warning (re-run unchanged after the theme work, section 21) |
| Frontend tests | `npm test` in `app\web` | 10 files, 138 tests passed (97 in 8 files before section 21) |
| Typecheck | `npm run typecheck` in `app\web` | exit 0 |
| Production build | `npm run build` in `app\web` | built; `index-*.js` 284.37 kB (86.74 kB gzip), `index-*.css` 43.90 kB (9.36 kB gzip); exit 0 |
| Fixture drift | `.\.venv\Scripts\python.exe scripts\export_playground_fixtures.py --check` | "Fixtures match the live API." |
| Startup script | `.\scripts\start-playground.ps1 -Port 8011` | started; `/api/health` returned `ok` with six tasks available; `GET /` returned 200 |

**A defect found by the final run.** The first full-suite run failed `test_unknown_routes_and_methods_return_structured_errors`: `GET /api/predict` returned 404 instead of 405. Cause: with `app/web/dist` present, a plain static mount at `/` fully matched API paths and outranked the method-mismatch partial match. The fix is the `_WebMount` subclass in `app/api/main.py`, which declines `/api` paths. The API tests no longer depend on a local build (the shared client fixture uses an empty static directory), and a new assertion covers the built-frontend case. Against the real `dist`, `GET /api/predict` and `DELETE /api/predict` return 405, `GET /api/nope` returns 404, `GET /` returns 200; a plain mount returned 404 for `GET /api/predict`.

**CLI parity (live server vs real CLI, identical features).** An inline script requested the schema's samples from `http://127.0.0.1:8000`, posted each to `/api/predict`, ran `python -m src.inference.predict --dataset <name> --input-file <temp file>` on the same features, and compared class and probability dictionaries:

```
legacy-diabetes sample#0 repository         api_class=1 cli_class=1 class_match=True probs_identical=True
legacy-heart    sample#0 repository         api_class=4 cli_class=4 class_match=True probs_identical=True
legacy-heart    sample#1 repository-batch-2 api_class=0 cli_class=0 class_match=True probs_identical=True
legacy-kidney   sample#0 repository         api_class=0 cli_class=0 class_match=True probs_identical=True
brfss-diabetes  sample#0 synthetic-a        api_class=0 cli_class=0 class_match=True probs_identical=True thr=0.233539 P1=0.034310 rule_ok=True
brfss-diabetes  sample#1 synthetic-b        api_class=1 cli_class=1 class_match=True probs_identical=True thr=0.233539 P1=0.573539 rule_ok=True
brfss-heart     sample#0 synthetic-a        api_class=0 cli_class=0 class_match=True probs_identical=True thr=0.196648 P1=0.009161 rule_ok=True
brfss-heart     sample#1 synthetic-b        api_class=1 cli_class=1 class_match=True probs_identical=True thr=0.196648 P1=0.425020 rule_ok=True
brfss-kidney    sample#0 synthetic-a        api_class=0 cli_class=0 class_match=True probs_identical=True thr=0.115271 P1=0.010963 rule_ok=True
brfss-kidney    sample#1 synthetic-b        api_class=1 cli_class=1 class_match=True probs_identical=True thr=0.115271 P1=0.174683 rule_ok=True
ALL PARITY CHECKS PASSED
```

**Live error and policy checks** (`http.client` against `127.0.0.1:8000`): invalid value gave 422 `validation_error` with the field name; unknown task gave 404 `unknown_task`; malformed JSON gave 422; a foreign `Host` header gave 400 "Invalid host header"; a cross-origin preflight gave 405 without `Access-Control-Allow-Origin`; a 70,000-character `task_id` gave 413 `payload_too_large`; headers `x-content-type-options: nosniff`, `referrer-policy: no-referrer`, `cache-control: no-store` (API) and a CSP on `/`.

- [UNRESOLVED] No Python linter or type checker was run on the new Python files beyond the test suite and runtime imports.
- [UNRESOLVED] A first BRFSS prediction after startup takes about 2.3 s (the inference function reloads the saved pipeline on each call; startup pre-warms only the reference data). The interface shows a loading state with a 60 s client timeout. Latency was observed, not benchmarked.

## 15. Visual QA

Method: the application was run locally (Vite development server during design, then the built interface served by the API), and pages were inspected and screenshotted in a Chromium-based browser using Playwright tooling.

- [VERIFIED] Inspected: Overview dashboard; task selection (including the collapsed picker on mobile); the input form for several tasks; a prediction result for BRFSS and legacy tasks; error states (422 field errors, 503 missing artifact, backend unavailable with the retry action, unexpected 500); Model Information; About; and the 390 px mobile layout.
- [VERIFIED] Evaluated: hierarchy, spacing, alignment, typography, contrast, component consistency, readability, overflow, clipping and interaction clarity. Defects found and fixed are listed in section 12 (mobile) and section 11 (control border contrast). The affected views were re-inspected after the fixes.
- [VERIFIED] Reduced-motion and visible focus were checked in the browser.
- Limitations stated honestly:
  - Error states were produced by intercepting requests in the browser (abort and 503/500 responses), not by stopping or breaking the real server or artifacts. Server-side missing-artifact behavior is covered by backend tests.
  - Screenshots returned by the tool were downscaled, and some were stale after viewport changes and were retaken.
  - Only Chromium was used, with no physical devices and no other browsers.
  - Screenshots are not stored in the repository.
  - jsdom-based axe cannot assess color contrast or visual overflow, so those were assessed through the browser and the computed contrast table.

## 16. Protected Artifact Integrity

[VERIFIED] A SHA-256 snapshot of the protected paths (`data/external`, `data/processed`, `models`, `reports`, `notebooks`, `docs`, `src`, `tests`, root requirement files, `AGENTS.md`, `SPEC.md`, `HISTORY.md`, `app/ui`) was taken before implementation (229 files) and compared after the backend and frontend work and before the documentation edits: `changed=[]`, `removed=[]`, and `added` only the three new `tests/test_playground_*.py` files. The documentation edits listed in section 17 were made afterwards and are intentional. No other protected file was edited.

Serving models, hashed from disk, equal to the baseline snapshot, and equal to the hash the API reports for each model:

| Task | SHA-256 |
| --- | --- |
| legacy-diabetes | `8ce821300ee15771505270563340dd7b5029a870a05509cf97bbbbfde7b79d04` |
| legacy-heart | `b23eebb5435909e9ed3a5f56efb9cba8c9a05fe7aeebd1345c74d5fde9d58d13` |
| legacy-kidney | `ea5cc55822d7a37021f489cd400ea27f226b0bcacb24416faa223e0977daeafc` |
| brfss-diabetes | `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375` |
| brfss-heart | `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046` |
| brfss-kidney | `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf` |

No model was retrained or promoted, no candidate is served, and no threshold or schema was changed. Nothing was committed or pushed during the original implementation; the playground was committed later at the user's request as `6849423`. The color-theme work (section 21) re-checked these hashes and was uncommitted when it was verified.

## 17. Files Modified

Modified (documentation and ignore rules only):

- `.gitignore`: adds `node_modules/` (`dist/` was already ignored).
- `README.md`: structure entries and a "Research Inference Playground" section with startup instructions.
- `SPEC.md`: new section 17 describing the playground.
- `docs/inference/INFERENCE-SUMMARY.md`: new "Local Research Playground API" section.
- `HISTORY.md`: new dated milestone entry. Earlier entries and checklists are unchanged.
- `AGENTS.md`: one repository-layout bullet corrected, because it stated that no prediction API existed. Adding the `app/services`, `app/api` and `app/web` entry is the only change; the guidance itself is unchanged. Review this edit if governance files need separate approval.

Created:

- `app/__init__.py`
- `app/services/` (`artifacts.py`, `brfss_features.py`, `errors.py`, `feature_specs.py`, `legacy_features.py`, `playground.py`, `presenters.py`, `tasks.py`, `validation.py`, `__init__.py`)
- `app/api/` (`main.py`, `schemas.py`, `__main__.py`, `__init__.py`)
- `app/web/` (`index.html`, `package.json`, `package-lock.json`, `tsconfig.json`, `vite.config.ts`, `public/favicon.svg`, and `src/` with pages, components, lib, api client, styles and tests, plus 20 JSON fixtures in `src/test/fixtures/`)
- `scripts/start-playground.ps1`, `scripts/export_playground_fixtures.py`
- `requirements-app.txt`
- `tests/test_playground_api.py`, `tests/test_playground_catalog.py`, `tests/test_playground_fixtures.py`
- `docs/reports/RESEARCH-INFERENCE-UI-IMPLEMENTATION-REPORT.md` (this file)

Generated and ignored by Git: `app/web/node_modules/`, `app/web/dist/`.

Files for the later color-theme switch are listed in section 21.

## 18. Known Limitations

- Research demonstration only: not clinically validated, not clinical decision support, and not a deployment. Hosting, access control, retention, monitoring and versioning remain separate approval gates (see the Priority 3 items in `HISTORY.md`).
- Each request reloads the saved pipeline through the existing inference function, so latency per prediction is higher than a long-lived model server would give. Fixing this would require changing `src/inference/predict.py`, which was out of scope.
- The service imports the private helper `_load_reference_frame` from `src/inference/predict.py` to pre-warm reference data. A rename there would break the import; the existing tests would catch it.
- Legacy categorical code labels were recovered from the processed file pairs, and legacy diabetes units and zero-value semantics are unverified. The interface states this rather than inventing mappings.
- Only the six serving tasks are available. Public benchmark candidates (liver, Parkinson's, breast, anemia) are intentionally not served.
- Single-record inference only; batch and CSV remain CLI features.
- The CSP permits inline styles. The start script is PowerShell (Windows); the manual commands work elsewhere but other platforms were not tested.
- A first-time build needs Node.js 20.19 or newer and network access for `npm ci`. `dist/` is ignored by Git, so a fresh clone must build once; the start script does this automatically.
- [UNRESOLVED] Clean-environment installation of `requirements-app.txt`, other browsers, physical devices, and screen-reader testing were not performed.
- The comparison between a threshold decision and `P(class 1) >= threshold` is shown for BRFSS only; legacy tasks use the saved pipeline's `predict`.

## 19. Local Startup Instructions

Prerequisites: the project virtual environment (`.venv`, Python 3.14.x as tested) with the serving dependencies and `requirements-app.txt` installed, and Node.js 20.19 or newer for the one-time interface build.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\scripts\start-playground.ps1 -OpenBrowser
```

The script builds `app\web\dist` if it is missing (`npm ci` then `npm run build`), starts `python -m app.api`, waits for `/api/health`, and opens `http://127.0.0.1:8000/`. Options: `-Port 8000`, `-Rebuild`, `-OpenBrowser`. Stop with Ctrl+C.

Manual alternative:

```powershell
Set-Location app\web
npm ci
npm run build
Set-Location ..\..
.\.venv\Scripts\python.exe -m app.api --port 8000
```

Development: run the API as above and `npm run dev` in `app\web` (port 5173, proxies `/api` to port 8000). Checks: `npm test`, `npm run typecheck`, `npm run build`, and `.\.venv\Scripts\python.exe -m pytest -q`.

## 20. Demonstration Walkthrough (about 4 minutes)

Start the application before the audience arrives; no terminal is needed afterwards.

1. **Overview (30 s).** Open `http://127.0.0.1:8000/`. Point out the title, the research framing, the six tasks grouped as Legacy and BRFSS 2024, and the limitations block. State that this is not a clinical tool.
2. **Choose a task (20 s).** Open Research Inference and select BRFSS Diabetes. Note the target definition: self-reported prior diagnosis, not future onset.
3. **Load a sample (20 s).** Click "Load sample input" (labelled synthetic). Show that the form is generated from the saved 15-feature schema, with sourced descriptions and coded options.
4. **Run inference (30 s).** Submit. Read the model classification, the estimated class probabilities, and the validation-selected threshold (0.2335) against the class-1 probability (0.0343).
5. **Explain the threshold (45 s).** Load the second sample, which gives class 1 at 0.5735. Then show BRFSS Heart's second sample: class 1 is predicted at 0.4250 because the threshold is 0.1966, below 0.5. Explain that thresholds were selected on validation data.
6. **Legacy contrast (30 s).** Switch to Legacy Heart. Show five classes, no threshold, and the baseline-model warning.
7. **Model Information (45 s).** Show the dataset and target, model family, threshold policy, evaluation split with row counts, calibration, and limitations. Note there is no cross-task ranking.
8. **About the Research (30 s).** Close with the limitations: self-reported diagnoses, CKD's perfect historical scores, minority-class support in heart, and candidate-only public benchmarks.

## 21. Color Theme Switcher (addendum)

Added after the original delivery, at the user's request ("Add a theme switcher for a dark themed UI"). It changes presentation only: no model, schema, threshold, dataset, API route or research artifact was touched.

### 21.1 Design

- **Tokens.** Light values stay in `:root`; dark values are overrides in `:root[data-theme="dark"]` in `app/web/src/styles/tokens.css`. All six stylesheets were migrated from palette values to semantic tokens, so the light theme renders as before.
- **Switch.** A header control with three options, System, Light and Dark, built from native radio inputs inside a `fieldset` with a legend. System is the default and follows the operating system `prefers-color-scheme` setting live.
- **No flash.** `app/web/public/theme-init.js` sets `data-theme` before first paint. It is a same-origin file because the Content-Security-Policy is `script-src 'self'` and forbids inline scripts. A test checks that it resolves every stored/system combination the same way as `src/lib/theme.ts`.
- **Persistence.** Only an explicit Light or Dark is stored, in `localStorage["playground.theme"]`. Choosing System removes the key. If storage is blocked, the choice still applies for that page view. Other open tabs follow through the `storage` event.
- **Privacy wording.** Because a theme preference is now kept in the browser, the banner and the no-script notice were reworded from "nothing is stored" to "entered values are not stored". Entered health-related values are still never stored or persisted.
- **Scope of the theme.** The hero, top bar and footer stay navy in both themes by design. There is no transition on theme change.

### 21.2 Dark-theme contrast

[VERIFIED] Ratios computed in Chromium from the live CSS variables (WCAG 2.x relative luminance):

| Pair | Ratio |
| --- | --- |
| Body text on surface / on page background | 14.19 / 15.43 |
| Headings on surface | 16.12 |
| Secondary / muted text on surface | 11.12 / 8.52 |
| Subtle text on surface / on muted surface / on background | 6.67 / 5.51 / 7.26 |
| Accent text on surface / on background | 10.14 / 11.02 |
| Link text | 8.62 |
| Primary button text on accent / on hover | 6.88 / 8.94 |
| Selected nav and switch option | 13.66 |
| Teal, blue, amber and red badge text on their fills | 9.40, 8.87, 9.75, 9.42 |
| Input text on field background | 15.15 |
| Focus ring on surface / on background (non-text) | 9.27 / 10.07 |
| Control border on field background / on surface (non-text) | 5.43 / 5.09 |
| Info, warning, error and success icons (non-text) | 6.80, 6.97, 7.00, 8.32 |

Every text pair is at least 4.5:1 and every non-text pair is at least 3:1.

### 21.3 Accessibility

- [VERIFIED] The switch is a labelled radio group, and a test moves the choice from System to Light to Dark with the right-arrow key and checks the focus ends on Dark. Arrow-key behavior is the browser's native radio-group behavior.
- [VERIFIED] The selected option is shown by a solid filled face with a contrasting text color (13.66:1), against a transparent unselected face, so it does not depend on hue. The checked state is also exposed to assistive technology through the native radio. On desktop the options are icon-only, with the text visually hidden but available to assistive technology; at 820 px and below the text is shown.
- [VERIFIED] The focus ring is the `--focus` token (`rgb(142,193,255)` in dark); `:focus-visible` is true on the switch in the browser, and a ring is visible in a screenshot.
- [VERIFIED] With `prefers-reduced-motion: reduce`, transitions measure 1e-06 s instead of 0.18 s.
- [UNRESOLVED] A `forced-colors` rule adds an outline to the checked option, but forced-colors mode was not exercised in a browser.
- [VERIFIED] Real-browser axe-core 4.14.1 (rules wcag2a, wcag2aa, wcag21aa, wcag22aa, best-practice) on light and dark themes across overview, form with a sample loaded, result, model information (legacy-heart) and about: 10 runs, no color-contrast violation. The only finding is a best-practice `region` finding on `.topbar` ("Some page content is not contained by landmarks"), identical in both themes and present before the theme work; it was left unchanged as out of scope.
- [VERIFIED] axe reported color-contrast as "incomplete" for the select chevron, the result gradient and overlapped step labels. These were computed by hand against the worst gradient stop: select text 15.15, result headline 13.24, class identifier 9.40, caveat 9.13, hint 6.67, labels 16.12.
- [UNRESOLVED] Screen-reader testing was not performed.

### 21.4 Responsive design: a defect found and fixed

[VERIFIED] Visual QA found that the single-row header overflowed horizontally between 821 px and about 1000 px (63 px at 900 px, 142 px at 821 px); a single row needs about 1035 px. The fix is a `@media (min-width: 821px) and (max-width: 1060px)` block in `layout.css`: the header becomes a two-column grid, the brand takes its own row, the navigation wraps, and the header is static instead of sticky in that range. Re-measured at 1366, 1061, 1060, 900, 821, 820 and 390 px: horizontal overflow is 0 at every width. Header height is 69 px (sticky) at 1061 px and above, 112 px from 821 to 1060 px, and 213 px at 820 px and below. At 390 px the switch is a three-column row with text labels and 40 px tall targets.

### 21.5 Tests added

- `src/lib/theme.test.ts` (29): preference parsing, resolution, storage round trip, System clearing the key, corrupted and blocked storage, system query, applying the attribute, and agreement of `public/theme-init.js` with the library.
- `src/components/ThemeSwitch.test.tsx` (11): group semantics, default System, persistence, restore on load, corrupted value, live OS follow, keyboard use, blocked storage, cross-tab change, unrelated storage keys, header placement, persistence across pages.
- `src/a11y.test.tsx`: a dark-theme axe test (13 to 14 tests).
- `src/InferencePage.test.tsx`: the radio count is now scoped to the "Classification task" group, because the switch adds three radios (30 tests, same count).
- `src/test/setup.ts` and `src/test/systemTheme.ts`: reset of storage, attribute and `matchMedia` between tests, and a controllable system-theme mock.
- jsdom has no layout or color engine, so the axe `color-contrast` rule stays disabled in `test/helpers.tsx`; the real-browser axe runs above cover it.

### 21.6 Verification results

Run from `app\web` unless noted.

| Check | Command | Result |
| --- | --- | --- |
| Typecheck | `npx tsc --noEmit` | exit 0 |
| Frontend tests | `npx vitest run` | 10 files, 138 tests passed |
| Production build | `npm run build` | exit 0; `index-*.js` 284.37 kB (86.74 kB gzip), `index-*.css` 43.90 kB (9.36 kB gzip) |
| Python suite (repository root) | `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning` | 279 passed, 1 skipped, 1 warning in 84.32 s (unchanged from section 14) |
| Pre-paint | app script aborted in the browser, stored preference dark | `data-theme="dark"` and body `rgb(10,17,32)` already set |
| System mode | no stored key, dark emulated | `data-theme` dark, nothing stored, System checked |
| Live OS follow | 8 toggles of the emulated scheme | 8 of 8 followed (see limits below) |
| Serving model hashes | SHA-256 of every `models\**\*.joblib` against section 16 | all six match: the three `selected_pipeline.joblib` files and the three `logistic_pipeline.joblib` files |
| Protected paths | `git status --short` on `models`, `data`, `reports`, `notebooks`, `src`, `tests`, `docs/datasets`, `docs/modeling`, `AGENTS.md`, `app/ui` and the requirements files | no changes |

[VERIFIED] The change set is limited to `app/web` theme files and the four documents `README.md`, `SPEC.md`, `HISTORY.md` and this report. The full 229-file integrity snapshot from section 16 was not repeated; the checks above are narrower.

### 21.7 Visual QA and its limits

[VERIFIED] Reviewed in Chromium in both themes: overview, task selection, input form with a sample loaded, validation error summary, result panel (probability bars, threshold marker, headline, badges), model information (metric chips, confusion matrix) and about. Mobile (390 px) and the 821 to 1060 px range were re-inspected after the header fix.

[INFERRED] The embedded browser tab throttles rendering, so a raw `matchMedia` listener received no change events until a frame was produced; with a frame forced after each toggle the hook followed 8 of 8 times. I attribute the earlier misses to the harness, not the hook. Screenshot captures were sometimes stale or at a different width, so layout claims rest on measured DOM geometry. Only Chromium was used.

### 21.8 Files

Created: `app/web/public/theme-init.js`, `app/web/src/lib/theme.ts`, `app/web/src/lib/useTheme.ts`, `app/web/src/components/ThemeSwitch.tsx`, `app/web/src/components/ThemeSwitch.test.tsx`, `app/web/src/lib/theme.test.ts`, `app/web/src/test/systemTheme.ts`.

Modified: `app/web/index.html`, `app/web/src/components/AppShell.tsx`, `app/web/src/styles/{tokens,base,layout,components,forms,pages,results}.css`, `app/web/src/a11y.test.tsx`, `app/web/src/InferencePage.test.tsx`, `app/web/src/test/setup.ts`, `README.md`, `SPEC.md`, `HISTORY.md` and this report.

### 21.9 Known limitations of the theme work

- The hero, top bar and footer keep their navy styling in both themes, so the light theme is not fully light.
- There is no animated theme transition.
- Chromium only; no other browsers, physical devices or screen readers.
- The `region` best-practice axe finding on the top bar predates this work and is unchanged.
- At 821 to 1060 px the header is not sticky, as at 820 px and below, so that the taller two-row header (112 px) does not occupy viewport height while scrolling.
- `theme-init.js` repeats the small resolution logic in `lib/theme.ts` because it must run as a plain same-origin script before the bundle loads; a test keeps the two aligned.
