import json
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin

from src.file_utils import sha256_file
from src.training import evaluate_liver as liver
from src.training.experiment_safety import VersionedRun, group_predictor_profiles


def _cohort():
    rng = np.random.default_rng(41)
    X = pd.DataFrame({"Age": rng.normal(size=122), "Gender": ["F", "M"] * 61})
    y = pd.Series(np.tile([0, 1, 1, 0], 31)[:122])
    X.loc[0, "Age"] = np.nan
    X.loc[[120, 121]] = X.iloc[:2].to_numpy()
    y.loc[[120, 121]] = y.iloc[:2].to_numpy()
    return X, y, group_predictor_profiles(X, y)


def test_duplicate_holdout_and_cv_cover_rows_without_profile_leakage():
    X, y, groups = _cohort()
    assert groups[0] == groups[120]
    conflicting = y.copy()
    conflicting[120] = 1 - y[0]
    with pytest.raises(ValueError, match="conflicting"):
        group_predictor_profiles(X, conflicting)

    indices, summary = liver.holdout(X, y, groups)
    _, repeat = liver.holdout(X, y, groups)
    assert summary == repeat
    assert sorted(i for index in indices.values() for i in index) == list(X.index)
    train_groups = [set(groups.loc[index]) for index in indices.values()]
    assert sum(map(len, train_groups)) == groups.nunique()
    for name, index in indices.items():
        assert summary["partitions"][name]["class_counts"] == {
            str(k): n for k, n in y.loc[index].value_counts().items()
        }

    train = indices["train"]
    for seed in liver.REPEAT_SEEDS:
        folds, meta = liver.checked_folds(X.loc[train], y.loc[train], groups.loc[train], seed)
        assert len(meta) == 5
        assert meta == liver.checked_folds(X.loc[train], y.loc[train], groups.loc[train], seed)[1]
        assert sorted(np.concatenate([score for _, score in folds]).tolist()) == list(range(len(train)))
        for fit, score in folds:
            assert set(groups.loc[train[fit]]).isdisjoint(groups.loc[train[score]])
    with pytest.raises(ValueError, match="groups per class"):
        liver.checked_folds(X.iloc[:4], y.iloc[:4], groups.iloc[:4], 42)


class _FitAudit(TransformerMixin, BaseEstimator):
    fits: ClassVar[list[tuple]] = []

    def fit(self, X, y):
        self.fits.append((tuple(X.index), tuple(X.columns)))
        return self

    def transform(self, X):
        return X


def test_grouped_search_refits_full_pipeline_only_on_fold_fit_rows(monkeypatch):
    X, y, groups = _cohort()
    folds, _ = liver.checked_folds(X, y, groups, 42)
    builder = liver._build_candidate

    def audited(*args, **kwargs):
        pipeline, params = builder(*args, **kwargs)
        pipeline.steps.insert(0, ("audit", _FitAudit()))
        return pipeline, params

    _FitAudit.fits.clear()
    monkeypatch.setattr(liver, "_build_candidate", audited)
    _, config = liver._fit("logistic_regression", X, y, folds)
    assert len(config["c_search"]) == 5
    assert _FitAudit.fits == [
        (tuple(X.index[fit]), ("Age", "Gender")) for _ in liver.SETTINGS.c_grid for fit, _ in folds
    ] + [(tuple(X.index), ("Age", "Gender"))]


def test_group_bootstrap_samples_whole_profiles_and_rejects_one_class():
    y = pd.Series([0, 0, 1], index=[10, 5, 7])
    groups = pd.Series([10, 10, 20], index=y.index)
    # Every valid draw contains both groups once, preserving 2 negatives and 1 positive.
    scores = np.array([0.8, 0.8, 0.6])
    kwargs = {"draws": 30, "minimum": 1, "seed": 631}
    result = liver.bootstrap_test(y, scores, groups, 0.5, **kwargs)
    assert 0 < result["valid_draws"] < 30
    assert result["intervals"] == {"pr_auc": [1 / 3, 1 / 3], "roc_auc": [0.0, 0.0], "f1": [0.5, 0.5]}
    assert result == liver.bootstrap_test(y, scores, groups, 0.5, **kwargs)
    with pytest.raises(ValueError, match="two-class draws"):
        liver.bootstrap_test(y, scores, groups, 0.5, draws=30, minimum=30)


class _Candidate:
    def __init__(self, name):
        self.name = name


def test_only_frozen_validation_winner_can_access_test(tmp_path, monkeypatch):
    X, y, groups = _cohort()
    indices, audit = liver.holdout(X, y, groups)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    history = inputs / "history.json"
    history.write_text("preserve me", encoding="utf-8")
    historical_metrics = {"metrics": {"validation": {"pr_auc": 0.5}, "test": {"pr_auc": 1.0}}}
    monkeypatch.setattr(liver, "_load_inputs", lambda *_: (
        X, y, {"selected_model": "random_forest", "models": {"random_forest": historical_metrics}},
    ))
    monkeypatch.setattr(liver, "_partitions", lambda *_: (indices, audit))
    monkeypatch.setattr(liver, "_fit", lambda name, *_: (_Candidate(name), {"parameters": {}}))
    monkeypatch.setattr(liver, "development_stability", lambda X, *_: {"train_rows": X.index.tolist()})
    monkeypatch.setattr(liver, "bootstrap_test", lambda *_: {})
    monkeypatch.setattr(liver, "_render", lambda *_: None)

    run = VersionedRun(tmp_path, "fixture", "ilpd", "uci_liver", {"history": history}, {})
    test_calls = []

    def predict(model, predictors):
        target = y.loc[predictors.index].to_numpy()
        if predictors.index.equals(indices["test"]):
            frozen = json.loads(run.output_path("selection.json").read_text())
            assert frozen["model"] == model.name == "linear_svm"
            assert frozen["threshold"] == 0.25
            assert frozen["score_type"] == "decision_function"
            test_calls.append(model.name)
            return np.full(len(target), 0.1), None
        assert predictors.index.equals(indices["validation"])
        if model.name == "linear_svm":
            return np.where(target == 1, 0.25, -0.5), None
        return np.where(target == 0, 0.8, 0.3), None

    monkeypatch.setattr(liver, "_scores", predict)
    liver._execute(run, {"history": history})
    run.finalize("completed")
    assert test_calls == ["linear_svm"]
    assert json.loads(run.output_path("test.json").read_text())["metrics"]["at_selected_threshold"]["f1"] == 0
    assert json.loads(run.final_manifest.read_text())["output_artifact_hashes"]["test.json"] == sha256_file(run.output_path("test.json"))
    with pytest.raises(FileExistsError, match="Choose a new experiment ID"):
        VersionedRun(tmp_path, "fixture", "ilpd", "uci_liver", {"history": history}, {})
    assert history.read_text(encoding="utf-8") == "preserve me"
