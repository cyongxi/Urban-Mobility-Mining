"""End-to-end check of src.forecasting.robustness on a tiny synthetic panel.

LightGBM is replaced by a stub so the test runs in seconds and needs no data
files; it checks plumbing (features, caching, pairing, outputs), not accuracy.
"""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from src.forecasting import panel, robustness


class _Booster:
    def __init__(self, n):
        self.n = n

    def feature_importance(self, kind):
        return np.arange(self.n, dtype=float)


class _StubRegressor:
    def __init__(self, n_estimators=100, random_state=0, subsample=1.0, **kw):
        self.seed, self.subsample, self.n_estimators = random_state, subsample, n_estimators

    def fit(self, X, y, **kw):
        self.cols = list(X.columns)
        self.best_iteration_ = min(50 + len(self.cols), self.n_estimators)
        self.booster_ = _Booster(len(self.cols))
        return self

    def predict(self, X, num_iteration=None):
        base = X["lag_168"].to_numpy(dtype=float)
        bonus = 0.05 * X["in_strength_24h"].to_numpy(dtype=float) if "in_strength_24h" in self.cols else 0
        noise = 0.0
        if self.subsample < 1:
            noise = np.random.default_rng(self.seed).normal(0, 0.01, len(X))
        return np.clip(0.9 * base + bonus + noise, 0, None)


@pytest.fixture
def stub_lgb(monkeypatch):
    mod = types.ModuleType("lightgbm")
    mod.LGBMRegressor = _StubRegressor
    mod.early_stopping = lambda *a, **k: None
    mod.log_evaluation = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "lightgbm", mod)
    return mod


def _synthetic_splits():
    zones = [1, 132, 138, 161, 236, 237]
    hours = pd.date_range("2025-01-01", "2026-01-01", freq="h", inclusive="left")
    full = pd.DataFrame([(z, h) for z in zones for h in hours], columns=["zone_id", "pickup_hour"])
    rng = np.random.default_rng(0)
    lam = 2 + 3 * np.sin(full.pickup_hour.dt.hour / 24 * 2 * np.pi) ** 2 + full.zone_id / 50
    full[panel.TARGET] = rng.poisson(lam).astype("int32")
    feats = panel.add_temporal_features(full)
    df = (feats.loc[~feats.dst_history_affected].dropna(subset=panel.TEMPORAL)
          .sort_values(["pickup_hour", "zone_id"]).reset_index(drop=True))
    for c in panel.STRENGTH + panel.DEGREE + panel.HHI + panel.FLOW_FLAGS:
        df[c] = rng.random(len(df)).astype("float32")
    df[panel.TARGET] = (df[panel.TARGET] + (df["in_strength_24h"] > 0.5)).astype("int32")
    train, val, test = panel.split_chronologically(df, zones, expected_rows=None)
    lookup = pd.DataFrame({"LocationID": zones, "Borough": ["EWR", "Queens", "Queens", "Manhattan",
                                                            "Manhattan", "Manhattan"],
                           "Zone": [f"z{z}" for z in zones]})
    return panel.Splits(train, val, test, full, lookup, zones)


def test_holiday_experiment_outputs(stub_lgb, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = robustness.main(["--experiment", "holiday", "--out", str(tmp_path / "r"), "--n-boot", "50"],
                          splits=_synthetic_splits())
    for f in ["holiday_metrics.csv", "holiday_test_bootstrap.csv", "holiday_test_subgroups.csv",
              "holiday_summary.md", "holiday_fit_log.csv", "holiday_manifest.json"]:
        assert (out / f).is_file(), f
    m = pd.read_csv(out / "holiday_metrics.csv")
    assert set(m.code) == {"m1", "m2", "m1h", "m2h"}
    b = pd.read_csv(out / "holiday_test_bootstrap.csv")
    assert "M1H->M2H" in set(b.comparison)
    sub = pd.read_csv(out / "holiday_test_subgroups.csv")
    assert {"Holiday-affected", "Regular"} <= set(sub.loc[sub.grouping == "holiday_period", "group"])
    assert {"JFK Airport", "LaGuardia Airport"} <= set(sub.loc[sub.grouping == "airport", "group"])
    # Stub: in_strength adds signal, so M2 should beat M1.
    assert b.loc[(b.comparison == "M1->M2") & (b.group == "ALL"), "observed_abs_MAE_reduction"].iloc[0] > 0


def test_seed_experiment_pairs_and_cache(stub_lgb, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--experiment", "seeds", "--models", "m1", "m2", "--seeds", "1", "2", "3",
            "--out", str(tmp_path / "s"), "--n-boot", "50"]
    splits = _synthetic_splits()
    out = robustness.main(args, splits=splits)
    runs = pd.read_csv(out / "seed_runs.csv")
    assert len(runs) == 3 * 2 * 2  # seeds x models x splits
    test_mae = runs.loc[runs.split == "Test"].pivot(index="seed", columns="code", values="MAE")
    assert test_mae["m1"].nunique() == 3  # bagging makes seeds differ
    s = pd.read_csv(out / "seed_summary.csv")
    assert s.loc[s.split == "Test", "n_seeds"].iloc[0] == 3
    assert (out / "seed_ensemble_bootstrap.csv").is_file()
    assert len(list((out / "preds").glob("*.parquet"))) == 6

    # Second run must come entirely from the cache and give identical numbers.
    class _Boom(_StubRegressor):
        def fit(self, *a, **k):
            raise AssertionError("should have used cache")
    stub_lgb.LGBMRegressor = _Boom
    robustness.main(args, splits=splits)
    pd.testing.assert_frame_equal(runs, pd.read_csv(out / "seed_runs.csv"))
