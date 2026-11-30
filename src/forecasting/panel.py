"""Canonical RQ3 modelling sample, factored out of ``notebooks/09_final_rq3_rq4.ipynb``.

``build_splits`` reproduces notebook 09 sections 1–4 line for line (zone-hour
panel, time-safe lags, 168-hour DST exclusion, merge of the 24h historical
network features, Train/Validation/Test split) and keeps the same row-count
assertions, so robustness experiments use exactly the same rows as the
reported results.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "pickup_count"
TRAIN_END = pd.Timestamp("2025-09-01")
VAL_END = pd.Timestamp("2025-11-01")
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")

ORIGINAL_TEMPORAL = ["lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168",
                     "hour", "day_of_week", "is_weekend", "zone_id"]
SHORT_TERM = ["lag_2", "lag_3", "rolling_mean_3", "rolling_mean_6", "trend_3_vs_24"]
TEMPORAL = ORIGINAL_TEMPORAL + SHORT_TERM
STRENGTH = ["in_strength_24h", "out_strength_24h", "interzone_in_strength_24h", "interzone_out_strength_24h"]
DEGREE = ["in_degree_24h", "out_degree_24h"]
HHI = ["in_hhi_24h", "out_hhi_24h"]
FLOW_FLAGS = ["has_interzone_in_flow_24h", "has_interzone_out_flow_24h"]

DST_BAD_HOURS = [pd.Timestamp("2025-03-09 02:00:00"), pd.Timestamp("2025-11-02 01:00:00")]
EXPECTED_MODEL_ROWS = 2_170_802
EXPECTED_SPLIT_ROWS = (1_445_185, 385_032, 340_585)


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    full_year_panel: pd.DataFrame
    zone_lookup: pd.DataFrame
    forecast_zone_ids: list[int]


def default_paths(root: Path) -> dict[str, Path]:
    return {
        "clean_dir": root / "data/processed/cleaned_trips",
        "zone_file": root / "data/external/taxi_zone_lookup.csv",
        "aug_file": root / "data/processed/network_features/historical_network_features_24h_augmented.parquet",
    }


def build_zone_hour_panel(clean_dir: Path, zone_lookup: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Notebook 09, section 1."""
    forecast_zone_ids = sorted(set(zone_lookup["LocationID"].dropna().astype(int)) - {264, 265})
    assert len(forecast_zone_ids) == 263
    panels = []
    for month in range(1, 13):
        path = clean_dir / f"cleaned_2025-{month:02d}.parquet"
        trips = pd.read_parquet(path, columns=["tpep_pickup_datetime", "PULocationID"])
        month_start = pd.Timestamp(2025, month, 1)
        month_end = month_start + pd.DateOffset(months=1)
        trips = trips.loc[trips["PULocationID"].isin(forecast_zone_ids)].copy()
        times = pd.to_datetime(trips["tpep_pickup_datetime"])
        if ((times < month_start) | (times >= month_end) | times.isna()).any():
            raise ValueError(f"{path.name}: pickup timestamps outside month")
        trips["pickup_hour"] = times.dt.floor("h")
        grouped = trips.groupby(["PULocationID", "pickup_hour"], observed=True).size()
        hours = pd.date_range(month_start, month_end, freq="h", inclusive="left")
        keys = pd.MultiIndex.from_product([forecast_zone_ids, hours], names=["zone_id", "pickup_hour"])
        panel = (grouped.rename_axis(["zone_id", "pickup_hour"]).reindex(keys, fill_value=0)
                 .rename(TARGET).reset_index())
        panel[TARGET] = panel[TARGET].astype("int32")
        assert panel[TARGET].sum() == len(trips)
        panels.append(panel)
        del trips, panel, grouped, keys
    full = pd.concat(panels, ignore_index=True).sort_values(["zone_id", "pickup_hour"]).reset_index(drop=True)
    n_hours = len(pd.date_range(START, END, freq="h", inclusive="left"))
    assert len(full) == 263 * n_hours
    return full, forecast_zone_ids


def add_temporal_features(full_year_panel: pd.DataFrame) -> pd.DataFrame:
    """Notebook 09, section 2 (lags, rolling means, calendar, DST flag)."""
    df = full_year_panel.copy()
    series = df.groupby("zone_id", sort=False, observed=True)[TARGET]
    for lag in [1, 2, 3, 24, 168]:
        df[f"lag_{lag}"] = series.shift(lag).astype("float32")
    for window in [3, 6, 24, 168]:
        df[f"rolling_mean_{window}"] = series.transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).mean()).astype("float32")
    df["trend_3_vs_24"] = (df["rolling_mean_3"] - df["rolling_mean_24"]).astype("float32")
    t = df["pickup_hour"]
    df["hour"] = t.dt.hour.astype("int8")
    df["day_of_week"] = t.dt.day_of_week.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    df["dst_history_affected"] = False
    for h in DST_BAD_HOURS:
        df.loc[df["pickup_hour"].between(h, h + pd.Timedelta(hours=168)), "dst_history_affected"] = True
    return df


def merge_network_features(model_df: pd.DataFrame, aug_file: Path) -> pd.DataFrame:
    """Notebook 09, section 3."""
    net = pd.read_parquet(aug_file)
    net["zone_id"] = net["zone_id"].astype("int32")
    net["feature_as_of"] = pd.to_datetime(net["feature_as_of"])
    assert not net.duplicated(["zone_id", "feature_as_of"]).any()
    model_df = model_df.copy()
    model_df["zone_id"] = model_df["zone_id"].astype("int32")
    merged = model_df.merge(net, how="left", left_on=["zone_id", "pickup_hour"],
                            right_on=["zone_id", "feature_as_of"], validate="one_to_one", indicator=True)
    assert merged["_merge"].eq("both").all()
    valid = (merged["has_full_history_24h"].fillna(False).astype(bool)
             & merged["dst_safe_24h"].fillna(False).astype(bool))
    out = (merged.loc[valid].drop(columns=["_merge"])
           .sort_values(["pickup_hour", "zone_id"]).reset_index(drop=True))
    assert out[STRENGTH + DEGREE].notna().all().all()
    return out


def split_chronologically(canonical: pd.DataFrame, forecast_zone_ids: list[int],
                          expected_rows: tuple[int, int, int] | None = EXPECTED_SPLIT_ROWS):
    """Notebook 09, section 4."""
    split = np.select([canonical["pickup_hour"] < TRAIN_END, canonical["pickup_hour"] < VAL_END],
                      ["Train", "Validation"], default="Test")
    train = canonical.loc[split == "Train"].copy()
    val = canonical.loc[split == "Validation"].copy()
    test = canonical.loc[split == "Test"].copy()
    if expected_rows is not None:
        assert (len(train), len(val), len(test)) == expected_rows, (len(train), len(val), len(test))
    assert train.pickup_hour.max() < val.pickup_hour.min() and val.pickup_hour.max() < test.pickup_hour.min()
    zone_dtype = pd.CategoricalDtype(categories=forecast_zone_ids)
    for d in (train, val, test):
        d["zone_id"] = d["zone_id"].astype(zone_dtype)
    return train, val, test


def build_splits(root: Path) -> Splits:
    p = default_paths(root)
    for path in [p["zone_file"], p["aug_file"]]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")
    zone_lookup = pd.read_csv(p["zone_file"])
    full, zone_ids = build_zone_hour_panel(p["clean_dir"], zone_lookup)
    feats = add_temporal_features(full)
    model_df = (feats.loc[~feats["dst_history_affected"]]
                .dropna(subset=TEMPORAL + [TARGET])
                .sort_values(["pickup_hour", "zone_id"]).reset_index(drop=True))
    assert len(model_df) == EXPECTED_MODEL_ROWS, f"Unexpected modeling rows: {len(model_df):,}"
    del feats
    canonical = merge_network_features(model_df, p["aug_file"])
    del model_df
    gc.collect()
    train, val, test = split_chronologically(canonical, zone_ids)
    return Splits(train, val, test, full, zone_lookup, zone_ids)
