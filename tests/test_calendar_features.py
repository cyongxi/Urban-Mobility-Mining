import pandas as pd

from src.forecasting.calendar_features import HOLIDAY_FEATURES, add_holiday_features


def _frame(*stamps):
    return pd.DataFrame({"pickup_hour": pd.to_datetime(list(stamps))})


def test_thanksgiving_week_flags():
    df = add_holiday_features(_frame("2025-11-26 10:00", "2025-11-27 00:00", "2025-11-27 23:00",
                                     "2025-11-28 08:00", "2025-12-04 18:00", "2025-12-05 00:00"))
    assert df["is_holiday_eve"].tolist() == [1, 0, 0, 0, 0, 0]
    assert df["is_holiday"].tolist() == [0, 1, 1, 0, 0, 0]
    assert df["is_day_after_holiday"].tolist() == [0, 0, 0, 1, 0, 0]
    # One week after Thanksgiving, lag_168 points at Thanksgiving itself.
    assert df["lag168_is_holiday"].tolist() == [0, 0, 0, 0, 1, 0]
    # lag_24 from 2025-11-28 08:00 is 2025-11-27 08:00 (Thanksgiving).
    assert df["lag24_is_holiday"].tolist() == [0, 0, 0, 1, 0, 0]


def test_distances_and_clipping():
    df = add_holiday_features(_frame("2025-11-25 12:00", "2025-11-27 12:00", "2025-08-15 12:00"))
    assert df["days_to_next_holiday"].tolist() == [2, 0, 14]
    assert df["days_since_last_holiday"].tolist()[:2] == [14, 0]
    assert df["days_since_last_holiday"].iloc[2] == 14  # July 4 is 42 days earlier -> clipped


def test_year_edges_use_neighbouring_years():
    df = add_holiday_features(_frame("2025-01-02 09:00", "2025-12-31 09:00"))
    assert df["days_since_last_holiday"].iloc[0] == 1      # 2025-01-01
    assert df["is_holiday_eve"].iloc[1] == 1               # 2026-01-01
    assert df["days_to_next_holiday"].iloc[1] == 1


def test_no_side_effects_and_dtypes():
    src = _frame("2025-07-04 15:00")
    out = add_holiday_features(src)
    assert list(src.columns) == ["pickup_hour"]
    assert set(HOLIDAY_FEATURES).issubset(out.columns)
    assert all(str(out[c].dtype) == "int8" for c in HOLIDAY_FEATURES)


def test_training_period_contains_examples_of_every_binary_flag():
    # Tree models can only use a flag that varies in training (Jan-Aug 2025).
    hours = pd.date_range("2025-01-08", "2025-09-01", freq="h", inclusive="left")
    df = add_holiday_features(pd.DataFrame({"pickup_hour": hours}))
    for c in ["is_holiday", "is_holiday_eve", "is_day_after_holiday", "lag24_is_holiday", "lag168_is_holiday"]:
        assert df[c].nunique() == 2, c
