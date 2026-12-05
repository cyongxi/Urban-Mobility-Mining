"""Leakage-free US holiday features for zone-hour forecasting.

Every feature here is a deterministic function of the *calendar date of the
target hour* (or of the dates that the lag features point to). Public holidays
are announced years ahead, so using them at forecast time does not leak
information from the future.

Design notes
------------
* Only generic flags are created (holiday / eve / day after / distance /
  "the lag points at a holiday"). Tree models cannot learn an effect for a
  category that never occurs in training. The training period is Jan–Aug 2025,
  so a "Christmas" or "Thanksgiving" flag would be constant (all zeros) in
  training and the model would never split on it. Generic flags *can* be
  learned from MLK Day, Presidents Day, Memorial Day, Juneteenth, July 4 and the
  days around them, and then transfer to Nov–Dec.
* ``lag24_is_holiday`` / ``lag168_is_holiday`` tell the model when ``lag_24`` or
  ``lag_168`` refers to an atypical day (e.g. one week after Thanksgiving, the
  weekly lag is the holiday itself), so it can down-weight that lag.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

# Federal holidays (observed dates). Neighbouring years are included so that
# "days to / since" and lag flags are correct at the edges of 2025.
US_FEDERAL_HOLIDAYS = pd.to_datetime([
    # 2024 tail
    "2024-11-11", "2024-11-28", "2024-12-25",
    # 2025
    "2025-01-01",  # New Year's Day
    "2025-01-20",  # Martin Luther King Jr. Day (also Inauguration Day)
    "2025-02-17",  # Presidents' Day
    "2025-05-26",  # Memorial Day
    "2025-06-19",  # Juneteenth
    "2025-07-04",  # Independence Day
    "2025-09-01",  # Labor Day
    "2025-10-13",  # Columbus Day / Indigenous Peoples' Day
    "2025-11-11",  # Veterans Day
    "2025-11-27",  # Thanksgiving
    "2025-12-25",  # Christmas
    # 2026 head
    "2026-01-01", "2026-01-19",
])

HOLIDAY_FEATURES = [
    "is_holiday",
    "is_holiday_eve",
    "is_day_after_holiday",
    "days_to_next_holiday",
    "days_since_last_holiday",
    "lag24_is_holiday",
    "lag168_is_holiday",
]

MAX_DISTANCE_DAYS = 14


def _days_to_next(dates: np.ndarray, holidays: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(holidays, dates, side="left")
    idx = np.clip(idx, 0, len(holidays) - 1)
    diff = (holidays[idx] - dates).astype("timedelta64[D]").astype(int)
    diff = np.where(diff < 0, MAX_DISTANCE_DAYS, diff)
    return np.minimum(diff, MAX_DISTANCE_DAYS)


def _days_since_last(dates: np.ndarray, holidays: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(holidays, dates, side="right") - 1
    idx = np.clip(idx, 0, len(holidays) - 1)
    diff = (dates - holidays[idx]).astype("timedelta64[D]").astype(int)
    diff = np.where(diff < 0, MAX_DISTANCE_DAYS, diff)
    return np.minimum(diff, MAX_DISTANCE_DAYS)


def add_holiday_features(df: pd.DataFrame, time_col: str = "pickup_hour",
                         holidays: Iterable[pd.Timestamp] = US_FEDERAL_HOLIDAYS) -> pd.DataFrame:
    """Return a copy of ``df`` with the columns in ``HOLIDAY_FEATURES`` added.

    ``time_col`` must hold naive wall-clock hour starts (as in the forecasting panel).
    """
    hol = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(holidays)).normalize())))
    hol_np = hol.to_numpy(dtype="datetime64[D]")
    out = df.copy()
    t = pd.to_datetime(out[time_col])
    day = t.dt.normalize()
    day_np = day.to_numpy(dtype="datetime64[D]")

    out["is_holiday"] = day.isin(hol).astype("int8")
    out["is_holiday_eve"] = (day + pd.Timedelta(days=1)).isin(hol).astype("int8")
    out["is_day_after_holiday"] = (day - pd.Timedelta(days=1)).isin(hol).astype("int8")
    out["days_to_next_holiday"] = _days_to_next(day_np, hol_np).astype("int8")
    out["days_since_last_holiday"] = _days_since_last(day_np, hol_np).astype("int8")
    # Calendar date that lag_24 / lag_168 refer to (the hour t-24h / t-168h).
    out["lag24_is_holiday"] = (t - pd.Timedelta(hours=24)).dt.normalize().isin(hol).astype("int8")
    out["lag168_is_holiday"] = (t - pd.Timedelta(hours=168)).dt.normalize().isin(hol).astype("int8")
    return out
