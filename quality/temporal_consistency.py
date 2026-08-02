"""Temporal consistency validation for clinical records.

Checks the invariants that break downstream analytics silently:
admit <= discharge, no events before birth, no future timestamps,
plausible birth dates.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

MAX_AGE_YEARS = 120


def _ts(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def check_encounters(encounters: pd.DataFrame,
                     patients: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return encounters annotated with boolean violation flags."""
    now = pd.Timestamp.now(tz=timezone.utc)
    df = encounters.copy()
    admit, discharge = _ts(df["admit_ts"]), _ts(df["discharge_ts"])

    df["v_discharge_before_admit"] = (admit.notna() & discharge.notna()
                                      & (discharge < admit))
    df["v_future_admit"] = admit > now
    df["v_future_discharge"] = discharge > now

    if patients is not None and "birth_date" in patients:
        birth = patients.assign(_b=_ts(patients["birth_date"]))[
            ["source_org", "local_patient_id", "_b"]]
        df = df.merge(birth, on=["source_org", "local_patient_id"], how="left")
        df["v_admit_before_birth"] = admit.notna() & df["_b"].notna() & (admit < df["_b"])
        df = df.drop(columns="_b")
    else:
        df["v_admit_before_birth"] = False
    return df


def check_patients(patients: pd.DataFrame) -> pd.DataFrame:
    now = pd.Timestamp.now(tz=timezone.utc)
    df = patients.copy()
    birth = _ts(df["birth_date"])
    df["v_future_birth"] = birth > now
    df["v_implausible_age"] = birth < (now - pd.DateOffset(years=MAX_AGE_YEARS))
    return df


def violation_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-facility violation rates for every v_* flag column."""
    flags = [c for c in df.columns if c.startswith("v_")]
    rows = []
    for org, group in df.groupby("source_org"):
        for flag in flags:
            rows.append({"source_org": org, "check": flag,
                         "violation_count": int(group[flag].sum()),
                         "violation_pct": round(100 * group[flag].mean(), 2),
                         "record_count": len(group)})
    return pd.DataFrame(rows)
