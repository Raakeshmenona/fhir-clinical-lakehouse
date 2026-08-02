"""FHIR field completeness scoring.

Measures the percentage of required/expected fields populated per resource
type, per facility. Weights reflect clinical importance (a patient without
a birth date breaks matching and dosing checks; a missing phone does not).
"""
from __future__ import annotations

import pandas as pd

# field → weight; weights need not sum to 1 (normalized at scoring time)
REQUIRED_FIELDS = {
    "patient": {
        "local_patient_id": 3.0, "family_name": 2.0, "given_name": 2.0,
        "birth_date": 3.0, "gender": 1.5, "postal_code": 1.0, "phone": 0.5,
    },
    "encounter": {
        "encounter_id": 3.0, "local_patient_id": 3.0, "status": 1.0,
        "encounter_class": 1.5, "admit_ts": 2.0, "discharge_ts": 1.0,
    },
    "observation": {
        "observation_id": 3.0, "local_patient_id": 3.0, "observation_code": 2.5,
        "value": 2.0, "unit": 1.0, "effective_ts": 2.0,
    },
}


def _populated(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str).str.strip() != "") \
        & (series.astype(str).str.lower() != "none")


def completeness_score(df: pd.DataFrame, resource_type: str) -> pd.DataFrame:
    """Per-facility weighted completeness (0–100) with per-field detail.

    Returns one row per (source_org, field) plus an '_overall' row per org.
    """
    weights = REQUIRED_FIELDS[resource_type]
    rows = []
    for org, group in df.groupby("source_org"):
        weighted_sum, weight_total = 0.0, 0.0
        for field, weight in weights.items():
            pct = 100.0 * _populated(group[field]).mean() if field in group else 0.0
            weighted_sum += weight * pct
            weight_total += weight
            rows.append({"source_org": org, "resource_type": resource_type,
                         "field": field, "completeness_pct": round(pct, 2),
                         "record_count": len(group)})
        rows.append({"source_org": org, "resource_type": resource_type,
                     "field": "_overall",
                     "completeness_pct": round(weighted_sum / weight_total, 2),
                     "record_count": len(group)})
    return pd.DataFrame(rows)
