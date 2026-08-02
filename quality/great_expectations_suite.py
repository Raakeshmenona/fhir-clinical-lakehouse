"""Great Expectations suite for FHIR-derived tables.

Complements the custom FHIR checks: GE covers schema/value-range/uniqueness
invariants, the custom modules cover FHIR- and clinically-specific rules
(temporal ordering, resource completeness weighting).
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

PATIENT_EXPECTATIONS = [
    ("expect_column_values_to_not_be_null", {"column": "local_patient_id"}),
    ("expect_column_values_to_be_unique", {"column": "local_patient_id"}),
    ("expect_column_values_to_not_be_null", {"column": "birth_date"}),
    ("expect_column_values_to_match_regex",
     {"column": "birth_date", "regex": r"^\d{4}-\d{2}-\d{2}$", "mostly": 0.99}),
    ("expect_column_values_to_be_in_set",
     {"column": "gender", "value_set": ["male", "female", "other", "unknown", None]}),
]

ENCOUNTER_EXPECTATIONS = [
    ("expect_column_values_to_not_be_null", {"column": "encounter_id"}),
    ("expect_column_values_to_be_unique", {"column": "encounter_id"}),
    ("expect_column_values_to_not_be_null", {"column": "local_patient_id"}),
    ("expect_column_values_to_be_in_set",
     {"column": "status", "value_set": ["planned", "arrived", "in-progress",
                                        "finished", "cancelled"]}),
    ("expect_column_values_to_be_in_set",
     {"column": "encounter_class", "value_set": ["IMP", "AMB", "EMER", "HH", "OBSENC"]}),
]

OBSERVATION_EXPECTATIONS = [
    ("expect_column_values_to_not_be_null", {"column": "observation_code"}),
    ("expect_column_values_to_not_be_null", {"column": "local_patient_id"}),
    ("expect_column_values_to_be_between",
     {"column": "value", "min_value": -1e6, "max_value": 1e6, "mostly": 0.99}),
]

SUITES = {
    "patient": PATIENT_EXPECTATIONS,
    "encounter": ENCOUNTER_EXPECTATIONS,
    "observation": OBSERVATION_EXPECTATIONS,
}


def validate(df: pd.DataFrame, suite_name: str) -> pd.DataFrame:
    """Run a suite. Uses Great Expectations if installed, else a pandas fallback
    implementing the same expectation semantics so the pipeline is runnable
    anywhere. Returns one row per expectation with success/unexpected counts."""
    expectations = SUITES[suite_name]
    try:
        import great_expectations as ge
        # ge.from_pandas() exists only in the 0.x API; 1.x removed it.
        gdf = ge.from_pandas(df)
        results = []
        for name, kwargs in expectations:
            res = getattr(gdf, name)(**kwargs)
            results.append({"expectation": name, "column": kwargs.get("column"),
                            "success": bool(res["success"]),
                            "unexpected_count": res["result"].get("unexpected_count", 0)})
        return pd.DataFrame(results)
    except (ImportError, AttributeError) as exc:
        logger.info("Great Expectations 0.x API unavailable (%s) — "
                    "using built-in equivalent", exc)
        return _fallback_validate(df, expectations)


def _fallback_validate(df: pd.DataFrame, expectations) -> pd.DataFrame:
    results = []
    for name, kw in expectations:
        col = kw.get("column")
        if col not in df.columns:
            results.append({"expectation": name, "column": col, "success": False,
                            "unexpected_count": len(df)})
            continue
        s = df[col]
        if name == "expect_column_values_to_not_be_null":
            bad = int(s.isna().sum())
        elif name == "expect_column_values_to_be_unique":
            bad = int(s.duplicated().sum())
        elif name == "expect_column_values_to_match_regex":
            bad = int((~s.dropna().astype(str).str.match(kw["regex"])).sum())
        elif name == "expect_column_values_to_be_in_set":
            allowed = set(kw["value_set"])
            bad = int((~s.isin(allowed) & s.notna()).sum())
        elif name == "expect_column_values_to_be_between":
            num = pd.to_numeric(s, errors="coerce").dropna()
            bad = int(((num < kw["min_value"]) | (num > kw["max_value"])).sum())
        else:
            bad = 0
        threshold = (1 - kw.get("mostly", 1.0)) * len(df)
        results.append({"expectation": name, "column": col,
                        "success": bad <= threshold, "unexpected_count": bad})
    return pd.DataFrame(results)
