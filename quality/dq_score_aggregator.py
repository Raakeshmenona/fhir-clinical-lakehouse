"""Aggregate completeness + temporal checks into a per-facility DQ score (0-100).

Score = 0.5 * completeness + 0.3 * temporal validity + 0.2 * uniqueness.
The weights are a policy decision — tune per governance board.
"""
from __future__ import annotations

import logging

import pandas as pd

from .fhir_completeness_checker import completeness_score
from .temporal_consistency import check_encounters, check_patients, violation_summary

logger = logging.getLogger(__name__)

WEIGHTS = {"completeness": 0.5, "temporal": 0.3, "uniqueness": 0.2}


def _uniqueness_pct(patients: pd.DataFrame) -> pd.Series:
    """% of records within an org that are not intra-org duplicates."""
    result = {}
    for org, g in patients.groupby("source_org"):
        key = g[["family_name", "given_name", "birth_date"]].astype(str).agg("|".join, axis=1)
        result[org] = round(100 * key.nunique() / len(g), 2) if len(g) else 100.0
    return pd.Series(result)


def facility_scores(patients: pd.DataFrame,
                    encounters: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per facility: component scores + weighted overall DQ score."""
    comp = completeness_score(patients, "patient")
    comp_overall = (comp[comp["field"] == "_overall"]
                    .set_index("source_org")["completeness_pct"])

    frames = [check_patients(patients)]
    if encounters is not None and len(encounters):
        frames.append(check_encounters(encounters, patients))
    viol = pd.concat([violation_summary(f) for f in frames], ignore_index=True)
    temporal = (100 - viol.groupby("source_org")["violation_pct"].mean()).round(2)

    uniq = _uniqueness_pct(patients)

    orgs = sorted(patients["source_org"].unique())
    rows = []
    for org in orgs:
        c = float(comp_overall.get(org, 0.0))
        t = float(temporal.get(org, 100.0))
        u = float(uniq.get(org, 100.0))
        overall = WEIGHTS["completeness"] * c + WEIGHTS["temporal"] * t + WEIGHTS["uniqueness"] * u
        rows.append({"source_org": org, "completeness": c, "temporal_validity": t,
                     "uniqueness": u, "dq_score": round(overall, 1),
                     "grade": "A" if overall >= 90 else "B" if overall >= 80
                              else "C" if overall >= 70 else "D"})
    scores = pd.DataFrame(rows)
    logger.info("DQ scores:\n%s", scores.to_string(index=False))
    return scores


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("patients_parquet", nargs="+")
    ap.add_argument("--encounters")
    args = ap.parse_args()
    patients = pd.concat([pd.read_parquet(p) for p in args.patients_parquet])
    encounters = pd.read_parquet(args.encounters) if args.encounters else None
    facility_scores(patients, encounters)
