"""End-to-end clinical pipeline DAG.

Micro-batch every 5 minutes to hit the <5 min HL7 → Snowflake latency KPI:
ingest (FHIR poll + HL7 parse) → bronze parquet → PPRL linkage → golden
records → quality gate (Great Expectations + custom checks) → Delta silver
→ Snowflake reporting layer.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.empty import EmptyOperator

DQ_MINIMUM_SCORE = 70  # facilities below this are quarantined, not loaded

default_args = {
    "owner": "data-platform",
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
    "sla": timedelta(minutes=5),
}


def _ingest_fhir(**ctx):
    from ingestion.fhir_r4_client import poll_to_ndjson
    for rt in ("Patient", "Encounter", "Observation"):
        poll_to_ndjson("https://fhir.org-a.example/baseR4", rt,
                       f"/data/landing/org_a_{rt.lower()}.ndjson")


def _ingest_hl7(**ctx):
    from pathlib import Path
    from ingestion.hl7v2_parser import parse
    from ingestion.fhir_to_parquet import records_to_parquet
    patients, observations = [], []
    for msg_file in Path("/data/landing/hl7").glob("*.hl7"):
        result = parse(msg_file.read_text(), source_org="org_b")
        if result["type"] == "ADT" and result.get("patient"):
            patients.append(result["patient"])
        elif result["type"] == "ORU":
            observations.extend(result["observations"])
    records_to_parquet(patients, "/data/bronze/org_b_patients.parquet")
    records_to_parquet(observations, "/data/bronze/org_b_observations.parquet")


def _normalize(**ctx):
    from ingestion.fhir_to_parquet import ndjson_to_parquet
    for rt in ("patient", "encounter", "observation"):
        ndjson_to_parquet(f"/data/landing/org_a_{rt}.ndjson",
                          f"/data/bronze/org_a_{rt}s.parquet",
                          rt.capitalize(), source_org="org_a")


def _link_patients(**ctx):
    import os
    import pandas as pd
    from linkage.bloom_filter_encoder import encode_dataframe
    from linkage.probabilistic_matcher import match
    from linkage.golden_record_builder import build_crosswalk, build_golden_records

    secret = os.environ["PPRL_SHARED_SECRET"].encode()
    org_a = pd.read_parquet("/data/bronze/org_a_patients.parquet")
    org_b = pd.read_parquet("/data/bronze/org_b_patients.parquet")
    matches = match(encode_dataframe(org_a, secret), encode_dataframe(org_b, secret))
    all_patients = pd.concat([org_a, org_b], ignore_index=True)
    crosswalk = build_crosswalk(matches, all_patients)
    crosswalk.to_parquet("/data/silver/crosswalk.parquet", index=False)
    build_golden_records(all_patients, crosswalk).to_parquet(
        "/data/silver/golden_patients.parquet", index=False)


def _quality_gate(**ctx):
    import pandas as pd
    from quality.dq_score_aggregator import facility_scores
    patients = pd.concat([pd.read_parquet(f"/data/bronze/org_{o}_patients.parquet")
                          for o in ("a", "b")])
    encounters = pd.read_parquet("/data/bronze/org_a_encounters.parquet")
    scores = facility_scores(patients, encounters)
    scores.to_parquet("/data/silver/dq_scores.parquet", index=False)
    return "load_silver" if (scores["dq_score"] >= DQ_MINIMUM_SCORE).all() else "quarantine"


def _load_silver(**ctx):
    import subprocess
    subprocess.run(["spark-submit", "pyspark/clinical_lakehouse_etl.py",
                    "--golden-parquet", "/data/silver/golden_patients.parquet",
                    "--crosswalk-parquet", "/data/silver/crosswalk.parquet",
                    "--encounters-parquet", "/data/bronze/org_a_encounters.parquet",
                    "--delta-root", "/data/delta"], check=True)


def _export_snowflake(**ctx):
    """COPY silver tables into the Snowflake reporting schema for Power BI."""
    import snowflake.connector, os
    conn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], warehouse="CLINICAL_WH",
        database="CLINICAL", schema="REPORTING")
    try:
        for table in ("DIM_PATIENT", "FACT_ENCOUNTER", "DQ_SCORES"):
            conn.cursor().execute(f"CALL REFRESH_{table}()")
    finally:
        conn.close()


with DAG(
    dag_id="clinical_fhir_lakehouse",
    start_date=datetime(2026, 1, 1),
    schedule="*/5 * * * *",
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["fhir", "hl7", "pprl", "lakehouse"],
) as dag:
    ingest_fhir = PythonOperator(task_id="ingest_fhir", python_callable=_ingest_fhir)
    ingest_hl7 = PythonOperator(task_id="ingest_hl7", python_callable=_ingest_hl7)
    normalize = PythonOperator(task_id="normalize_to_bronze", python_callable=_normalize)
    link = PythonOperator(task_id="privacy_preserving_linkage", python_callable=_link_patients)
    gate = BranchPythonOperator(task_id="quality_gate", python_callable=_quality_gate)
    load_silver = PythonOperator(task_id="load_silver", python_callable=_load_silver)
    quarantine = EmptyOperator(task_id="quarantine")
    export = PythonOperator(task_id="export_snowflake", python_callable=_export_snowflake)

    ingest_fhir >> normalize
    [normalize, ingest_hl7] >> link >> gate >> [load_silver, quarantine]
    load_silver >> export
