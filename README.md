# FHIR-Native Clinical Data Lakehouse with Automated Quality Scoring

A Python-first healthcare data lakehouse that ingests HL7 v2 and FHIR R4 feeds,
performs **privacy-preserving patient record linkage** (Bloom-filter encoded PII —
no raw identifiers ever leave the source org), lands clean data in Delta Lake,
and surfaces per-facility data-quality scores and clinical KPIs.

## The Problem

Hospitals run on HL7 v2 pipes and FHIR R4 APIs that don't talk to each other.
A patient admitted at two hospitals has two unlinked records → duplicate tests,
missed drug interactions, ~$1,200 average waste per duplicate encounter (AHIMA).
Cross-org identity resolution without sharing raw PII is the unsolved piece —
this project solves it with Bloom-filter privacy-preserving record linkage (PPRL).

## Architecture

```
HL7 v2 feeds ──► hl7v2_parser ──┐
                                ├──► fhir_to_parquet ──► Bronze (Parquet)
FHIR R4 APIs ──► fhir_r4_client ┘                            │
                                                             ▼
        bloom_filter_encoder ──► probabilistic_matcher ──► golden_record_builder
                                                             │
                                                             ▼
        Great Expectations + FHIR quality checks ──► Silver (Delta, SCD2)
                                                             │
                                                             ▼
                    Snowflake reporting layer ──► Power BI dashboards
```

Orchestrated end-to-end by Airflow (`airflow_dags/clinical_pipeline_dag.py`).

## Project Layout

| Path | Purpose |
|---|---|
| `ingestion/fhir_r4_client.py` | Incremental FHIR REST polling (Patient, Encounter, Observation) |
| `ingestion/hl7v2_parser.py` | HL7apy ADT/ORU parsing → normalized dicts |
| `ingestion/fhir_to_parquet.py` | FHIR JSON → flat Parquet schemas |
| `linkage/bloom_filter_encoder.py` | PII → q-gram Bloom filter tokens (CLK) |
| `linkage/probabilistic_matcher.py` | recordlinkage blocking + Dice-similarity matching |
| `linkage/golden_record_builder.py` | Merge matched clusters → golden patient records |
| `quality/fhir_completeness_checker.py` | Required-field completeness per resource |
| `quality/temporal_consistency.py` | Admit < discharge, birth < death, future-date checks |
| `quality/dq_score_aggregator.py` | Weighted 0–100 facility quality score |
| `quality/great_expectations_suite.py` | GE expectation suites (with a no-dependency fallback) |
| `pyspark/clinical_lakehouse_etl.py` | Delta Lake writes, SCD Type 2 patient dimension |
| `airflow_dags/clinical_pipeline_dag.py` | End-to-end DAG |
| `snowflake/reporting_layer.sql` | Reporting DDL + KPI views for Power BI |
| `powerbi/README.md` | Data model, page layouts, DAX measures |
| `data/generate_synthetic.py` | Synthetic two-org patients + encounters for local demo |
| `linkage/run_linkage_demo.py` | End-to-end runnable demo with precision/recall scoring |
| `tests/test_pipeline.py` | Unit tests (15) |

## Quickstart (local, no Databricks/Snowflake needed)

```bash
pip install -r requirements.txt
python data/generate_synthetic.py            # creates data/sample/*
python -m linkage.run_linkage_demo           # end-to-end PPRL demo
python -m quality.dq_score_aggregator data/sample/patients_org_a.parquet
```

## KPIs Demonstrated

Measured on the synthetic two-org dataset (500 + 500 patients, 40 planted
cross-org duplicates with realistic entry noise — typos, dropped fields,
changed phone numbers). Reproduce with `python -m linkage.run_linkage_demo`:

| KPI | Target | Measured |
|---|---|---|
| Patient duplicate rate | 8% → < 0.5% | **8.0% → 0.2%** |
| Match precision | no false merges | **100.0%** (0 false positives) |
| Match recall | — | **97.5%** (39/40 found) |
| DQ score, org_a / org_b | automated | **99.7 (A) / 98.9 (B)** |
| End-to-end runtime | < 5 min | **~16 s** for 1,000 records |

Merging the wrong two patients is clinically dangerous, so the matcher is
tuned for precision: pairs scoring 0.75–0.85 land in a clerical-review band
rather than auto-merging. The one missed duplicate is that trade-off — it
stays a separate record instead of becoming a bad merge.

The `_uniqueness_` component reads 100% because the generator plants
duplicates only *across* orgs, never within one — exactly the case a
single-hospital MDM tool cannot catch and this pipeline can.

## Testing

```bash
python -m pytest tests/ -v
```

15 tests cover HL7 ADT/ORU parsing, Bloom encoding determinism and
secret-dependence, the "no raw PII in the encoded frame" privacy invariant,
one-to-one match enforcement, survivorship rules, and temporal violations.

## Privacy Model

PII fields (name, DOB, SSN fragments) are encoded at the **source org** into
cryptographic Bloom filters (CLKs) with an org-shared HMAC secret. Only the
bit vectors cross the trust boundary; matching happens on Dice similarity of
the encodings. Raw PII is never transmitted or stored centrally.
"# fhir-clinical-lakehouse" 
