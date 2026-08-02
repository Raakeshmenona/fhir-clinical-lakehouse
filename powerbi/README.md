# Power BI Reporting Layer

Connect Power BI Desktop to Snowflake (`CLINICAL.REPORTING`) using **DirectQuery**
for the KPI cards and **Import** for the journey visuals.

## Data Model

```
DIM_PATIENT (enterprise_patient_id, is_current = TRUE)
     │ 1..*
FACT_ENCOUNTER (enterprise_patient_id, source_org, admit_ts, discharge_ts)
     │ *..1
DIM_FACILITY (source_org)

DQ_SCORES (source_org) ──► DIM_FACILITY
```

Filter `DIM_PATIENT` to `is_current = TRUE` in the model view — the table is
SCD Type 2, so unfiltered joins fan out historical versions.

## Page 1 — Executive Scorecard

| Visual | Source |
|---|---|
| KPI card: duplicate rate | `VW_DUPLICATE_RATE.duplicate_rate_pct` |
| KPI card: estimated waste avoided (USD) | `VW_DUPLICATE_RATE.estimated_waste_usd` |
| Gauge: mean DQ score | `VW_DQ_SCORECARD.dq_score` |
| Bar: DQ score by facility, colored by grade | `VW_DQ_SCORECARD` |
| Line: pipeline latency vs. 5-min SLA | `VW_PIPELINE_LATENCY` |

## Page 2 — Patient Journey

Sankey or timeline over `VW_PATIENT_JOURNEY`, sliced by `facilities_visited > 1`
to show only patients whose record was reunified across organizations —
the visual that makes the linkage value legible to a clinical audience.

## Page 3 — Quality Detail

Matrix of facility × field completeness, drilling into the per-field rows
emitted by `quality/fhir_completeness_checker.py`, with a violations table
from `temporal_consistency.violation_summary`.

## Key DAX

```dax
Duplicate Rate % =
VAR SourceRecords = SUM ( DIM_PATIENT[source_record_count] )
VAR Golden        = DISTINCTCOUNT ( DIM_PATIENT[enterprise_patient_id] )
RETURN DIVIDE ( SourceRecords - Golden, SourceRecords ) * 100

Waste Avoided USD =
( SUM ( DIM_PATIENT[source_record_count] )
  - DISTINCTCOUNT ( DIM_PATIENT[enterprise_patient_id] ) ) * 1200

Avg Length of Stay =
AVERAGEX (
    FILTER ( FACT_ENCOUNTER, NOT ISBLANK ( FACT_ENCOUNTER[discharge_ts] ) ),
    DATEDIFF ( FACT_ENCOUNTER[admit_ts], FACT_ENCOUNTER[discharge_ts], DAY )
)

Facilities Visited =
DISTINCTCOUNT ( FACT_ENCOUNTER[source_org] )

SLA Compliance % =
DIVIDE (
    CALCULATE ( COUNTROWS ( FACT_ENCOUNTER ),
                FACT_ENCOUNTER[latency_sec] <= 300 ),
    COUNTROWS ( FACT_ENCOUNTER )
) * 100
```

The $1,200 constant is the AHIMA-cited average waste per duplicate encounter;
keep it in a one-row `PARAMETERS` table if finance wants to tune it.
