-- Snowflake clinical reporting layer consumed by Power BI.
-- Loaded from Delta silver tables by the Airflow export task.

CREATE DATABASE IF NOT EXISTS CLINICAL;
CREATE SCHEMA IF NOT EXISTS CLINICAL.REPORTING;
USE SCHEMA CLINICAL.REPORTING;

-- ---------------------------------------------------------------- dimensions
CREATE TABLE IF NOT EXISTS DIM_PATIENT (
    enterprise_patient_id  VARCHAR(32)  NOT NULL,
    family_name            VARCHAR(200),
    given_name             VARCHAR(200),
    birth_date             DATE,
    gender                 VARCHAR(16),
    postal_code            VARCHAR(16),
    city                   VARCHAR(120),
    source_orgs            VARCHAR(500),
    source_record_count    NUMBER(5),
    effective_from         TIMESTAMP_NTZ NOT NULL,
    effective_to           TIMESTAMP_NTZ,
    is_current             BOOLEAN       NOT NULL
);

CREATE TABLE IF NOT EXISTS DIM_FACILITY (
    source_org   VARCHAR(64) PRIMARY KEY,
    facility_name VARCHAR(200),
    region       VARCHAR(120),
    feed_type    VARCHAR(16)   -- 'FHIR' | 'HL7v2'
);

-- -------------------------------------------------------------------- facts
CREATE TABLE IF NOT EXISTS FACT_ENCOUNTER (
    encounter_id           VARCHAR(64) NOT NULL,
    enterprise_patient_id  VARCHAR(32),
    source_org             VARCHAR(64),
    encounter_class        VARCHAR(16),
    status                 VARCHAR(32),
    admit_ts               TIMESTAMP_NTZ,
    discharge_ts           TIMESTAMP_NTZ,
    length_of_stay_days    NUMBER(6,2),
    ingested_at            TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

CREATE TABLE IF NOT EXISTS DQ_SCORES (
    source_org        VARCHAR(64),
    completeness      NUMBER(5,2),
    temporal_validity NUMBER(5,2),
    uniqueness        NUMBER(5,2),
    dq_score          NUMBER(5,1),
    grade             VARCHAR(2),
    scored_at         TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

-- ------------------------------------------------------- Power BI KPI views
CREATE OR REPLACE VIEW VW_DUPLICATE_RATE AS
SELECT
    COUNT(*)                                              AS source_records,
    COUNT(DISTINCT enterprise_patient_id)                 AS golden_patients,
    ROUND(100.0 * (COUNT(*) - COUNT(DISTINCT enterprise_patient_id))
          / NULLIF(COUNT(*), 0), 2)                       AS duplicate_rate_pct,
    (COUNT(*) - COUNT(DISTINCT enterprise_patient_id)) * 1200
                                                          AS estimated_waste_usd
FROM DIM_PATIENT
WHERE is_current;

CREATE OR REPLACE VIEW VW_PATIENT_JOURNEY AS
SELECT
    p.enterprise_patient_id,
    p.given_name, p.family_name, p.birth_date,
    e.source_org, e.encounter_class, e.admit_ts, e.discharge_ts,
    DATEDIFF('day', e.admit_ts, e.discharge_ts)           AS los_days,
    ROW_NUMBER() OVER (PARTITION BY p.enterprise_patient_id
                       ORDER BY e.admit_ts)               AS encounter_seq,
    COUNT(*)     OVER (PARTITION BY p.enterprise_patient_id) AS total_encounters,
    COUNT(DISTINCT e.source_org)
                 OVER (PARTITION BY p.enterprise_patient_id) AS facilities_visited
FROM DIM_PATIENT p
JOIN FACT_ENCOUNTER e ON e.enterprise_patient_id = p.enterprise_patient_id
WHERE p.is_current;

CREATE OR REPLACE VIEW VW_CROSS_FACILITY_PATIENTS AS
SELECT enterprise_patient_id, given_name, family_name, source_orgs, source_record_count
FROM DIM_PATIENT
WHERE is_current AND source_record_count > 1;

CREATE OR REPLACE VIEW VW_DQ_SCORECARD AS
SELECT d.*, f.facility_name, f.region, f.feed_type,
       RANK() OVER (ORDER BY d.dq_score DESC) AS facility_rank
FROM DQ_SCORES d
LEFT JOIN DIM_FACILITY f USING (source_org);

CREATE OR REPLACE VIEW VW_PIPELINE_LATENCY AS
SELECT source_org,
       AVG(DATEDIFF('second', discharge_ts, ingested_at)) AS avg_latency_sec,
       MAX(DATEDIFF('second', discharge_ts, ingested_at)) AS max_latency_sec,
       SUM(CASE WHEN DATEDIFF('second', discharge_ts, ingested_at) <= 300
                THEN 1 ELSE 0 END) * 100.0 / COUNT(*)     AS pct_within_sla
FROM FACT_ENCOUNTER
GROUP BY source_org;
