"""Unit tests for encoding, matching, quality, and HL7 parsing."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.hl7v2_parser import parse, parse_adt, parse_oru  # noqa: E402
from linkage.bloom_filter_encoder import (  # noqa: E402
    dice_similarity, encode_dataframe, encode_record, normalize, qgrams)
from linkage.golden_record_builder import build_crosswalk, build_golden_records  # noqa: E402
from linkage.probabilistic_matcher import match  # noqa: E402
from quality.fhir_completeness_checker import completeness_score  # noqa: E402
from quality.temporal_consistency import check_encounters, violation_summary  # noqa: E402

SECRET = b"test-secret"

ADT = (
    "MSH|^~\\&|HIS|ORGA|LIS|ORGB|20260715103000||ADT^A01|MSG0001|P|2.5\r"
    "PID|1||A-00042||Sharma^Priya^K||19850312|F|||12 MG Road^^Chennai^TN^600001\r"
    "PV1|1|I|ICU^101^A|||||||||||||||V001|||||||||||||||||||||||||202607150900|202607181700\r"
)

ORU = (
    "MSH|^~\\&|LIS|ORGA|EHR|ORGB|20260715110000||ORU^R01|MSG0002|P|2.5\r"
    "PID|1||A-00042||Sharma^Priya\r"
    "OBX|1|NM|2160-0^Creatinine^LN||1.1|mg/dL|0.6-1.2|N|||F|||20260715104500\r"
    "OBX|2|NM|718-7^Hemoglobin^LN||9.4|g/dL|12-16|L|||F|||20260715104500\r"
)


# ------------------------------------------------------------------ HL7 tests
def test_parse_adt_extracts_demographics_and_encounter():
    rec = parse_adt(ADT, "org_a")
    assert rec["local_patient_id"] == "A-00042"
    assert rec["family_name"] == "Sharma"
    assert rec["given_name"] == "Priya"
    assert rec["birth_date"] == "1985-03-12"
    assert rec["message_type"] == "ADT^A01"


def test_parse_oru_yields_one_row_per_obx():
    obs = parse_oru(ORU, "org_a")
    assert len(obs) == 2
    assert obs[0]["observation_code"] == "2160-0"
    assert obs[1]["value"] == "9.4"
    assert obs[1]["abnormal_flag"] == "L"


def test_parse_dispatches_on_message_type():
    assert parse(ADT, "org_a")["type"] == "ADT"
    assert parse(ORU, "org_a")["type"] == "ORU"
    assert parse("MSH|^~\\&|A|B|C|D|20260101||XXX^Y1|1|P|2.5\r", "org_a")["type"] == "UNKNOWN"


def test_parser_survives_missing_segments():
    assert parse_adt("MSH|^~\\&|A|B\r", "org_a") is None


# -------------------------------------------------------------- Bloom filters
def test_normalize_strips_case_accents_punctuation():
    assert normalize("O'Brien-Smith") == "obriensmith"
    assert normalize("José") == "jose"


def test_qgrams_are_padded_bigrams():
    assert qgrams("ab") == ["_a", "ab", "b_"]


def test_encoding_is_deterministic_and_secret_dependent():
    rec = {"given_name": "Priya", "family_name": "Sharma",
           "birth_date": "1985-03-12", "postal_code": "600001"}
    a1 = encode_record(rec, SECRET)
    a2 = encode_record(rec, SECRET)
    other = encode_record(rec, b"different-secret")
    assert (a1 == a2).all()
    assert not (a1 == other).all()


def test_similar_names_score_higher_than_different_ones():
    base = {"given_name": "Priya", "family_name": "Sharma",
            "birth_date": "1985-03-12", "postal_code": "600001"}
    typo = dict(base, given_name="Prya")           # dropped character
    stranger = {"given_name": "Vikram", "family_name": "Reddy",
                "birth_date": "1972-11-02", "postal_code": "110044"}

    import numpy as np
    pack = lambda r: np.packbits(encode_record(r, SECRET)).tobytes()  # noqa: E731
    assert dice_similarity(pack(base), pack(typo)) > 0.85
    assert dice_similarity(pack(base), pack(stranger)) < 0.5


def test_encoded_frame_contains_no_raw_pii():
    df = pd.DataFrame([{"source_org": "org_a", "local_patient_id": "A-1",
                        "given_name": "Priya", "family_name": "Sharma",
                        "birth_date": "1985-03-12", "postal_code": "600001"}])
    enc = encode_dataframe(df, SECRET)
    assert set(enc.columns) == {"source_org", "local_patient_id", "clk", "clk_popcount"}
    blob = enc["clk"].iloc[0]
    assert b"Priya" not in blob and b"Sharma" not in blob


# -------------------------------------------------------------------- matching
def _two_org_frame():
    a = pd.DataFrame([
        {"source_org": "org_a", "local_patient_id": "A-1", "given_name": "Priya",
         "family_name": "Sharma", "birth_date": "1985-03-12", "postal_code": "600001"},
        {"source_org": "org_a", "local_patient_id": "A-2", "given_name": "Vikram",
         "family_name": "Reddy", "birth_date": "1972-11-02", "postal_code": "110044"},
    ])
    b = pd.DataFrame([
        {"source_org": "org_b", "local_patient_id": "B-1", "given_name": "Priya",
         "family_name": "Sharma", "birth_date": "1985-03-12", "postal_code": "600001"},
        {"source_org": "org_b", "local_patient_id": "B-2", "given_name": "Anita",
         "family_name": "Menon", "birth_date": "1990-01-01", "postal_code": "560034"},
    ])
    return a, b


def test_match_finds_true_duplicate_only():
    a, b = _two_org_frame()
    result = match(encode_dataframe(a, SECRET), encode_dataframe(b, SECRET))
    matched = result[result["decision"] == "match"]
    assert len(matched) == 1
    assert matched.iloc[0]["id_a"] == "A-1" and matched.iloc[0]["id_b"] == "B-1"


def test_match_enforces_one_to_one():
    a, b = _two_org_frame()
    result = match(encode_dataframe(a, SECRET), encode_dataframe(b, SECRET))
    assert result["id_a"].is_unique and result["id_b"].is_unique


# ------------------------------------------------------------ golden records
def test_crosswalk_collapses_matched_pair():
    a, b = _two_org_frame()
    all_p = pd.concat([a, b], ignore_index=True)
    matches = match(encode_dataframe(a, SECRET), encode_dataframe(b, SECRET))
    cw = build_crosswalk(matches, all_p)
    assert len(cw) == 4
    assert cw["enterprise_patient_id"].nunique() == 3  # 4 records, 1 duplicate pair
    linked = cw[cw["local_patient_id"].isin(["A-1", "B-1"])]
    assert linked["enterprise_patient_id"].nunique() == 1


def test_golden_record_survivorship_prefers_freshest_non_null():
    all_p = pd.DataFrame([
        {"source_org": "org_a", "local_patient_id": "A-1", "given_name": "Priya",
         "family_name": "Sharma", "birth_date": "1985-03-12", "gender": None,
         "postal_code": "600001", "last_updated": "2026-01-01T00:00:00Z"},
        {"source_org": "org_b", "local_patient_id": "B-1", "given_name": "Priya",
         "family_name": "Sharma", "birth_date": "1985-03-12", "gender": "female",
         "postal_code": "", "last_updated": "2026-07-01T00:00:00Z"},
    ])
    cw = pd.DataFrame([
        {"source_org": "org_a", "local_patient_id": "A-1",
         "enterprise_patient_id": "EPI-x", "cluster_size": 2},
        {"source_org": "org_b", "local_patient_id": "B-1",
         "enterprise_patient_id": "EPI-x", "cluster_size": 2},
    ])
    golden = build_golden_records(all_p, cw)
    assert len(golden) == 1
    row = golden.iloc[0]
    assert row["gender"] == "female"        # freshest non-null wins
    assert row["postal_code"] == "600001"   # blank at org_b skipped
    assert row["source_record_count"] == 2


# --------------------------------------------------------------------- quality
def test_completeness_penalizes_missing_required_fields():
    df = pd.DataFrame([
        {"source_org": "org_a", "local_patient_id": "1", "family_name": "A",
         "given_name": "B", "birth_date": "1990-01-01", "gender": "male",
         "postal_code": "600001", "phone": "+911"},
        {"source_org": "org_a", "local_patient_id": "2", "family_name": "C",
         "given_name": "D", "birth_date": None, "gender": None,
         "postal_code": "", "phone": ""},
    ])
    scores = completeness_score(df, "patient")
    overall = scores[scores["field"] == "_overall"]["completeness_pct"].iloc[0]
    assert 0 < overall < 100
    birth = scores[scores["field"] == "birth_date"]["completeness_pct"].iloc[0]
    assert birth == 50.0


def test_temporal_check_flags_discharge_before_admit():
    enc = pd.DataFrame([
        {"source_org": "org_a", "local_patient_id": "1", "encounter_id": "E1",
         "admit_ts": "2026-07-10T08:00:00Z", "discharge_ts": "2026-07-12T17:00:00Z"},
        {"source_org": "org_a", "local_patient_id": "2", "encounter_id": "E2",
         "admit_ts": "2026-07-12T08:00:00Z", "discharge_ts": "2026-07-10T17:00:00Z"},
    ])
    checked = check_encounters(enc)
    assert checked["v_discharge_before_admit"].tolist() == [False, True]
    summary = violation_summary(checked)
    row = summary[summary["check"] == "v_discharge_before_admit"].iloc[0]
    assert row["violation_count"] == 1 and row["violation_pct"] == 50.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
