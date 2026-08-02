"""Normalize FHIR R4 JSON resources into flat Parquet schemas (bronze layer)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)


def flatten_patient(r: dict, source_org: str) -> dict:
    name = (r.get("name") or [{}])[0]
    address = (r.get("address") or [{}])[0]
    telecom = {t.get("system"): t.get("value") for t in r.get("telecom", [])}
    return {
        "source_org": source_org,
        "local_patient_id": r.get("id"),
        "family_name": name.get("family", ""),
        "given_name": " ".join(name.get("given", [])),
        "birth_date": r.get("birthDate"),
        "gender": r.get("gender"),
        "postal_code": address.get("postalCode", ""),
        "city": address.get("city", ""),
        "phone": telecom.get("phone", ""),
        "deceased": bool(r.get("deceasedBoolean") or r.get("deceasedDateTime")),
        "last_updated": r.get("meta", {}).get("lastUpdated"),
    }


def flatten_encounter(r: dict, source_org: str) -> dict:
    period = r.get("period", {})
    subject_ref = (r.get("subject", {}).get("reference") or "").split("/")[-1]
    return {
        "source_org": source_org,
        "encounter_id": r.get("id"),
        "local_patient_id": subject_ref,
        "status": r.get("status"),
        "encounter_class": r.get("class", {}).get("code"),
        "admit_ts": period.get("start"),
        "discharge_ts": period.get("end"),
        "last_updated": r.get("meta", {}).get("lastUpdated"),
    }


def flatten_observation(r: dict, source_org: str) -> dict:
    coding = (r.get("code", {}).get("coding") or [{}])[0]
    qty = r.get("valueQuantity", {})
    subject_ref = (r.get("subject", {}).get("reference") or "").split("/")[-1]
    return {
        "source_org": source_org,
        "observation_id": r.get("id"),
        "local_patient_id": subject_ref,
        "observation_code": coding.get("code"),
        "observation_display": coding.get("display"),
        "value": qty.get("value"),
        "unit": qty.get("unit"),
        "status": r.get("status"),
        "effective_ts": r.get("effectiveDateTime"),
        "last_updated": r.get("meta", {}).get("lastUpdated"),
    }


FLATTENERS = {
    "Patient": flatten_patient,
    "Encounter": flatten_encounter,
    "Observation": flatten_observation,
}


def ndjson_to_parquet(ndjson_path: str, out_path: str, resource_type: str,
                      source_org: str) -> int:
    """Convert a landing NDJSON file to a bronze Parquet file."""
    flattener = FLATTENERS[resource_type]
    rows = []
    with open(ndjson_path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(flattener(json.loads(line), source_org))
            except (json.JSONDecodeError, KeyError) as exc:
                logger.error("Bad record at %s:%d — %s", ndjson_path, line_no, exc)
    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Wrote %d rows → %s", len(df), out_path)
    return len(df)


def records_to_parquet(records: Iterable[dict], out_path: str) -> int:
    """Write already-normalized dicts (e.g. HL7 parser output) to Parquet."""
    df = pd.DataFrame(list(records))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)
