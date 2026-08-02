"""HL7 v2 ADT/ORU message parsing with HL7apy.

Parses raw pipe-delimited HL7 v2.x messages into normalized dicts aligned
with the FHIR-flattened Parquet schema, so both feeds converge downstream.
Falls back to a minimal manual parser if hl7apy is unavailable or the
message is non-conformant (real-world HL7 frequently is).
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

try:
    from hl7apy.parser import parse_message
    HAVE_HL7APY = True
except ImportError:
    HAVE_HL7APY = False

logger = logging.getLogger(__name__)


def _hl7_ts(value: str) -> Optional[str]:
    """HL7 TS (YYYYMMDD[HHMMSS]) → ISO-8601 string."""
    value = (value or "").strip()
    for fmt in ("%Y%m%d%H%M%S", "%Y%m%d%H%M", "%Y%m%d"):
        try:
            return datetime.strptime(value[:14], fmt).isoformat()
        except ValueError:
            continue
    return None


def _split(msg: str):
    segments = {}
    for line in msg.replace("\r\n", "\r").replace("\n", "\r").split("\r"):
        if not line.strip():
            continue
        fields = line.split("|")
        segments.setdefault(fields[0], []).append(fields)
    return segments


def parse_adt(raw: str, source_org: str) -> Optional[dict]:
    """ADT^A01/A03/A08 → patient + encounter dict."""
    segs = _split(raw)
    if "MSH" not in segs or "PID" not in segs:
        logger.error("ADT missing MSH/PID segment")
        return None
    msh, pid = segs["MSH"][0], segs["PID"][0]
    pv1 = segs.get("PV1", [[None] * 46])[0]

    def f(seg, i, comp=0):
        try:
            val = seg[i] or ""
            return val.split("^")[comp] if "^" in val else (val if comp == 0 else "")
        except (IndexError, TypeError):
            return ""

    record = {
        "source_org": source_org,
        "message_type": (msh[8] if len(msh) > 8 else "").strip(),  # keep ADT^A01 intact
        "message_ts": _hl7_ts(f(msh, 6)),
        "local_patient_id": f(pid, 3),
        "family_name": f(pid, 5, 0),
        "given_name": f(pid, 5, 1) or (pid[5].split("^")[1] if len(pid) > 5 and "^" in pid[5] else ""),
        "birth_date": _hl7_ts(f(pid, 7)),
        "gender": f(pid, 8).lower() or None,
        "postal_code": f(pid, 11, 5) if len(pid) > 11 else "",
        "encounter_class": f(pv1, 2),
        "admit_ts": _hl7_ts(f(pv1, 44)) if len(pv1) > 44 else None,
        "discharge_ts": _hl7_ts(f(pv1, 45)) if len(pv1) > 45 else None,
    }
    if record["birth_date"]:
        record["birth_date"] = record["birth_date"][:10]
    return record


def parse_oru(raw: str, source_org: str) -> list[dict]:
    """ORU^R01 → list of observation dicts (one per OBX)."""
    segs = _split(raw)
    if "MSH" not in segs or "PID" not in segs:
        return []
    pid = segs["PID"][0]
    local_pid = pid[3] if len(pid) > 3 else ""
    results = []
    for obx in segs.get("OBX", []):
        try:
            code_parts = (obx[3] or "").split("^")
            results.append({
                "source_org": source_org,
                "local_patient_id": local_pid,
                "observation_code": code_parts[0],
                "observation_display": code_parts[1] if len(code_parts) > 1 else "",
                "value": obx[5] if len(obx) > 5 else None,
                "unit": (obx[6] or "").split("^")[0] if len(obx) > 6 else None,
                "abnormal_flag": obx[8] if len(obx) > 8 else None,
                "effective_ts": _hl7_ts(obx[14]) if len(obx) > 14 else None,
            })
        except IndexError:
            logger.warning("Skipping malformed OBX segment")
    return results


def parse(raw: str, source_org: str) -> dict:
    """Dispatch on message type. Returns {'type', 'patient'|'observations'}."""
    if HAVE_HL7APY:
        try:  # strict validation pass; fall through to lenient parse either way
            parse_message(raw.replace("\n", "\r"), find_groups=False)
        except Exception as exc:
            logger.debug("hl7apy strict parse failed (%s); using lenient parser", exc)
    msg_type = _split(raw).get("MSH", [[""] * 9])[0][8] if "MSH" in _split(raw) else ""
    if msg_type.startswith("ADT"):
        return {"type": "ADT", "patient": parse_adt(raw, source_org)}
    if msg_type.startswith("ORU"):
        return {"type": "ORU", "observations": parse_oru(raw, source_org)}
    logger.error("Unsupported message type: %s", msg_type)
    return {"type": "UNKNOWN"}
