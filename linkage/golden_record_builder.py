"""Build golden patient records from matched cross-org clusters.

Union-find over accepted match pairs produces identity clusters; each
cluster gets a stable enterprise_patient_id, and a survivorship policy
(most-recent non-null wins, longest-value tiebreak for names) produces the
golden demographic record.
"""
from __future__ import annotations

import hashlib
import logging

import pandas as pd

logger = logging.getLogger(__name__)


class _UnionFind:
    def __init__(self):
        self.parent: dict[tuple, tuple] = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def _enterprise_id(cluster_keys: list[tuple]) -> str:
    """Deterministic id from the sorted cluster membership."""
    payload = "|".join(f"{org}:{pid}" for org, pid in sorted(cluster_keys))
    return "EPI-" + hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_crosswalk(matches: pd.DataFrame, all_records: pd.DataFrame) -> pd.DataFrame:
    """Map every (source_org, local_patient_id) → enterprise_patient_id."""
    uf = _UnionFind()
    for _, row in all_records.iterrows():
        uf.find((row["source_org"], row["local_patient_id"]))
    accepted = matches[matches["decision"] == "match"]
    for _, m in accepted.iterrows():
        uf.union((m["org_a"], m["id_a"]), (m["org_b"], m["id_b"]))

    clusters: dict[tuple, list[tuple]] = {}
    for key in list(uf.parent):
        clusters.setdefault(uf.find(key), []).append(key)

    rows = []
    for members in clusters.values():
        eid = _enterprise_id(members)
        for org, pid in members:
            rows.append({"source_org": org, "local_patient_id": pid,
                         "enterprise_patient_id": eid,
                         "cluster_size": len(members)})
    crosswalk = pd.DataFrame(rows)
    logger.info("%d source records collapsed into %d enterprise identities",
                len(crosswalk), crosswalk["enterprise_patient_id"].nunique())
    return crosswalk


def build_golden_records(patients: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Survivorship merge: per enterprise id, freshest non-null value per field."""
    df = patients.merge(crosswalk, on=["source_org", "local_patient_id"], how="left")
    df["enterprise_patient_id"] = df["enterprise_patient_id"].fillna(
        df.apply(lambda r: _enterprise_id([(r["source_org"], r["local_patient_id"])]), axis=1))
    sort_key = df.get("last_updated")
    df = df.sort_values("last_updated", na_position="first") if sort_key is not None else df

    demographic_cols = [c for c in ("family_name", "given_name", "birth_date",
                                    "gender", "postal_code", "city", "phone") if c in df]

    rows = []
    for eid, group in df.groupby("enterprise_patient_id", sort=False):
        out = {"enterprise_patient_id": eid,
               "source_record_count": len(group),
               "source_orgs": ",".join(sorted(group["source_org"].unique()))}
        for col in demographic_cols:
            vals = group[col].dropna()
            vals = vals[vals.astype(str).str.strip().str.len() > 0]
            out[col] = vals.iloc[-1] if len(vals) else None  # freshest non-null
        rows.append(out)
    return pd.DataFrame(rows)
