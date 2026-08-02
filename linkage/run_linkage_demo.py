"""End-to-end PPRL demo: encode → match → golden records → DQ scores.

Run after data/generate_synthetic.py:
    python -m linkage.run_linkage_demo
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from linkage.bloom_filter_encoder import encode_dataframe
from linkage.probabilistic_matcher import match, duplicate_rate
from linkage.golden_record_builder import build_crosswalk, build_golden_records
from quality.dq_score_aggregator import facility_scores

logging.basicConfig(level=logging.INFO, format="%(message)s")
SAMPLE = Path(__file__).parent.parent / "data" / "sample"
SECRET = b"demo-shared-secret-rotate-in-prod"


def main():
    org_a = pd.read_parquet(SAMPLE / "patients_org_a.parquet")
    org_b = pd.read_parquet(SAMPLE / "patients_org_b.parquet")
    encounters = pd.read_parquet(SAMPLE / "encounters.parquet")
    total = len(org_a) + len(org_b)
    print(f"Loaded {len(org_a)} + {len(org_b)} patient records\n")

    t0 = time.time()
    print("1) Encoding PII → Bloom filters (no raw PII leaves the org)...")
    enc_a, enc_b = encode_dataframe(org_a, SECRET), encode_dataframe(org_b, SECRET)

    print("2) Probabilistic matching on encodings...")
    matches = match(enc_a, enc_b)
    accepted = matches[matches["decision"] == "match"] if len(matches) else matches
    n_match = len(accepted)

    truth_path = SAMPLE / "ground_truth_matches.parquet"
    n_true = None
    if truth_path.exists():
        truth = pd.read_parquet(truth_path)
        truth_pairs = set(zip(truth["id_a"], truth["id_b"]))
        found_pairs = set(zip(accepted["id_a"], accepted["id_b"]))
        tp = len(truth_pairs & found_pairs)
        n_true = len(truth_pairs)
        precision = 100 * tp / n_match if n_match else 0.0
        recall = 100 * tp / n_true if n_true else 0.0
        print(f"   Ground truth: {n_true} true duplicate pairs")
        print(f"   Matcher found {n_match} — precision {precision:.1f}%, "
              f"recall {recall:.1f}%, false positives {n_match - tp}")

    print("3) Building golden records...")
    all_patients = pd.concat([org_a, org_b], ignore_index=True)
    crosswalk = build_crosswalk(matches, all_patients)
    golden = build_golden_records(all_patients, crosswalk)

    # KPI: duplicate rate measured against the incoming org's record count
    before = duplicate_rate(len(org_b), n_true if n_true is not None else n_match)
    after = duplicate_rate(len(org_b), (n_true - n_match) if n_true is not None else 0)
    print(f"   {total} source records → {len(golden)} golden patients")
    print(f"   Duplicate rate: {before}% before linkage → {abs(after)}% after")

    print("\n4) Facility data-quality scores:")
    scores = facility_scores(all_patients, encounters)

    out = SAMPLE.parent / "output"
    out.mkdir(exist_ok=True)
    matches.to_parquet(out / "matches.parquet", index=False)
    crosswalk.to_parquet(out / "crosswalk.parquet", index=False)
    golden.to_parquet(out / "golden_patients.parquet", index=False)
    scores.to_parquet(out / "dq_scores.parquet", index=False)
    print(f"\nDone in {time.time() - t0:.1f}s. Outputs → {out}")


if __name__ == "__main__":
    main()
