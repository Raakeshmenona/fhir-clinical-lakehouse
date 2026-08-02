"""Generate synthetic two-org patient data for the PPRL demo.

Org A and Org B each get ~500 patients; ~8% of Org B's patients are the
same people as Org A's, with realistic entry noise (typos, nicknames,
missing fields) — mirroring the real-world 8% duplicate rate KPI.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

try:
    from faker import Faker
    fake = Faker("en_IN")
except ImportError:
    fake = None

random.seed(42)
if fake:
    Faker.seed(42)

N_ORG_A = 500
N_ORG_B = 500
OVERLAP_RATE = 0.08

FIRST = ["Priya", "Rahul", "Ananya", "Vikram", "Sneha", "Arjun", "Kavya", "Rohan",
         "Meera", "Aditya", "Divya", "Karthik", "Pooja", "Sanjay", "Nisha", "Amit"]
LAST = ["Sharma", "Patel", "Reddy", "Iyer", "Nair", "Gupta", "Singh", "Rao",
        "Menon", "Joshi", "Kulkarni", "Das", "Bose", "Verma", "Pillai", "Chopra"]


def _person(i: int, org: str) -> dict:
    if fake:
        given, family = fake.first_name(), fake.last_name()
    else:
        given, family = random.choice(FIRST), random.choice(LAST)
    return {
        "source_org": org,
        "local_patient_id": f"{org.upper()}-{i:05d}",
        "given_name": given,
        "family_name": family,
        "birth_date": f"{random.randint(1935, 2020)}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        "gender": random.choice(["male", "female"]),
        "postal_code": f"{random.randint(110001, 999999)}",
        "city": fake.city() if fake else "Chennai",
        "phone": f"+91{random.randint(6000000000, 9999999999)}",
        "last_updated": f"2026-07-{random.randint(1,30):02d}T{random.randint(0,23):02d}:00:00Z",
    }


def _noisy_copy(rec: dict, i: int) -> dict:
    """Same person re-registered at org B with realistic entry noise."""
    out = dict(rec, source_org="org_b", local_patient_id=f"B-{i:05d}",
               _truth_id_a=rec["local_patient_id"])
    roll = random.random()
    if roll < 0.3:  # typo in name
        name = out["given_name"]
        if len(name) > 3:
            pos = random.randrange(1, len(name) - 1)
            out["given_name"] = name[:pos] + name[pos + 1:]
    elif roll < 0.5:  # missing postal code
        out["postal_code"] = ""
    elif roll < 0.6:  # different phone
        out["phone"] = f"+91{random.randint(6000000000, 9999999999)}"
    out["last_updated"] = f"2026-07-{random.randint(1,30):02d}T12:00:00Z"
    return out


def _encounters(patients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, p in patients.sample(frac=0.6, random_state=42).iterrows():
        day = random.randint(1, 25)
        los = random.randint(0, 10)
        admit = f"2026-07-{day:02d}T08:00:00Z"
        discharge = f"2026-07-{min(day + los, 30):02d}T17:00:00Z"
        if random.random() < 0.03:  # inject temporal violations for the DQ demo
            admit, discharge = discharge, admit
        rows.append({"source_org": p["source_org"], "encounter_id": f"E-{len(rows):06d}",
                     "local_patient_id": p["local_patient_id"], "status": "finished",
                     "encounter_class": random.choice(["IMP", "AMB", "EMER"]),
                     "admit_ts": admit, "discharge_ts": discharge,
                     "last_updated": discharge})
    return pd.DataFrame(rows)


def main(out_dir: str = None):
    out = Path(out_dir or Path(__file__).parent / "sample")
    out.mkdir(parents=True, exist_ok=True)

    org_a = [_person(i, "org_a") for i in range(N_ORG_A)]
    n_overlap = int(N_ORG_B * OVERLAP_RATE)
    overlap = [_noisy_copy(rec, i) for i, rec in enumerate(random.sample(org_a, n_overlap))]
    org_b = overlap + [_person(i, "org_b") for i in range(n_overlap, N_ORG_B)]
    for rec in org_b[n_overlap:]:
        rec["local_patient_id"] = rec["local_patient_id"].replace("ORG_B", "B")

    df_a, df_b = pd.DataFrame(org_a), pd.DataFrame(org_b)

    # ground truth for scoring the matcher, held out of the patient files
    truth = (df_b[df_b["_truth_id_a"].notna()][["_truth_id_a", "local_patient_id"]]
             .rename(columns={"_truth_id_a": "id_a", "local_patient_id": "id_b"}))
    df_b = df_b.drop(columns=["_truth_id_a"])

    # degrade org_b completeness a bit so DQ scores differ between facilities
    df_b.loc[df_b.sample(frac=0.15, random_state=1).index, "gender"] = None

    df_a.to_parquet(out / "patients_org_a.parquet", index=False)
    df_b.to_parquet(out / "patients_org_b.parquet", index=False)
    truth.to_parquet(out / "ground_truth_matches.parquet", index=False)
    _encounters(pd.concat([df_a, df_b])).to_parquet(out / "encounters.parquet", index=False)

    print(f"Wrote {len(df_a)} org_a patients, {len(df_b)} org_b patients "
          f"({n_overlap} true cross-org duplicates = "
          f"{100 * n_overlap / len(df_b):.0f}% of org_b) → {out}")
    return n_overlap


if __name__ == "__main__":
    main()
