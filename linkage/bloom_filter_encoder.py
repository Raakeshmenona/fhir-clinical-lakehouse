"""Privacy-preserving PII encoding via Cryptographic Long-term Keys (CLKs).

Each PII field is split into character q-grams, and each q-gram is hashed
into a fixed-length Bloom filter using k HMAC-SHA256 hash functions keyed
with an org-shared secret. Only the resulting bit vectors are transmitted —
raw PII never crosses the trust boundary. Matching orgs compute Dice
similarity between bit vectors to find candidate identity matches.

Reference: Schnell, Bachteler & Reiher (2009), "Privacy-preserving record
linkage using Bloom filters."
"""
from __future__ import annotations

import hashlib
import hmac
import unicodedata

import numpy as np
import pandas as pd

# m and k are tuned together: a composite CLK holds ~40 q-grams across four
# fields, so k=8 over 2048 bits keeps the filter ~15% full. Over-saturated
# filters (high k, small m) make unrelated records look similar under Dice.
BLOOM_BITS = 2048      # filter length (m)
NUM_HASHES = 8         # hash functions per q-gram (k)
QGRAM_SIZE = 2         # bigrams


def normalize(value: str) -> str:
    """Casefold, strip accents/punctuation — critical for cross-org consistency."""
    if not value:
        return ""
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(c for c in value if not unicodedata.combining(c))
    return "".join(c for c in value.lower() if c.isalnum())


def qgrams(value: str, q: int = QGRAM_SIZE) -> list[str]:
    padded = f"_{normalize(value)}_"
    if len(padded) < q:
        return []
    return [padded[i:i + q] for i in range(len(padded) - q + 1)]


def encode_field(value: str, secret: bytes, bits: int = BLOOM_BITS,
                 k: int = NUM_HASHES) -> np.ndarray:
    """Encode one PII value into a Bloom filter bit vector."""
    bloom = np.zeros(bits, dtype=np.uint8)
    for gram in qgrams(value):
        digest = hmac.new(secret, gram.encode(), hashlib.sha256).digest()
        # double hashing: g_i = h1 + i*h2 (Kirsch–Mitzenmacher)
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1
        for i in range(k):
            bloom[(h1 + i * h2) % bits] = 1
    return bloom


def encode_record(record: dict, secret: bytes,
                  fields: tuple[str, ...] = ("given_name", "family_name",
                                             "birth_date", "postal_code")) -> np.ndarray:
    """Composite CLK: q-grams from all PII fields folded into one filter."""
    bloom = np.zeros(BLOOM_BITS, dtype=np.uint8)
    for field in fields:
        # field-salted secret prevents cross-field q-gram collisions
        field_secret = hmac.new(secret, field.encode(), hashlib.sha256).digest()
        bloom |= encode_field(str(record.get(field) or ""), field_secret)
    return bloom


def encode_dataframe(df: pd.DataFrame, secret: bytes) -> pd.DataFrame:
    """Return a privacy-safe frame: local id + packed CLK. No raw PII."""
    clks = np.stack([encode_record(row, secret) for row in df.to_dict("records")])
    return pd.DataFrame({
        "source_org": df["source_org"].values,
        "local_patient_id": df["local_patient_id"].values,
        "clk": [np.packbits(v).tobytes() for v in clks],
        "clk_popcount": clks.sum(axis=1),
    })


def dice_similarity(clk_a: bytes, clk_b: bytes) -> float:
    a = np.unpackbits(np.frombuffer(clk_a, dtype=np.uint8))
    b = np.unpackbits(np.frombuffer(clk_b, dtype=np.uint8))
    inter = int(np.sum(a & b))
    total = int(a.sum() + b.sum())
    return 2 * inter / total if total else 0.0
