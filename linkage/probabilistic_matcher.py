"""Probabilistic cross-org patient matching on Bloom-filter encodings.

Blocking on CLK popcount buckets (records with wildly different popcounts
can't be similar) keeps comparisons tractable; Dice similarity on the bit
vectors provides the match score. Thresholds follow Fellegi–Sunter style
upper/lower cutoffs with a clerical-review band in between.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .bloom_filter_encoder import dice_similarity

logger = logging.getLogger(__name__)

MATCH_THRESHOLD = 0.85     # auto-match above this
REVIEW_THRESHOLD = 0.75    # clerical review band [REVIEW, MATCH)
POPCOUNT_BUCKET = 40       # blocking granularity


def _blocks(df: pd.DataFrame) -> pd.Series:
    return (df["clk_popcount"] // POPCOUNT_BUCKET).astype(int)


def match(df_a: pd.DataFrame, df_b: pd.DataFrame,
          match_threshold: float = MATCH_THRESHOLD,
          review_threshold: float = REVIEW_THRESHOLD) -> pd.DataFrame:
    """Compare encoded frames from two orgs.

    Returns a frame of candidate pairs with columns:
    id_a, org_a, id_b, org_b, score, decision ∈ {match, review}.
    """
    df_a = df_a.assign(_block=_blocks(df_a)).reset_index(drop=True)
    df_b = df_b.assign(_block=_blocks(df_b)).reset_index(drop=True)

    pairs = []
    b_by_block: dict[int, pd.DataFrame] = {k: g for k, g in df_b.groupby("_block")}
    for _, row_a in df_a.iterrows():
        # compare against same and adjacent popcount buckets
        for blk in (row_a["_block"] - 1, row_a["_block"], row_a["_block"] + 1):
            for _, row_b in b_by_block.get(blk, pd.DataFrame()).iterrows():
                score = dice_similarity(row_a["clk"], row_b["clk"])
                if score >= review_threshold:
                    pairs.append({
                        "id_a": row_a["local_patient_id"], "org_a": row_a["source_org"],
                        "id_b": row_b["local_patient_id"], "org_b": row_b["source_org"],
                        "score": round(score, 4),
                        "decision": "match" if score >= match_threshold else "review",
                    })
    result = pd.DataFrame(pairs, columns=["id_a", "org_a", "id_b", "org_b", "score", "decision"])
    # one-to-one constraint: keep each record's best-scoring pair
    if not result.empty:
        result = (result.sort_values("score", ascending=False)
                        .drop_duplicates(subset=["org_a", "id_a"])
                        .drop_duplicates(subset=["org_b", "id_b"])
                        .reset_index(drop=True))
    logger.info("Found %d matches, %d for review",
                (result["decision"] == "match").sum() if not result.empty else 0,
                (result["decision"] == "review").sum() if not result.empty else 0)
    return result


def duplicate_rate(n_records: int, n_matches: int) -> float:
    """KPI: share of records that are duplicates of another org's record."""
    return round(100 * n_matches / n_records, 2) if n_records else 0.0
