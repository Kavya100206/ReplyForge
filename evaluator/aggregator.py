"""
evaluator/aggregator.py

Combines the three signals into a final composite score.
"""
from __future__ import annotations


def calculate_composite_score(
    judge_score: float,
    heuristics_score: float,
    similarity_score: float,
    weights: dict
) -> float:
    """
    Computes the weighted final accuracy score.
    """
    w_judge = weights.get("judge", {}).get("weight", 0.50)
    w_heuristics = weights.get("heuristics", {}).get("weight", 0.25)
    w_sim = weights.get("similarity", {}).get("weight", 0.25)
    
    # Ensure they sum to 1.0 approximately
    total_w = w_judge + w_heuristics + w_sim
    if abs(total_w - 1.0) > 0.01:
        raise ValueError("Main composite weights must sum to 1.0")
        
    composite = (
        (judge_score * w_judge) +
        (heuristics_score * w_heuristics) +
        (similarity_score * w_sim)
    )
    
    return composite
