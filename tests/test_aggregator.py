"""
tests/test_aggregator.py

Test deterministic scoring logic only.
"""
import pytest
from evaluator.aggregator import calculate_composite_score


def test_calculate_composite_score():
    weights = {
        "judge": {"weight": 0.5},
        "heuristics": {"weight": 0.25},
        "similarity": {"weight": 0.25}
    }
    
    score = calculate_composite_score(1.0, 1.0, 1.0, weights)
    assert score == 1.0
    
    score = calculate_composite_score(0.0, 0.0, 0.0, weights)
    assert score == 0.0
    
    # 0.5 * 0.5 + 1.0 * 0.25 + 0.0 * 0.25 = 0.25 + 0.25 = 0.5
    score = calculate_composite_score(0.5, 1.0, 0.0, weights)
    assert score == 0.5


def test_calculate_composite_score_invalid_weights():
    weights = {
        "judge": {"weight": 0.8},
        "heuristics": {"weight": 0.5},
        "similarity": {"weight": 0.2}
    }
    
    with pytest.raises(ValueError, match="must sum to 1.0"):
        calculate_composite_score(1.0, 1.0, 1.0, weights)
