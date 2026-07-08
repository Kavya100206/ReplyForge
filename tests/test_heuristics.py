"""
tests/test_heuristics.py

Test deterministic heuristic checks.
"""
from evaluator.heuristics import evaluate_heuristics


def test_evaluate_heuristics_perfect():
    reply = "Hi there, thank you for reaching out. I understand you are having an issue with your billing. We have fixed it and refunded the amount. Let me know if you need anything else. Best regards, Support Team."
    
    res = evaluate_heuristics(reply)
    
    assert res["details"]["has_greeting"] is True
    assert res["details"]["has_signoff"] is True
    assert res["details"]["word_count_floor"] is True
    assert res["details"]["no_placeholders"] is True
    assert res["details"]["readability_pass"] is True
    assert res["normalized_score"] == 1.0


def test_evaluate_heuristics_failed_checks():
    # Too short, no greeting, no signoff, has a placeholder, probably easy to read though
    reply = "Your [Variable] is fixed."
    
    res = evaluate_heuristics(reply)
    
    assert res["details"]["has_greeting"] is False
    assert res["details"]["has_signoff"] is False
    assert res["details"]["word_count_floor"] is False
    assert res["details"]["no_placeholders"] is False
    assert res["details"]["readability_pass"] is True  # still passes readability
    
    assert res["normalized_score"] == 0.2  # 1/5 passed
