"""
evaluator/heuristics.py

Deterministic rule-based checks. Returns a score from 0-1.
"""
from __future__ import annotations

import re
import textstat


def evaluate_heuristics(reply: str) -> dict:
    """
    Run deterministic checks on the generated reply.
    Returns a normalized score (0-1) and a breakdown of passed/failed checks.
    """
    checks = {
        "word_count_floor": False,
        "has_greeting": False,
        "has_signoff": False,
        "no_placeholders": False,
        "readability_pass": False,
    }
    
    # 1. Word count floor (too short = likely incomplete)
    words = reply.split()
    checks["word_count_floor"] = len(words) >= 15
    
    # 2. Greeting
    # Looking for common greetings at the start
    greetings = ["hi", "hello", "dear", "greetings", "hey"]
    first_few_words = " ".join(words[:5]).lower()
    checks["has_greeting"] = any(g in first_few_words for g in greetings)
    
    # 3. Sign-off
    # Looking for common sign-offs at the end
    signoffs = ["best", "regards", "sincerely", "thanks", "thank you", "cheers", "warmly", "securely"]
    last_few_words = " ".join(words[-10:]).lower()
    checks["has_signoff"] = any(s in last_few_words for s in signoffs)
    
    # 4. No placeholders (e.g. [Name], <Date>, {Link})
    placeholder_pattern = re.compile(r"\[.*?\]|<.*?>|\{.*?\}")
    checks["no_placeholders"] = not bool(placeholder_pattern.search(reply))
    
    # 5. Readability (Flesch-Kincaid Grade Level)
    # Support emails shouldn't require a Ph.D. Aim for < 10th grade.
    # Exceptionally short texts can break the metric, so we cap it.
    grade = textstat.flesch_kincaid_grade(reply)
    checks["readability_pass"] = grade <= 12.0
    
    # Calculate score: percentage of checks passed
    passed = sum(1 for v in checks.values() if v)
    score = passed / len(checks)
    
    return {
        "normalized_score": score,
        "details": checks,
        "readability_grade": grade
    }
