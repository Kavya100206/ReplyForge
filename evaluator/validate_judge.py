"""
evaluator/validate_judge.py

Runs the LLM judge against the hand-scored anchor subset of the dataset
to validate whether the automated metric actually tracks human judgment.

This directly addresses the brief's requirement: "how you validate the metric reflects real quality".
"""
from __future__ import annotations

import json
import sys
import yaml
from pathlib import Path

from scipy.stats import spearmanr, pearsonr
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import settings
from generator.llm_client import get_client
from evaluator.judge import evaluate_with_judge


def main():
    if not settings.groq_api_key:
        print("ERROR: GROQ_API_KEY not set.")
        sys.exit(1)

    with open(settings.rubric_weights_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    judge_weights = config.get("judge_dimensions", {})

    # Load dataset to find anchor records
    anchor_records = []
    with open(settings.dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if "human_quality_score" in rec:
                anchor_records.append(rec)

    if not anchor_records:
        print("No anchor records with 'human_quality_score' found in dataset. Run 'make dataset' first.")
        sys.exit(1)

    print(f"Found {len(anchor_records)} anchor records. Running Judge validation...")
    
    client = get_client()
    
    human_scores = []
    judge_scores = []
    
    for rec in anchor_records:
        print(f"  Evaluating anchor {rec['id']}...", end=" ", flush=True)
        # Convert human 1-5 to 0-1 scale to match judge's normalized output
        h_score = (rec["human_quality_score"] - 1) / 4.0
        
        # We evaluate the gold_reply against the rubric
        res = evaluate_with_judge(
            client=client,
            incoming_email=rec["incoming_email"],
            generated_reply=rec["gold_reply"],
            weights=judge_weights
        )
        j_score = res["normalized_score"]
        
        human_scores.append(h_score)
        judge_scores.append(j_score)
        print(f"Human: {h_score:.2f} | Judge: {j_score:.2f}")

    # Compute correlation
    # Spearman rank correlation is best here because we care about ranking, not perfect linear spacing
    correlation, p_value = spearmanr(human_scores, judge_scores)
    pearson_corr, pearson_p = pearsonr(human_scores, judge_scores)
    
    human_range = max(human_scores) - min(human_scores) if human_scores else 0
    judge_range = max(judge_scores) - min(judge_scores) if judge_scores else 0
    
    print("\n--- Validation Results ---")
    print(f"Number of anchor records: {len(anchor_records)}")
    if str(correlation) == "nan":
        print("Correlation: NaN (not enough variance in scores to compute)")
    else:
        print(f"Spearman Correlation: {correlation:.3f} (p={p_value:.3f})")
        print(f"Pearson Correlation: {pearson_corr:.3f} (p={pearson_p:.3f})")
        print(f"Human Score Range: {human_range:.3f}")
        print(f"Judge Score Range: {judge_range:.3f}")
        
    if correlation > 0.7:
        print("Conclusion: Judge shows STRONG alignment with human scoring.")
    elif correlation > 0.4:
        print("Conclusion: Judge shows MODERATE alignment with human scoring.")
    else:
        print("Conclusion: Judge shows WEAK alignment. Rubric or judge prompt may need tuning.")

if __name__ == "__main__":
    main()
