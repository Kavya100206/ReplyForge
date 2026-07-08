"""
scripts/run_pipeline.py

Main entrypoint. Wires up:
Dataset -> Retriever -> Generator -> Evaluator -> Report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import yaml
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import settings
from generator.llm_client import get_client
from retrieval.retriever import Retriever
from generator.engine import generate_reply
from evaluator.judge import evaluate_with_judge
from evaluator.heuristics import evaluate_heuristics
from evaluator.similarity import evaluate_similarity
from evaluator.aggregator import calculate_composite_score
from scripts.generate_report import create_markdown_report


def main():
    parser = argparse.ArgumentParser(description="ReplyForge Pipeline")
    parser.add_argument("--eval-only", action="store_true", help="Skip generation, just evaluate latest replies")
    args = parser.parse_args()

    if not settings.groq_api_key:
        print("ERROR: GROQ_API_KEY not set.")
        sys.exit(1)

    settings.replies_dir.mkdir(parents=True, exist_ok=True)
    settings.evaluations_dir.mkdir(parents=True, exist_ok=True)

    client = get_client()

    print("Loading dataset...")
    records = []
    if settings.dataset_path.exists():
        with open(settings.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                records.append(json.loads(line))
    else:
        print(f"Dataset not found at {settings.dataset_path}. Run 'make dataset' first.")
        sys.exit(1)

    print(f"Loaded {len(records)} records.")

    print("Fitting TF-IDF retriever...")
    retriever = Retriever(settings.dataset_path)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    replies_path = settings.replies_dir / f"run_{timestamp}.jsonl"

    if args.eval_only:
        # Find latest replies file
        reply_files = sorted(settings.replies_dir.glob("*.jsonl"))
        if not reply_files:
            print("No replies found to evaluate.")
            sys.exit(1)
        replies_path = reply_files[-1]
        print(f"Eval-only mode: using {replies_path}")
        
        with open(replies_path, "r", encoding="utf-8") as f:
            replies_data = [json.loads(line) for line in f]
    else:
        print("Generating replies...")
        replies_data = []
        with open(replies_path, "w", encoding="utf-8") as f:
            for rec in tqdm(records, desc="Generating"):
                result = generate_reply(client, retriever, rec)
                replies_data.append(result)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                time.sleep(1) # Slight pause to respect rate limits

    print("Evaluating replies...")
    with open(settings.rubric_weights_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    eval_results = []
    
    # Map record ID to its original record for evaluation
    record_map = {r["id"]: r for r in records}
    
    for gen_rec in tqdm(replies_data, desc="Evaluating"):
        original_rec = record_map.get(gen_rec["record_id"])
        if not original_rec:
            continue
            
        generated_reply = gen_rec["generated_reply"]
        incoming_email = original_rec["incoming_email"]
        gold_reply = original_rec["gold_reply"]

        # 1. LLM Judge
        judge_res = evaluate_with_judge(
            client=client,
            incoming_email=incoming_email,
            generated_reply=generated_reply,
            weights=config.get("judge_dimensions", {})
        )
        
        # 2. Heuristics
        heuristics_res = evaluate_heuristics(generated_reply)
        
        # 3. Similarity (using the same vectorizer)
        similarity_res = evaluate_similarity(retriever.vectorizer, generated_reply, gold_reply)
        
        # 4. Composite
        composite = calculate_composite_score(
            judge_res["normalized_score"],
            heuristics_res["normalized_score"],
            similarity_res["normalized_score"],
            config
        )
        
        eval_results.append({
            "record_id": gen_rec["record_id"],
            "category": original_rec["category"],
            "composite_score": composite,
            "metrics": {
                "judge": judge_res,
                "heuristics": heuristics_res,
                "similarity": similarity_res
            }
        })
        time.sleep(1) # rate limits

    eval_path = settings.evaluations_dir / f"eval_{timestamp}.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump({"results": eval_results, "weights": config}, f, indent=2, ensure_ascii=False)
        
    print("Generating report...")
    report_path = create_markdown_report(eval_path, settings.dataset_path)
    
    print("\n=== Pipeline Complete ===")
    print(f"Replies saved to: {replies_path}")
    print(f"Evaluations saved to: {eval_path}")
    if report_path:
        print(f"Report generated: {report_path}")
        
    # Print quick summary
    scores = [r["composite_score"] for r in eval_results]
    avg = sum(scores) / len(scores) if scores else 0
    print(f"Overall Accuracy Score: {avg:.2f} / 1.00")

if __name__ == "__main__":
    main()
