"""
scripts/generate_report.py

Reads the evaluation JSON output and generates a markdown summary report.
"""
from __future__ import annotations

import json
from pathlib import Path


def create_markdown_report(eval_file_path: Path, dataset_path: Path) -> Path:
    """
    Generates a markdown report summarizing the run.
    """
    with open(eval_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    results = data.get("results", [])
    if not results:
        return None

    # Load dataset to get categories
    categories = {}
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            categories[rec["id"]] = rec["category"]
            
    # Aggregate stats
    scores = [r["composite_score"] for r in results]
    avg_score = sum(scores) / len(scores)
    
    # Category breakdown
    cat_stats = {}
    for r in results:
        cat = categories.get(r["record_id"], "unknown")
        if cat not in cat_stats:
            cat_stats[cat] = []
        cat_stats[cat].append(r["composite_score"])
        
    report_path = eval_file_path.with_suffix(".md")
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# ReplyForge Run Report\n\n")
        f.write(f"**Total records evaluated:** {len(results)}\n")
        f.write(f"**Average Composite Accuracy:** {avg_score:.2f} / 1.00\n\n")
        
        f.write("## Category Breakdown\n")
        f.write("| Category | Count | Avg Score |\n")
        f.write("|---|---|---|\n")
        for cat, scores_list in sorted(cat_stats.items()):
            avg = sum(scores_list) / len(scores_list)
            f.write(f"| {cat} | {len(scores_list)} | {avg:.2f} |\n")
            
        f.write("\n## Sub-metric Averages\n")
        avg_judge = sum(r["metrics"]["judge"]["normalized_score"] for r in results) / len(results)
        avg_heuristics = sum(r["metrics"]["heuristics"]["normalized_score"] for r in results) / len(results)
        avg_similarity = sum(r["metrics"]["similarity"]["normalized_score"] for r in results) / len(results)
        
        f.write(f"- **Judge (Semantic Quality):** {avg_judge:.2f}\n")
        f.write(f"- **Heuristics (Structural):** {avg_heuristics:.2f}\n")
        f.write(f"- **Similarity (Grounding):** {avg_similarity:.2f}\n")
        
    return report_path
