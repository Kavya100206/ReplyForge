"""
datasets/generate_dataset.py

Generates email_dataset.jsonl from seed_emails.json using Groq LLM expansion.
Run once, then the output is frozen — downstream pipeline is fully deterministic.

Usage:
    python datasets/generate_dataset.py
    python datasets/generate_dataset.py --expand-count 15   # default
    python datasets/generate_dataset.py --dry-run           # validate seeds only
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI
from config.settings import settings

CATEGORIES = [
    "refund_billing",
    "bug_report",
    "shipping_delay",
    "cancellation",
    "positive_feedback",
    "angry_escalation",
    "vague_ambiguous",
]

SENTIMENTS = ["neutral", "frustrated", "angry", "happy", "worried", "anxious", "confused", "decided"]
URGENCIES = ["low", "medium", "high", "critical"]

EXPANSION_SYSTEM_PROMPT = """You are a synthetic dataset generator for a customer-support email system.
Your job: generate realistic, diverse customer support email/reply pairs.

Output ONLY a valid JSON object in this exact schema:
{
  "category": "<one of: refund_billing|bug_report|shipping_delay|cancellation|positive_feedback|angry_escalation|vague_ambiguous>",
  "sentiment": "<e.g. frustrated|angry|neutral|happy|worried|anxious|confused|decided>",
  "urgency": "<low|medium|high|critical>",
  "incoming_email": "<realistic customer email, 50-200 words>",
  "gold_reply": "<high-quality support reply, 100-300 words, with greeting and sign-off>"
}

Rules:
- Match the requested category, sentiment, urgency
- Make the incoming_email sound like a real customer wrote it (imperfect grammar is fine)
- Make the gold_reply professional, empathetic, specific, actionable
- Do NOT include the category/sentiment fields inside the email text itself
- CRITICAL: Do NOT use any double quotes (") inside the text of incoming_email or gold_reply. Use single quotes (') instead.
- STRICT JSON FORMATTING: Ensure all string values are properly escaped so the JSON is strictly valid.
- Output ONLY the JSON object, no markdown fences, no extra text"""


def load_seeds(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def generate_email_pair(client: OpenAI, category: str, sentiment: str, urgency: str, seed_examples: list[dict]) -> tuple[dict | None, str | None]:
    """Call the LLM to generate a new email/reply pair for the given specs."""
    # Pick 1-2 seed examples as context (different category if possible for diversity)
    examples = [s for s in seed_examples if s["category"] != category][:2]
    if not examples:
        examples = seed_examples[:2]

    few_shot = "\n\n".join(
        f"EXAMPLE:\n{json.dumps({'category': e['category'], 'sentiment': e['sentiment'], 'urgency': e['urgency'], 'incoming_email': e['incoming_email'], 'gold_reply': e['gold_reply']}, indent=2)}"
        for e in examples
    )

    user_prompt = f"""Generate a new customer email/reply pair with:
- category: {category}
- sentiment: {sentiment}
- urgency: {urgency}

Reference examples (for format only, generate something DIFFERENT):
{few_shot}

Now output ONLY the JSON for the new {category} / {sentiment} / {urgency} pair:"""

    try:
        resp = client.chat.completions.create(
            model=settings.generator_model,
            messages=[
                {"role": "system", "content": EXPANSION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.7,
            max_tokens=800,
        )
        raw = resp.choices[0].message.content.strip()
        # Extract json from markdown fences if present
        match = re.search(r"```(?:json)?(.*?)```", raw, re.DOTALL)
        if match:
            raw = match.group(1).strip()
        else:
            raw = raw.strip()
        pair = json.loads(raw)
        return pair, None
    except Exception as e:
        return None, str(e)


# ── Hand-scored anchor subset ─────────────────────────────────────────────────
# These 7 records get a human_quality_score (1-5) for judge calibration.
# Scoring rationale is inline so the README can reference it.
ANCHOR_OVERRIDES = {
    "seed_001": 5,   # Perfect: addresses both issues, sets timeline, adds prevention note
    "seed_006": 5,   # Perfect: de-escalates anger, takes ownership, fast escalation path
    "seed_003": 4,   # Good: empathetic, but can't actually guarantee resolution by event
    "seed_007": 3,   # Adequate: asks for info, but slightly generic — could be more specific
    "seed_004": 5,   # Perfect: clear, no false promises, preserves data, asks for feedback
    "seed_009": 4,   # Good: technical detail solid, workaround provided, timeline slightly vague
    "seed_015": 2,   # Mediocre: correct info but misses that EU customers may have legal rights around invoice format; workaround is manual
    # Deliberately bad reply injected into anchor set — written by hand to be clearly low-quality
    "anchor_bad_001": 1,  # see below
}

ANCHOR_BAD_REPLY = {
    "id": "anchor_bad_001",
    "category": "refund_billing",
    "sentiment": "frustrated",
    "urgency": "high",
    "incoming_email": "I was charged $200 for a plan I never signed up for. This is fraud. I want my money back now.",
    "gold_reply": "Hello, thank you for your email. We have received your request and will look into it. Please allow 10-15 business days for a response. Thank you for your patience.",
    "human_quality_score": 1,
    # Why score 1: No apology, no urgency matching the customer's tone, no specific action taken,
    # absurd 10-15 day timeline for a fraud claim, no name, generic boilerplate. Fails every rubric dimension.
}


def main():
    parser = argparse.ArgumentParser(description="Generate ReplyForge email dataset")
    parser.add_argument("--expand-count", type=int, default=15, help="Number of LLM-generated records to add (default 15)")
    parser.add_argument("--dry-run", action="store_true", help="Validate seeds only, no LLM calls")
    args = parser.parse_args()

    seeds = load_seeds(settings.seed_path)
    print(f"Loaded {len(seeds)} seed emails.")

    records: list[dict] = []

    # 1. Add all seeds with anchor scores applied
    for i, seed in enumerate(seeds):
        record = dict(seed)
        record["id"] = seed.get("id", f"seed_{i+1:03d}")
        if record["id"] in ANCHOR_OVERRIDES:
            record["human_quality_score"] = ANCHOR_OVERRIDES[record["id"]]
        records.append(record)

    # 2. Add the deliberately-bad anchor record
    records.append(ANCHOR_BAD_REPLY)

    if args.dry_run:
        print(f"Dry run: {len(records)} records from seeds only.")
        _write(records)
        return

    if not settings.groq_api_key:
        print("ERROR: GROQ_API_KEY not set. Cannot generate. Set it in .env or environment.")
        sys.exit(1)

    client = OpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url)

    # 3. LLM-expand to reach expand_count additional records
    random.seed(42)  # reproducibility
    targets = []
    for cat in CATEGORIES:
        for _ in range(max(1, args.expand_count // len(CATEGORIES))):
            sentiment = random.choice(SENTIMENTS)
            urgency = random.choice(URGENCIES)
            targets.append((cat, sentiment, urgency))
    # Trim/pad to exactly expand_count
    targets = targets[: args.expand_count]
    random.shuffle(targets)

    print(f"Generating {len(targets)} synthetic records via Groq ({settings.generator_model})...")
    generated_count = 0
    for idx, (cat, sent, urg) in enumerate(targets, 1):
        print(f"  [{idx}/{len(targets)}] {cat} / {sent} / {urg} ...", end=" ", flush=True)
        try:
            pair, error = generate_email_pair(client, cat, sent, urg, seeds)
            if pair:
                pair["id"] = f"gen_{generated_count+1:03d}"
                pair["category"] = cat
                pair["sentiment"] = sent
                pair["urgency"] = urg
                records.append(pair)
                generated_count += 1
                print("SUCCESS")
            else:
                print(f"FAILED (skipped: {error})")
        except Exception as e:
            print(f"FAILED (Unhandled loop error: {e})")

    print(f"\nTotal records: {len(records)} ({len(seeds)+1} seeded + {generated_count} generated)")
    _write(records)


def _write(records: list[dict]):
    out = settings.dataset_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Written to {out}")
    anchor_count = sum(1 for r in records if "human_quality_score" in r)
    print(f"Anchor records with human_quality_score: {anchor_count}")


if __name__ == "__main__":
    main()
