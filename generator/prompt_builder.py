"""
generator/prompt_builder.py

Constructs the prompt for the generator model, injecting retrieved examples for RAG.
"""
from __future__ import annotations

from pathlib import Path

from config.settings import settings


def build_generation_messages(
    incoming_email: str,
    category: str,
    sentiment: str,
    urgency: str,
    retrieved_examples: list[dict]
) -> list[dict]:
    """
    Builds the system and user messages for the LLM.
    """
    with open(settings.generation_system_prompt, "r", encoding="utf-8") as f:
        system_content = f.read().strip()

    user_content_parts = []
    
    if retrieved_examples:
        user_content_parts.append("Here are some examples of how similar issues were handled in the past (use these for style and policy reference, but do NOT copy them exactly if the details differ):\n")
        for i, ex in enumerate(retrieved_examples, 1):
            user_content_parts.append(f"--- Example {i} ---")
            user_content_parts.append(f"Customer Email:\n{ex['incoming_email']}")
            user_content_parts.append(f"Gold Reply:\n{ex['gold_reply']}\n")
    else:
        # Fallback cold-start example
        user_content_parts.append("--- Example (Fallback) ---")
        user_content_parts.append("Customer Email:\nI'm having trouble logging in.")
        user_content_parts.append("Gold Reply:\nHi,\n\nI'm sorry to hear you're having trouble logging in. Let's get that fixed.\n\nPlease try resetting your password using the 'Forgot Password' link. If that doesn't work, let me know and I'll look into your account directly.\n\nBest,\nSupport Team\n")

    user_content_parts.append("Now, please write a reply to the following customer email.")
    user_content_parts.append(f"Category: {category}")
    user_content_parts.append(f"Customer Sentiment: {sentiment}")
    user_content_parts.append(f"Urgency: {urgency}\n")
    user_content_parts.append(f"Customer Email:\n{incoming_email}\n")
    user_content_parts.append("Your Reply:")

    user_content = "\n".join(user_content_parts)

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
