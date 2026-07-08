"""
generator/engine.py

Wires together the LLM client, prompt builder, and retriever.
"""
from __future__ import annotations

from openai import OpenAI

from config.settings import settings
from generator.llm_client import chat_completion
from generator.prompt_builder import build_generation_messages
from retrieval.retriever import Retriever


def generate_reply(
    client: OpenAI,
    retriever: Retriever,
    record: dict
) -> dict:
    """
    Generates a reply for a single dataset record.
    Returns a dict containing the generated reply and the IDs of retrieved examples used.
    """
    incoming_email = record["incoming_email"]
    record_id = record.get("id")

    # 1. Retrieve similar examples (exclude self)
    examples = retriever.retrieve(incoming_email, k=settings.retrieval_k, exclude_id=record_id)
    retrieved_ids = [ex.get("id", "unknown") for ex in examples]

    # 2. Build prompt
    messages = build_generation_messages(
        incoming_email=incoming_email,
        category=record["category"],
        sentiment=record["sentiment"],
        urgency=record["urgency"],
        retrieved_examples=examples
    )

    # 3. Call LLM
    generated_reply = chat_completion(
        client=client,
        model=settings.generator_model,
        messages=messages,
        temperature=settings.generation_temperature,
        max_tokens=settings.generation_max_tokens
    )

    return {
        "generated_reply": generated_reply,
        "retrieved_ids": retrieved_ids,
        "record_id": record_id
    }
