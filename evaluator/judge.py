"""
evaluator/judge.py

LLM-as-judge scoring.
Returns a normalized score (0-1) based on a weighted rubric.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field
from openai import OpenAI

from config.settings import settings
from generator.llm_client import chat_completion


class JudgeScores(BaseModel):
    relevance: int = Field(ge=1, le=5)
    empathy_tone: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    clarity_grammar: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    hallucination_groundedness: int = Field(ge=1, le=5)
    reasoning: str


def _clean_json_output(raw: str) -> str:
    """Strip markdown fences if the LLM includes them despite instructions."""
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines[-1].startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    return raw


def evaluate_with_judge(
    client: OpenAI,
    incoming_email: str,
    generated_reply: str,
    weights: dict,
    retry: bool = True
) -> dict:
    """
    Score the reply using the LLM judge.
    Returns the normalized score (0-1), raw dimension scores (1-5), and reasoning.
    """
    with open(settings.evaluation_rubric_prompt, "r", encoding="utf-8") as f:
        system_content = f.read().strip()

    user_content = f"""
Incoming Customer Email:
{incoming_email}

Generated Reply to Evaluate:
{generated_reply}
"""
    
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]

    try:
        raw_resp = chat_completion(
            client=client,
            model=settings.judge_model,
            messages=messages,
            temperature=settings.judge_temperature,
            max_tokens=settings.judge_max_tokens
        )
        
        cleaned = _clean_json_output(raw_resp)
        scores_obj = JudgeScores.model_validate_json(cleaned)
        
        # Calculate weighted composite
        weighted_sum = (
            (scores_obj.relevance * weights.get("relevance", 0)) +
            (scores_obj.empathy_tone * weights.get("empathy_tone", 0)) +
            (scores_obj.completeness * weights.get("completeness", 0)) +
            (scores_obj.clarity_grammar * weights.get("clarity_grammar", 0)) +
            (scores_obj.actionability * weights.get("actionability", 0)) +
            (scores_obj.hallucination_groundedness * weights.get("hallucination_groundedness", 0))
        )
        
        # Normalize from 1-5 scale to 0-1 scale
        # Formula: (value - min) / (max - min) => (weighted_sum - 1) / (5 - 1)
        normalized_score = (weighted_sum - 1) / 4.0
        
        return {
            "normalized_score": max(0.0, min(1.0, normalized_score)),
            "raw_scores": scores_obj.model_dump(exclude={"reasoning"}),
            "reasoning": scores_obj.reasoning,
            "error": None
        }

    except Exception as e:
        if retry and settings.judge_retry_on_parse_failure:
            return evaluate_with_judge(client, incoming_email, generated_reply, weights, retry=False)
        return {
            "normalized_score": 0.0,
            "raw_scores": {},
            "reasoning": "Failed to parse judge output.",
            "error": str(e)
        }
