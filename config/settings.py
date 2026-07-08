"""
ReplyForge — Central Settings
Every configurable knob lives here. Override anything via environment variables or a .env file.
"""
from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── API ──────────────────────────────────────────────────────────────────
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # ── Models ───────────────────────────────────────────────────────────────
    generator_model: str = "llama-3.1-8b-instant"   # generation
    judge_model: str = "llama-3.1-8b-instant"          # evaluation — deliberately smaller

    # ── Retrieval ────────────────────────────────────────────────────────────
    retrieval_k: int = 3          # top-k similar examples injected as dynamic few-shot

    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset_path: Path = ROOT / "datasets" / "email_dataset.jsonl"
    seed_path: Path = ROOT / "datasets" / "seed_emails.json"

    # ── Prompts ──────────────────────────────────────────────────────────────
    generation_system_prompt: Path = ROOT / "prompts" / "generation" / "system_prompt.txt"
    evaluation_rubric_prompt: Path = ROOT / "prompts" / "evaluation" / "rubric_prompt.txt"
    rubric_weights_path: Path = ROOT / "config" / "rubric_weights.yaml"

    # ── Outputs ──────────────────────────────────────────────────────────────
    replies_dir: Path = ROOT / "outputs" / "replies"
    evaluations_dir: Path = ROOT / "outputs" / "evaluations"

    # ── LLM generation params ─────────────────────────────────────────────
    generation_temperature: float = 0.4
    generation_max_tokens: int = 512
    judge_temperature: float = 0.0   # deterministic for reproducibility
    judge_max_tokens: int = 512
    judge_retry_on_parse_failure: bool = True


settings = Settings()
