"""
generator/llm_client.py

Provider-agnostic LLM wrapper.
Default: Groq via OpenAI-compatible endpoint.
Swap providers by changing base_url + api_key in settings.
"""
from __future__ import annotations

from openai import OpenAI

from config.settings import settings


def get_client() -> OpenAI:
    """Return a configured OpenAI-compatible client pointed at Groq."""
    if not settings.groq_api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return OpenAI(
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
    )


def chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float = 0.4,
    max_tokens: int = 512,
) -> str:
    """Thin wrapper — returns the content string from the first choice."""
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()
