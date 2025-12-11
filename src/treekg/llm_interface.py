import os
import requests
import time
from typing import List, Dict, Optional
from dotenv import load_dotenv, dotenv_values
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Groq OpenAI compatible chat endpoint
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Default model. You can change to "llama-3.1-8b-instant" if you want faster but weaker output.
DEFAULT_MODEL = "llama-3.1-8b-instant"


class LLMError(Exception):
    """Custom exception for LLM related errors."""
    pass


def _check_api_key():
    if not GROQ_API_KEY:
        raise LLMError(
            "GROQ_API_KEY is not set. "
            "Export it in your environment before calling the LLM."
        )


def call_llm_messages(
    messages: List[Dict[str, str]],
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    temperature: float = 0.2,
    timeout: int = 60,
    max_retries: int = 10,
    base_wait: float = 12.0,
) -> str:
    _check_api_key()

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    for attempt in range(max_retries):
        resp = requests.post(
            GROQ_API_URL,
            json=payload,
            headers=headers,
            timeout=timeout,
        )

        if resp.status_code == 200:
            data = resp.json()
            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError) as e:
                raise LLMError(f"Unexpected Groq response format: {data}") from e
            return content.strip()

        if resp.status_code == 429:
            wait_time = base_wait * (attempt + 1)
            print(f"[LLM] 429 rate limit. Sleeping {wait_time:.1f}s then retrying...")
            time.sleep(wait_time)
            continue

        raise LLMError(
            f"Groq API error {resp.status_code} for model `{model}`:\n{resp.text}"
        )

    raise LLMError("Max retries exceeded for Groq API (429 rate limit)")


def call_llm(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    temperature: float = 0.2,
    timeout: int = 60,
) -> str:
    """
    Simple helper for single turn prompts.

    Example:
        summary = call_llm(
            "Summarize the following text in 3 sentences: ...",
        )
    """
    messages: List[Dict[str, str]] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": prompt})

    return call_llm_messages(
        messages=messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
    )
