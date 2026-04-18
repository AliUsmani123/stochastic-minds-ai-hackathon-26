"""LLM service layer — wraps LiteLLM for flexible provider support."""

import os
import json
import logging
from typing import Optional

from litellm import completion

logger = logging.getLogger(__name__)

# Default model — can override via LLM_MODEL env var
DEFAULT_MODEL = "gpt-4o-mini"


def get_model() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)


def llm_call(
    prompt: str,
    system_prompt: str = "You are a helpful assistant that extracts structured data from emails.",
    temperature: float = 0.1,
    max_tokens: int = 2000,
    json_mode: bool = True,
) -> Optional[str]:
    """Make an LLM call with retry logic. Returns the response content string."""
    model = get_model()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(2):
        try:
            response = completion(**kwargs)
            content = response.choices[0].message.content
            if content:
                return content.strip()
        except Exception as e:
            logger.warning(f"LLM call attempt {attempt + 1} failed: {e}")
            if attempt == 1:
                logger.error(f"LLM call failed after 2 attempts: {e}")
                return None

    return None


def llm_json_call(prompt: str, system_prompt: str = "You are a helpful assistant.", **kwargs) -> Optional[dict]:
    """Make an LLM call and parse JSON response."""
    content = llm_call(prompt, system_prompt=system_prompt, json_mode=True, **kwargs)
    if content is None:
        return None
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON response: {e}\nContent: {content[:500]}")
        return None
