"""
Centralized HuggingFace LLM client setup.

Uses huggingface_hub InferenceClient directly (not LangChain's
ChatHuggingFace) because the HF free Inference API's chat_completion
endpoint rejects most models. text_generation works reliably with
instruct-tuned models.

`invoke_structured()` wraps prompts with a JSON schema instruction and
parses the response with Pydantic, replacing the Gemini-era
`.with_structured_output()` pattern.
"""
import json
import os
import re
from typing import TypeVar

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from pydantic import BaseModel

load_dotenv()

HF_MODEL = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

if not HF_API_TOKEN:
    raise EnvironmentError(
        "HF_API_TOKEN not found in environment. Copy .env.example to .env "
        "and fill in your Hugging Face API token."
    )

T = TypeVar("T", bound=BaseModel)

_client = InferenceClient(
    provider="hf-inference",
    api_key=HF_API_TOKEN,
)


def _build_instruct_prompt(text: str) -> str:
    """Wrap text in Mistral-style [INST] tags."""
    return f"<s>[INST] {text} [/INST]"


def _extract_json(text: str) -> str:
    """Pull the first JSON object or array from LLM output, stripping
    markdown fences and preamble."""
    # Try to find JSON in markdown code blocks first
    md_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)```", text)
    if md_match:
        return md_match.group(1).strip()

    # Otherwise find the first { ... } or [ ... ]
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = text.find(start_char)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == start_char:
                depth += 1
            elif text[i] == end_char:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return text.strip()


def invoke_text(prompt: str, temperature: float = 0.4, max_tokens: int = 4096) -> str:
    """Send a prompt to the HF model and return the raw text response."""
    result = _client.text_generation(
        prompt=_build_instruct_prompt(prompt),
        model=HF_MODEL,
        max_new_tokens=max_tokens,
        temperature=max(temperature, 0.01),  # HF rejects exactly 0.0
    )
    return result.strip()


def invoke_structured(prompt: str, schema: type[T], temperature: float = 0.4) -> T:
    """Invoke the HF model with a prompt, requesting JSON output conforming
    to `schema` (a Pydantic model). Parses the response and returns a
    validated instance.

    This replaces the `llm.with_structured_output(Schema).invoke(prompt)`
    pattern that only works with models supporting tool-calling.
    """
    schema_json = json.dumps(schema.model_json_schema(), indent=2)

    full_prompt = (
        f"{prompt}\n\n"
        f"IMPORTANT: You MUST respond with ONLY valid JSON (no markdown fences, "
        f"no commentary, no preamble, no text before or after the JSON) "
        f"conforming to this JSON schema:\n"
        f"{schema_json}\n\n"
        f"Return ONLY the JSON object, nothing else."
    )

    raw = invoke_text(full_prompt, temperature=temperature)
    json_str = _extract_json(raw)

    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM returned invalid JSON. Raw response:\n{raw[:500]}"
        ) from e

    return schema.model_validate(parsed)
