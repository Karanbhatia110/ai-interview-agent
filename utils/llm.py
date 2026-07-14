"""
Centralized Gemini LLM client setup.

Uses LangChain's provider-agnostic `init_chat_model` (same pattern as
docbot) so the model/provider can be swapped later by changing only this
file, not every node.
"""
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise EnvironmentError(
        "GOOGLE_API_KEY not found in environment. Copy .env.example to .env "
        "and fill in your key."
    )


def get_llm(temperature: float = 0.4):
    """Return a fresh Gemini chat model instance.

    This is a factory, not a singleton -- nodes that need structured output
    call `.with_structured_output(SomeSchema)` on the result, and binding a
    schema to a shared instance would leak across nodes that need different
    schemas.
    """
    return init_chat_model(
        GEMINI_MODEL,
        model_provider="google_genai",
        google_api_key=GOOGLE_API_KEY,
        temperature=temperature,
    )
