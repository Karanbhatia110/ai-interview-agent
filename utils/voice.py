"""
Voice I/O helpers.

transcribe_audio(): sends raw audio bytes to Gemini as a multimodal input
and gets back a plain-text transcript. No separate STT library needed --
Gemini accepts audio directly.

text_to_speech(): optional -- turns question text into spoken audio (MP3)
using gTTS, if you want questions read aloud.
"""
import base64
from io import BytesIO

from langchain_core.messages import HumanMessage
from utils.llm import get_llm


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """Transcribe recorded speech to text via Gemini.

    `mime_type` must match what you actually send -- st.audio_input()
    returns WAV, so "audio/wav" is the right default for that source.
    """
    if not audio_bytes:
        raise ValueError("No audio data received.")

    encoded = base64.b64encode(audio_bytes).decode("utf-8")

    message = HumanMessage(content=[
        {
            "type": "text",
            "text": (
                "Transcribe this audio exactly as spoken. Return only the "
                "transcript text, with no preamble, no quotes, and no "
                "commentary."
            ),
        },
        {
            "type": "media",
            "mime_type": mime_type,
            "data": encoded,
        },
    ])

    llm = get_llm(temperature=0.0)
    response = llm.invoke([message])
    return response.content.strip()


def text_to_speech(text: str) -> bytes:
    """Convert text to spoken audio (MP3 bytes) using gTTS.

    Optional -- only needed if you want the interview question read aloud.
    Requires `gTTS` in requirements.txt.
    """
    from gtts import gTTS  # imported lazily so gTTS is optional unless used

    if not text.strip():
        raise ValueError("No text provided for speech synthesis.")

    buffer = BytesIO()
    gTTS(text=text, lang="en").write_to_fp(buffer)
    buffer.seek(0)
    return buffer.read()