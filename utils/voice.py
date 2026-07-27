"""
Voice I/O helpers.

transcribe_audio(): sends raw audio bytes to the Hugging Face Whisper model
via the Inference API and gets back a plain-text transcript.

text_to_speech(): turns question text into spoken audio (MP3) using gTTS.
"""
import os
from io import BytesIO

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
WHISPER_MODEL = os.getenv("HF_WHISPER_MODEL", "openai/whisper-large-v3")

_hf_client = InferenceClient(token=HF_API_TOKEN)


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """Transcribe recorded speech to text via Hugging Face Whisper.

    `mime_type` is accepted for API compatibility but the HF client
    auto-detects the format from the raw bytes.
    """
    if not audio_bytes:
        raise ValueError("No audio data received.")

    result = _hf_client.automatic_speech_recognition(
        audio=audio_bytes,
        model=WHISPER_MODEL,
    )
    # The result is an AutomaticSpeechRecognitionOutput with a .text attribute
    text = result.text if hasattr(result, "text") else str(result)
    return text.strip()


def text_to_speech(text: str) -> bytes:
    """Convert text to spoken audio (MP3 bytes) using gTTS.

    Used to read interview questions aloud to the candidate.
    Requires `gTTS` in requirements.txt.
    """
    from gtts import gTTS  # imported lazily so gTTS is optional unless used

    if not text.strip():
        raise ValueError("No text provided for speech synthesis.")

    buffer = BytesIO()
    gTTS(text=text, lang="en").write_to_fp(buffer)
    buffer.seek(0)
    return buffer.read()