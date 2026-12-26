"""Deepgram STT transcript extraction."""

from deepgram.listen.v1.types.listen_v1results import ListenV1Results


def extract_transcript(message: ListenV1Results) -> str:
    alt = message.channel.alternatives[0]
    text = (alt.transcript or "").strip()
    if text:
        return text
    words = getattr(alt, "words", None) or []
    if words:
        return " ".join(w.word for w in words if getattr(w, "word", None)).strip()
    return ""
