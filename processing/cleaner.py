import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize unicode, strip control characters, and tidy whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    # Remove null bytes and non-printable control chars except \n and \t
    text = "".join(
        ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
