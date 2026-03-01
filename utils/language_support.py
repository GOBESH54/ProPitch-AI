"""Language support helpers for ProPitch AI."""

from __future__ import annotations

from functools import lru_cache
from typing import List


@lru_cache(maxsize=1)
def get_supported_languages() -> List[str]:
    """Return supported mixed-language profiles for interview input."""
    return [
        "Mixed (Tamil/Hindi/Telugu + English)",
        "Tamil + English",
        "Hindi + English",
        "Telugu + English",
        "English",
    ]


def resolve_local_output_language(language_profile: str) -> str:
    """Map selected language profile to a concrete local-language output target."""
    mapping = {
        "Tamil + English": "Tamil",
        "Hindi + English": "Hindi",
        "Telugu + English": "Telugu",
        "Mixed (Tamil/Hindi/Telugu + English)": "the primary spoken local language",
        "English": "simple conversational English",
    }
    return mapping.get(language_profile, "the primary spoken local language")
