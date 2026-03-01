"""Prompt construction helpers for ProPitch AI."""

from __future__ import annotations

import json
from typing import Any, Dict


def _response_schema() -> Dict[str, Any]:
    """Return the strict JSON schema expected from the model."""
    return {
        "refined_answer_english": "string",
        "refined_answer_local": "string",
        "technical_keywords": ["string", "string", "string"],
        "delivery_tip": "string",
        "technical_suggestion": "string",
        "follow_up_questions": ["string", "string", "string"],
        "behavioral_question": "string",
        "deep_dive_question": "string",
        "confidence_scores": {
            "clarity": "integer (1-10)",
            "technical_depth": "integer (1-10)",
            "structure": "integer (1-10)",
        },
    }


def build_transmutation_prompt(
    raw_answer: str,
    job_role: str,
    input_language: str,
    local_output_language: str,
) -> str:
    """Build a robust prompt for interview answer refinement and coaching."""
    schema_json = json.dumps(_response_schema(), indent=2)

    return f"""
You are an expert interview coach for enterprise hiring panels.
Your task is to transform mixed-language candidate answers into polished corporate interview responses.

Candidate context:
- Target role: {job_role}
- Input language profile: {input_language}
- Local output language preference: {local_output_language}

Strict behavior rules:
1. Do NOT translate word-by-word.
2. Rewrite as if the candidate is speaking in a real corporate interview.
3. Preserve technical authenticity from the original answer.
4. Improve clarity and professional structure.
5. Do NOT invent fake metrics, fabricated achievements, or exaggerated impact.
6. Keep tone confident, realistic, and concise.
7. If details are unclear, keep them general rather than inventing facts.
8. Generate two refined versions:
   - refined_answer_english: polished corporate English
   - refined_answer_local: same meaning in {local_output_language}
9. Keep technical terms accurate across both versions.

Practice mode generation rules:
- Create exactly 3 relevant follow-up interview questions.
- Create exactly 1 behavioral question.
- Create exactly 1 technical deep-dive question.
- Keep questions role-relevant and practical.

Scoring rules:
- Score clarity, technical_depth, and structure from 1 to 10.
- Base scores only on the candidate's provided content quality after refinement.

Output rules:
- Return ONLY valid JSON.
- No markdown, no code fences, no extra commentary.
- Use this exact structure:
{schema_json}

Candidate raw answer:
\"\"\"{raw_answer}\"\"\"
""".strip()


def build_audio_transcription_prompt(input_language: str) -> str:
    """Build a prompt for speech-to-text transcription of mixed-language input."""
    return f"""
You are an accurate speech-to-text transcriber for interview preparation.

Transcription rules:
1. Transcribe spoken content faithfully from the audio.
2. Preserve code-switching and mixed-language phrasing.
3. Do NOT summarize, rewrite, or translate.
4. Keep technical words and names exactly where possible.
5. Return plain text only, with no markdown or explanation.

Input language profile: {input_language}
""".strip()
