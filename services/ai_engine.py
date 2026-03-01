"""Gemini-powered AI processing engine for ProPitch AI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Dict, List

import google.generativeai as genai

from services.prompt_builder import (
    build_audio_transcription_prompt,
    build_transmutation_prompt,
)


class AIEngineError(Exception):
    """Base exception for AI engine errors."""


class MissingAPIKeyError(AIEngineError):
    """Raised when the Gemini API key is missing."""


class EmptyInputError(AIEngineError):
    """Raised when the user input is empty."""


class APITimeoutError(AIEngineError):
    """Raised when an API call times out."""


class InvalidAIResponseError(AIEngineError):
    """Raised when the model output cannot be parsed into the required format."""


class InvalidAudioInputError(AIEngineError):
    """Raised when audio input is missing or invalid."""


@dataclass(slots=True)
class ConfidenceScores:
    """Confidence sub-scores for the refined answer."""

    clarity: int
    technical_depth: int
    structure: int


@dataclass(slots=True)
class PitchAnalysisResult:
    """Structured AI output consumed by the frontend and PDF generator."""

    refined_answer_english: str
    refined_answer_local: str
    technical_keywords: List[str]
    delivery_tip: str
    technical_suggestion: str
    follow_up_questions: List[str]
    behavioral_question: str
    deep_dive_question: str
    confidence_scores: ConfidenceScores

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable dictionary representation."""
        return {
            "refined_answer_english": self.refined_answer_english,
            "refined_answer_local": self.refined_answer_local,
            "technical_keywords": self.technical_keywords,
            "delivery_tip": self.delivery_tip,
            "technical_suggestion": self.technical_suggestion,
            "follow_up_questions": self.follow_up_questions,
            "behavioral_question": self.behavioral_question,
            "deep_dive_question": self.deep_dive_question,
            "confidence_scores": {
                "clarity": self.confidence_scores.clarity,
                "technical_depth": self.confidence_scores.technical_depth,
                "structure": self.confidence_scores.structure,
            },
        }

    @property
    def refined_answer(self) -> str:
        """Backward-compatible alias for English refined output."""
        return self.refined_answer_english


class AIEngine:
    """Service wrapper around Google Gemini for interview answer refinement."""

    def __init__(self, api_key: str, model_name: str = "models/gemini-2.5-flash") -> None:
        if not api_key or not api_key.strip():
            raise MissingAPIKeyError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your .env file."
            )
        self._api_key = api_key.strip()
        self._model_name = model_name
        genai.configure(api_key=self._api_key)

    @cached_property
    def _model(self) -> genai.GenerativeModel:
        """Lazily initialize and cache the model client."""
        return genai.GenerativeModel(model_name=self._model_name)

    def transmute_answer(
        self,
        raw_answer: str,
        job_role: str,
        input_language: str,
        local_output_language: str,
    ) -> PitchAnalysisResult:
        """Transform raw answer text and return a validated structured result."""
        if not raw_answer or not raw_answer.strip():
            raise EmptyInputError("Please provide a response before running refinement.")

        prompt = build_transmutation_prompt(
            raw_answer=raw_answer.strip(),
            job_role=job_role.strip() or "General Corporate Role",
            input_language=input_language,
            local_output_language=local_output_language,
        )

        try:
            response = self._model.generate_content(
                prompt,
                request_options={"timeout": 45},
            )
        except Exception as exc:  # pragma: no cover - network/provider behavior
            if self._is_timeout_error(exc):
                raise APITimeoutError(
                    "Gemini request timed out. Please retry in a few seconds."
                ) from exc
            if self._is_model_error(exc):
                raise AIEngineError(
                    "Configured Gemini model is unavailable. Update GEMINI_MODEL in .env."
                ) from exc
            raise AIEngineError(f"Gemini API request failed: {exc}") from exc

        parsed = self._parse_response(self._extract_text(response))
        return self._build_result(parsed)

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        input_language: str,
    ) -> str:
        """Transcribe mixed-language interview audio into text."""
        if not audio_bytes:
            raise InvalidAudioInputError("No audio input detected. Please record again.")
        if not mime_type:
            raise InvalidAudioInputError("Audio MIME type is missing.")

        prompt = build_audio_transcription_prompt(input_language=input_language)
        audio_part = {"mime_type": mime_type, "data": audio_bytes}

        try:
            response = self._model.generate_content(
                [prompt, audio_part],
                request_options={"timeout": 60},
            )
        except Exception as exc:  # pragma: no cover - network/provider behavior
            if self._is_timeout_error(exc):
                raise APITimeoutError(
                    "Audio transcription timed out. Please retry with a shorter recording."
                ) from exc
            if self._is_model_error(exc):
                raise AIEngineError(
                    "Configured Gemini model does not support the requested operation."
                ) from exc
            raise AIEngineError(f"Audio transcription failed: {exc}") from exc

        transcript = self._extract_text(response).strip()
        if not transcript:
            raise InvalidAIResponseError("Transcription failed: empty transcript returned.")
        return transcript

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Safely extract text from a Gemini response object."""
        text = getattr(response, "text", None)
        if text and isinstance(text, str):
            return text.strip()
        return str(response).strip()

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        """Detect provider timeout variants in a resilient way."""
        message = str(exc).lower()
        timeout_signals = (
            "timeout",
            "timed out",
            "deadline",
            "504",
            "read operation timed out",
        )
        return any(signal in message for signal in timeout_signals)

    @staticmethod
    def _is_model_error(exc: Exception) -> bool:
        """Detect model-not-found responses for clearer remediation."""
        message = str(exc).lower()
        not_found_combo = "model" in message and "not found" in message
        unsupported_combo = (
            "not supported for generatecontent" in message
            or "unsupported model" in message
        )
        return not_found_combo or unsupported_combo

    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse strict JSON response and validate key structure."""
        cleaned = response_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not json_match:
                raise InvalidAIResponseError(
                    "AI response format was invalid: JSON object not found."
                )
            try:
                payload = json.loads(json_match.group(0))
            except json.JSONDecodeError as exc:
                raise InvalidAIResponseError(
                    "AI response format was invalid: unable to parse JSON."
                ) from exc

        required_keys = {
            "refined_answer_english",
            "refined_answer_local",
            "technical_keywords",
            "delivery_tip",
            "technical_suggestion",
            "follow_up_questions",
            "behavioral_question",
            "deep_dive_question",
            "confidence_scores",
        }
        missing = required_keys - payload.keys()
        if missing:
            raise InvalidAIResponseError(
                f"AI response missing required fields: {', '.join(sorted(missing))}."
            )
        return payload

    def _build_result(self, payload: Dict[str, Any]) -> PitchAnalysisResult:
        """Coerce model JSON into validated dataclass fields."""
        technical_keywords = payload.get("technical_keywords", [])
        if not isinstance(technical_keywords, list) or len(technical_keywords) < 3:
            raise InvalidAIResponseError(
                "AI response format was invalid: technical_keywords must include 3 items."
            )
        technical_keywords = [str(item).strip() for item in technical_keywords[:3]]

        follow_up = payload.get("follow_up_questions", [])
        if not isinstance(follow_up, list) or len(follow_up) < 3:
            raise InvalidAIResponseError(
                "AI response format was invalid: follow_up_questions must include 3 items."
            )
        follow_up = [str(item).strip() for item in follow_up[:3]]

        scores_raw = payload.get("confidence_scores", {})
        if not isinstance(scores_raw, dict):
            raise InvalidAIResponseError(
                "AI response format was invalid: confidence_scores must be an object."
            )
        scores = ConfidenceScores(
            clarity=self._score_in_range(scores_raw, "clarity"),
            technical_depth=self._score_in_range(scores_raw, "technical_depth"),
            structure=self._score_in_range(scores_raw, "structure"),
        )

        return PitchAnalysisResult(
            refined_answer_english=str(payload["refined_answer_english"]).strip(),
            refined_answer_local=str(payload["refined_answer_local"]).strip(),
            technical_keywords=technical_keywords,
            delivery_tip=str(payload["delivery_tip"]).strip(),
            technical_suggestion=str(payload["technical_suggestion"]).strip(),
            follow_up_questions=follow_up,
            behavioral_question=str(payload["behavioral_question"]).strip(),
            deep_dive_question=str(payload["deep_dive_question"]).strip(),
            confidence_scores=scores,
        )

    @staticmethod
    def _score_in_range(scores: Dict[str, Any], key: str) -> int:
        """Return score coerced to int and validated to 1-10."""
        if key not in scores:
            raise InvalidAIResponseError(
                f"AI response format was invalid: confidence score '{key}' missing."
            )
        try:
            value = int(float(scores[key]))
        except (TypeError, ValueError) as exc:
            raise InvalidAIResponseError(
                f"AI response format was invalid: confidence score '{key}' is not numeric."
            ) from exc
        if value < 1 or value > 10:
            raise InvalidAIResponseError(
                f"AI response format was invalid: confidence score '{key}' must be 1-10."
            )
        return value
