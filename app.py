"""Streamlit entrypoint for ProPitch AI."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from services.ai_engine import (
    AIEngine,
    AIEngineError,
    APITimeoutError,
    EmptyInputError,
    InvalidAIResponseError,
    InvalidAudioInputError,
    MissingAPIKeyError,
    PitchAnalysisResult,
)
from services.pdf_generator import generate_pitch_pdf
from utils.language_support import get_supported_languages, resolve_local_output_language

load_dotenv()

MAX_AUDIO_BYTES = 8 * 1024 * 1024


@st.cache_resource
def load_engine(api_key: str, model_name: str) -> AIEngine:
    """Cache AI engine initialization across Streamlit reruns."""
    return AIEngine(api_key=api_key, model_name=model_name)


@st.cache_data
def load_languages() -> list[str]:
    """Cache language list for consistent sidebar rendering."""
    return get_supported_languages()


def render_confidence_scores(result: PitchAnalysisResult) -> None:
    """Render confidence dimensions as progress bars."""
    score_map = {
        "Clarity": result.confidence_scores.clarity,
        "Technical Depth": result.confidence_scores.technical_depth,
        "Structure": result.confidence_scores.structure,
    }
    for label, score in score_map.items():
        st.write(f"**{label}**: {score}/10")
        st.progress(score / 10.0)


def _init_state() -> None:
    """Initialize required Streamlit session state values."""
    defaults = {
        "analysis_result": None,
        "raw_answer": "",
        "input_mode": "Text",
        "recorder_enabled": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _extract_audio_payload(audio_file: Any | None) -> tuple[bytes, str]:
    """Extract and validate bytes + mime type from Streamlit uploaded audio."""
    if audio_file is None:
        raise InvalidAudioInputError(
            "No audio provided. Upload audio or enable microphone recorder."
        )

    audio_bytes = audio_file.getvalue()
    if not audio_bytes:
        raise InvalidAudioInputError("Empty audio input. Please retry recording/upload.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise InvalidAudioInputError(
            "Audio is too large. Keep it under 8 MB (roughly under 60s recommended)."
        )

    mime_type = getattr(audio_file, "type", "") or "audio/wav"
    return audio_bytes, mime_type


def _render_audio_input() -> tuple[Any | None, Any | None]:
    """Render audio widgets and return (uploaded_file, recorded_file)."""
    st.caption("Audio mode is optimized for short answers (30-60 seconds).")
    uploaded_audio = st.file_uploader(
        "Upload answer audio (recommended for stability)",
        type=["wav", "mp3", "m4a", "ogg", "webm"],
        help="If browser recording causes freezing, use upload mode.",
    )

    st.session_state.recorder_enabled = st.checkbox(
        "Enable browser microphone recorder (experimental)",
        value=st.session_state.recorder_enabled,
    )

    recorded_audio = None
    if st.session_state.recorder_enabled:
        recorded_audio = st.audio_input("Record your interview answer")

    return uploaded_audio, recorded_audio


def _run_transcription(
    engine: AIEngine,
    selected_audio: Any | None,
    selected_language: str,
) -> None:
    """Run transcription and store transcript into session state."""
    audio_bytes, mime_type = _extract_audio_payload(selected_audio)
    with st.spinner("Transcribing audio answer..."):
        transcript = engine.transcribe_audio(
            audio_bytes=audio_bytes,
            mime_type=mime_type,
            input_language=selected_language,
        )
    st.session_state.raw_answer = transcript


def _run_refinement(
    engine: AIEngine,
    job_role: str,
    selected_language: str,
) -> None:
    """Run text refinement/coaching from current raw answer."""
    local_output_language = resolve_local_output_language(selected_language)
    with st.spinner("Refining answer and generating coaching insights..."):
        st.session_state.analysis_result = engine.transmute_answer(
            raw_answer=st.session_state.raw_answer,
            job_role=job_role,
            input_language=selected_language,
            local_output_language=local_output_language,
        )


def main() -> None:
    """Run Streamlit UI."""
    st.set_page_config(
        page_title="ProPitch AI - From Thought to Boardroom",
        page_icon=":briefcase:",
        layout="wide",
    )
    st.title("ProPitch AI - From Thought to Boardroom")
    st.caption(
        "Transform mixed-language interview thoughts into polished corporate English pitches."
    )

    _init_state()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash").strip()

    with st.sidebar:
        st.header("Interview Settings")
        job_role = st.text_input("Target Job Role", value="Software Engineer")
        selected_language = st.selectbox("Input Language Profile", load_languages())
        st.markdown("---")
        st.caption("Set your role context before refining an answer.")

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Interview Input")
        input_mode = st.radio(
            "Choose input mode",
            options=["Text", "Audio"],
            horizontal=True,
            index=0 if st.session_state.input_mode == "Text" else 1,
        )
        st.session_state.input_mode = input_mode

        if input_mode == "Text":
            raw_answer = st.text_area(
                "Paste your raw answer (Tamil/Hindi/Telugu + English supported):",
                height=240,
                value=st.session_state.raw_answer,
                placeholder=(
                    "Example: Na project la microservices architecture use pannom, and I "
                    "handled deployment issues with CI/CD pipeline..."
                ),
            )
            if st.button("Refine My Pitch", type="primary", use_container_width=True):
                try:
                    if not api_key:
                        raise MissingAPIKeyError(
                            "Missing API key. Add GEMINI_API_KEY in your .env file."
                        )
                    st.session_state.raw_answer = raw_answer
                    engine = load_engine(api_key=api_key, model_name=model_name)
                    _run_refinement(
                        engine=engine,
                        job_role=job_role,
                        selected_language=selected_language,
                    )
                except EmptyInputError as exc:
                    st.warning(str(exc))
                except MissingAPIKeyError as exc:
                    st.error(str(exc))
                except APITimeoutError as exc:
                    st.error(str(exc))
                except InvalidAIResponseError as exc:
                    st.error(f"Model returned an invalid format. Details: {exc}")
                except AIEngineError as exc:
                    st.error(str(exc))
                except Exception as exc:  # pragma: no cover
                    st.error(f"Unexpected error: {exc}")

        if input_mode == "Audio":
            uploaded_audio, recorded_audio = _render_audio_input()

            transcribe_clicked = st.button(
                "Transcribe Audio",
                type="secondary",
                use_container_width=True,
            )
            if transcribe_clicked:
                try:
                    if not api_key:
                        raise MissingAPIKeyError(
                            "Missing API key. Add GEMINI_API_KEY in your .env file."
                        )
                    engine = load_engine(api_key=api_key, model_name=model_name)
                    selected_audio = uploaded_audio if uploaded_audio is not None else recorded_audio
                    _run_transcription(
                        engine=engine,
                        selected_audio=selected_audio,
                        selected_language=selected_language,
                    )
                    st.success("Transcription complete. Review the text and refine.")
                except InvalidAudioInputError as exc:
                    st.warning(str(exc))
                except MissingAPIKeyError as exc:
                    st.error(str(exc))
                except APITimeoutError as exc:
                    st.error(str(exc))
                except InvalidAIResponseError as exc:
                    st.error(f"Transcription response was invalid. Details: {exc}")
                except AIEngineError as exc:
                    st.error(str(exc))
                except Exception as exc:  # pragma: no cover
                    st.error(f"Unexpected error: {exc}")

            transcript = st.text_area(
                "Transcribed answer (editable)",
                value=st.session_state.raw_answer,
                height=180,
                placeholder="Transcript appears here after clicking Transcribe Audio.",
            )

            refine_disabled = not transcript.strip()
            if st.button(
                "Refine Transcribed Pitch",
                type="primary",
                use_container_width=True,
                disabled=refine_disabled,
            ):
                try:
                    if not api_key:
                        raise MissingAPIKeyError(
                            "Missing API key. Add GEMINI_API_KEY in your .env file."
                        )
                    st.session_state.raw_answer = transcript
                    engine = load_engine(api_key=api_key, model_name=model_name)
                    _run_refinement(
                        engine=engine,
                        job_role=job_role,
                        selected_language=selected_language,
                    )
                except EmptyInputError as exc:
                    st.warning(str(exc))
                except MissingAPIKeyError as exc:
                    st.error(str(exc))
                except APITimeoutError as exc:
                    st.error(str(exc))
                except InvalidAIResponseError as exc:
                    st.error(f"Model returned an invalid format. Details: {exc}")
                except AIEngineError as exc:
                    st.error(str(exc))
                except Exception as exc:  # pragma: no cover
                    st.error(f"Unexpected error: {exc}")

    with right_col:
        st.subheader("Refined Boardroom Pitch")
        result = st.session_state.analysis_result
        if not result:
            st.info("Run refinement to view polished answer, coaching, and questions.")
            return

        st.markdown("### Professional Corporate English Version")
        st.markdown(result.refined_answer_english)
        st.markdown("### Professional Local-Language Version")
        st.markdown(result.refined_answer_local)

        st.markdown("### Key Technical Keywords")
        for keyword in result.technical_keywords:
            st.markdown(f"- {keyword}")

        st.markdown("### Coaching Feedback")
        st.markdown(f"- **Delivery Tip:** {result.delivery_tip}")
        st.markdown(f"- **Technical Improvement:** {result.technical_suggestion}")

        st.markdown("### Practice Mode Questions")
        for idx, question in enumerate(result.follow_up_questions, start=1):
            st.markdown(f"{idx}. {question}")
        st.markdown(f"- **Behavioral:** {result.behavioral_question}")
        st.markdown(f"- **Technical Deep-Dive:** {result.deep_dive_question}")

        st.markdown("### Confidence Scoring")
        render_confidence_scores(result)

        pdf_data = generate_pitch_pdf(
            result=result,
            job_role=job_role,
            input_language=selected_language,
            raw_answer=st.session_state.raw_answer,
        )
        st.download_button(
            label="Download PDF Report",
            data=pdf_data,
            file_name="pro_pitch_ai_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
