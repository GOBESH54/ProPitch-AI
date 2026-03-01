"""PDF generation utilities for ProPitch AI."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import List

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from services.ai_engine import PitchAnalysisResult


def _to_numbered_lines(items: List[str]) -> str:
    """Convert a list of strings into a HTML-safe numbered block."""
    return "<br/>".join(f"{idx}. {text}" for idx, text in enumerate(items, start=1))


def generate_pitch_pdf(
    result: PitchAnalysisResult,
    job_role: str,
    input_language: str,
    raw_answer: str,
) -> bytes:
    """Build a formatted PDF report and return its binary content."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    section_title = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading3"],
        spaceAfter=6,
        spaceBefore=8,
    )
    body = styles["BodyText"]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    story = [
        Paragraph("ProPitch AI Report - From Thought to Boardroom", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"<b>Generated:</b> {generated_at}", body),
        Paragraph(f"<b>Target Role:</b> {job_role}", body),
        Paragraph(f"<b>Input Language:</b> {input_language}", body),
        Spacer(1, 10),
        Paragraph("Raw Answer", section_title),
        Paragraph(raw_answer.strip() or "-", body),
        Spacer(1, 8),
        Paragraph("Professional Corporate English Version", section_title),
        Paragraph(result.refined_answer_english or "-", body),
        Spacer(1, 8),
        Paragraph("Professional Local-Language Version", section_title),
        Paragraph(result.refined_answer_local or "-", body),
        Spacer(1, 8),
        Paragraph("Key Technical Keywords", section_title),
        Paragraph(", ".join(result.technical_keywords), body),
        Spacer(1, 8),
        Paragraph("Coaching Feedback", section_title),
        Paragraph(f"<b>Delivery Tip:</b> {result.delivery_tip}", body),
        Paragraph(f"<b>Technical Improvement:</b> {result.technical_suggestion}", body),
        Spacer(1, 8),
        Paragraph("Practice Mode Questions", section_title),
        Paragraph(
            f"<b>Follow-up Questions:</b><br/>{_to_numbered_lines(result.follow_up_questions)}",
            body,
        ),
        Paragraph(f"<b>Behavioral Question:</b> {result.behavioral_question}", body),
        Paragraph(f"<b>Technical Deep-Dive:</b> {result.deep_dive_question}", body),
        Spacer(1, 8),
        Paragraph("Confidence Scoring", section_title),
        Paragraph(f"Clarity: {result.confidence_scores.clarity}/10", body),
        Paragraph(
            f"Technical Depth: {result.confidence_scores.technical_depth}/10",
            body,
        ),
        Paragraph(f"Structure: {result.confidence_scores.structure}/10", body),
    ]

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
