# ProPitch AI - From Thought to Boardroom

AI-powered interview refinement app that converts mixed-language answers (Tamil/Hindi/Telugu + English) into polished corporate English responses, provides coaching feedback, generates interview questions, and exports a professional PDF report.

## Features
- Transmutation engine:
  - Professional corporate English rewrite
  - Professional local-language rewrite (Tamil/Hindi/Telugu/English profile based)
  - 3 key technical keywords
  - 1 delivery coaching tip
  - 1 technical improvement suggestion
- Voice input:
  - Record answer with microphone or upload audio file
  - Gemini-powered mixed-language transcription before refinement
- Practice mode:
  - 3 follow-up interview questions
  - 1 behavioral question
  - 1 technical deep-dive question
- Confidence scoring (1-10):
  - Clarity
  - Technical Depth
  - Structure
- PDF export with refined output, coaching insights, and generated questions
- Robust error handling:
  - Missing API key
  - Empty input
  - API timeout
  - Invalid response format

## Project Structure
```text
pro_pitch_ai/
│── app.py
│── services/
│   ├── ai_engine.py
│   ├── prompt_builder.py
│   ├── pdf_generator.py
│── utils/
│   ├── language_support.py
│── .env
│── requirements.txt
│── README.md
```

## Prerequisites
- Python 3.11+ (validated with Python 3.11.9)
- Gemini API key

## Setup (Windows)
1. Open PowerShell in `pro_pitch_ai` directory.
2. Create virtual environment:
   ```powershell
   python -m venv .venv
   ```
3. Activate virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
4. Upgrade pip:
   ```powershell
   python -m pip install --upgrade pip
   ```
5. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
6. Configure environment:
   - `.env` is included.
   - Ensure `GEMINI_API_KEY` is valid for your account.
   - Default model is `models/gemini-2.5-flash` and can be changed using `GEMINI_MODEL`.

## Run the App
```powershell
streamlit run app.py
```

## Audio Workflow
1. Select `Audio` mode in the app.
2. Record your answer or upload an audio file.
3. The app transcribes speech, then generates:
   - corporate English refined answer
   - local-language refined answer
   - coaching, questions, and confidence scores

## Audio Stability Tips
- If browser recording causes page freeze/unresponsive behavior, use **Upload audio** (recommended path).
- Keep recordings short (30-60 seconds).
- Keep audio under **8 MB**.
- Use the two-step flow:
  1. `Transcribe Audio`
  2. `Refine Transcribed Pitch`

## Prompt Design Guarantees
The prompt engineering is designed to:
- Avoid word-by-word translation
- Produce interview-ready corporate English
- Preserve technical authenticity
- Improve clarity without fabricating metrics
- Keep tone confident and realistic without exaggeration

## Notes
- Keep `.env` private and do not commit real keys to public repositories.
- If Gemini returns malformed output, the app surfaces a clear format error and asks for retry.
