"""
Voice Processing Router.

Endpoints for speech-to-text audio transcription, local audio saving,
and saved audio file management.
"""

from datetime import datetime
from pathlib import Path
import tempfile
from typing import Optional
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from pydantic import BaseModel

from src.tools.voice_transcript import VoiceTranscript
from src.utils.transcription_correction import TranscriptionCorrection
from src.core.llm_client import LLMClient

router = APIRouter(prefix="/api/voice", tags=["Voice & Speech-to-Text"])

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "audio_records"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Lazy singletons for transcriber and corrector
_transcriber: Optional[VoiceTranscript] = None
_corrector: Optional[TranscriptionCorrection] = None


def get_transcriber() -> VoiceTranscript:
    global _transcriber
    if _transcriber is None:
        _transcriber = VoiceTranscript(model_size="small", device="cpu")
    return _transcriber


def get_corrector() -> TranscriptionCorrection:
    global _corrector
    if _corrector is None:
        _corrector = TranscriptionCorrection(LLMClient())
    return _corrector


class TranscribeResponse(BaseModel):
    raw_transcript: str
    corrected_transcript: str
    filename: str


class SavedFileInfo(BaseModel):
    name: str
    path: str
    size_bytes: int
    modified_at: str


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    correct: bool = Form(True)
):
    """Transcribe voice audio file using Faster-Whisper and correct errors with LLM."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    suffix = Path(file.filename).suffix or ".wav"
    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        transcriber = get_transcriber()
        raw_text = transcriber.transcribe(tmp_path)

        corrected_text = raw_text
        if correct and raw_text.strip():
            corrector = get_corrector()
            corrected_text = corrector.correct(raw_text)

        Path(tmp_path).unlink(missing_ok=True)

        return TranscribeResponse(
            raw_transcript=raw_text,
            corrected_transcript=corrected_text,
            filename=file.filename
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@router.post("/save", response_model=SavedFileInfo)
async def save_audio_file(
    file: UploadFile = File(...),
    prefix: Optional[str] = Form("voice")
):
    """Save raw audio bytes to local data directory."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    contents = await file.read()
    ext = Path(file.filename).suffix or ".wav"
    clean_prefix = (prefix or "voice").strip().replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_filename = f"{clean_prefix}_{timestamp}{ext}"
    target_path = DATA_DIR / target_filename

    with open(target_path, "wb") as f:
        f.write(contents)

    stats = target_path.stat()
    return SavedFileInfo(
        name=target_filename,
        path=str(target_path),
        size_bytes=stats.st_size,
        modified_at=datetime.fromtimestamp(stats.st_mtime).isoformat()
    )


@router.get("/saved-files", response_model=list[SavedFileInfo])
async def list_saved_audio_files():
    """List all saved audio files."""
    saved = sorted(
        [f for f in DATA_DIR.glob("*") if f.suffix.lower() in [".wav", ".mp3", ".ogg", ".webm", ".m4a", ".flac"]],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )
    result = []
    for f in saved:
        stats = f.stat()
        result.append(
            SavedFileInfo(
                name=f.name,
                path=str(f),
                size_bytes=stats.st_size,
                modified_at=datetime.fromtimestamp(stats.st_mtime).isoformat()
            )
        )
    return result


@router.delete("/saved-files/{file_name}")
async def delete_audio_file(file_name: str):
    """Delete a saved audio file."""
    target_path = DATA_DIR / file_name
    if not target_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    target_path.unlink()
    return {"message": f"Successfully deleted {file_name}"}
