"""
Voice & Text Data Analysis Router.

Endpoints for dataset ingestion, database schema inspection,
and voice/text driven natural language to SQL analytics with SQLite3 execution.
Supports both English and Arabic language inputs.
"""

from pathlib import Path
import tempfile
from typing import Optional, List, Any, Dict
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from pydantic import BaseModel

from src.tools.data_analyzer import SQLiteDataAnalyzer
from src.tools.voice_transcript import VoiceTranscript
from src.utils.transcription_correction import TranscriptionCorrection
from src.core.llm_client import LLMClient

router = APIRouter(prefix="/api/analysis", tags=["Voice & Text Data Analysis"])

_data_analyzer: Optional[SQLiteDataAnalyzer] = None
_transcriber: Optional[VoiceTranscript] = None
_corrector: Optional[TranscriptionCorrection] = None


def get_analyzer() -> SQLiteDataAnalyzer:
    global _data_analyzer
    if _data_analyzer is None:
        _data_analyzer = SQLiteDataAnalyzer()
    return _data_analyzer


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


class TextQueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    user_query: str
    generated_sql: str
    success: bool
    columns: List[str]
    rows: List[List[Any]]
    row_count: int
    explanation: str
    error: Optional[str] = None
    transcription: Optional[str] = None


class DatasetUploadResponse(BaseModel):
    table_name: str
    message: str


@router.post("/upload-dataset", response_model=DatasetUploadResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    table_name: Optional[str] = Form(None)
):
    """Upload a CSV dataset file and ingest it into SQLite table."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    t_name = table_name or Path(file.filename).stem
    analyzer = get_analyzer()
    try:
        contents = await file.read()
        import io
        created_table = analyzer.load_csv(io.BytesIO(contents), t_name)
        return DatasetUploadResponse(
            table_name=created_table,
            message=f"Successfully imported dataset into table '{created_table}'"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {str(e)}")


@router.get("/tables")
async def get_database_schema():
    """Get database schema, available tables, columns, and sample rows."""
    analyzer = get_analyzer()
    return {"schema": analyzer.get_schema()}


@router.post("/query-text", response_model=QueryResponse)
async def query_data_by_text(request: TextQueryRequest):
    """
    Analyze dataset using natural language query (English or Arabic).
    Converts query to SQL, executes on SQLite3, and explains results.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query text cannot be empty")

    analyzer = get_analyzer()
    res = analyzer.analyze_query(request.query)

    return QueryResponse(
        user_query=request.query,
        generated_sql=res["query"],
        success=res["success"],
        columns=res["columns"],
        rows=res["rows"],
        row_count=res["row_count"],
        explanation=res.get("explanation", ""),
        error=res.get("error")
    )


@router.post("/query-voice", response_model=QueryResponse)
async def query_data_by_voice(
    file: UploadFile = File(...),
    correct_transcription: bool = Form(True)
):
    """
    Analyze dataset using natural language voice input (English or Arabic).
    Pipeline: Voice -> Faster-Whisper -> Text -> LLM SQL -> SQLite3 -> Result Explanation
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio file uploaded")

    suffix = Path(file.filename).suffix or ".wav"
    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        transcriber = get_transcriber()
        raw_text = transcriber.transcribe(tmp_path)

        query_text = raw_text
        if correct_transcription and raw_text.strip():
            corrector = get_corrector()
            query_text = corrector.correct(raw_text)

        Path(tmp_path).unlink(missing_ok=True)

        if not query_text.strip():
            raise HTTPException(status_code=400, detail="No speech detected in audio file")

        analyzer = get_analyzer()
        res = analyzer.analyze_query(query_text)

        return QueryResponse(
            user_query=query_text,
            generated_sql=res["query"],
            success=res["success"],
            columns=res["columns"],
            rows=res["rows"],
            row_count=res["row_count"],
            explanation=res.get("explanation", ""),
            error=res.get("error"),
            transcription=raw_text
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Voice data analysis failed: {str(e)}")
