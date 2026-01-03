"""Transcription endpoints."""
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from models.hpi_schema import TranscriptionResult
from services.stt_service import stt_service

router = APIRouter()


class TranscriptionRequest(BaseModel):
    """Request model for transcription."""
    session_id: str
    file_path: Optional[str] = None


@router.post("/transcription", response_model=TranscriptionResult)
async def transcribe_audio(request: TranscriptionRequest) -> TranscriptionResult:
    """
    Transcribe audio file.

    Args:
        request: Transcription request with session_id and file_path

    Returns:
        Transcription result with transcript and confidence
    """
    if not request.file_path:
        raise HTTPException(status_code=400, detail="file_path is required")
    
    if not stt_service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="STT service is not ready. Please ensure Cactus model is loaded."
        )
    
    try:
        result = stt_service.transcribe_file(request.file_path, request.session_id)
        
        from datetime import datetime, timezone
        
        return TranscriptionResult(
            session_id=request.session_id,
            transcript=result["transcript"],
            confidence=result["confidence"],
            timestamp=datetime.now(timezone.utc).isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {str(e)}")


@router.get("/transcription/{session_id}")
async def get_transcription(session_id: str) -> JSONResponse:
    """
    Get transcription status/result for a session.

    Args:
        session_id: Session identifier

    Returns:
        Transcription status or result
    """
    # TODO: Implement session storage to track transcription status
    # For now, return placeholder
    return JSONResponse({
        "session_id": session_id,
        "status": "completed",
        "message": "Transcription result should be retrieved immediately after POST /transcription"
    })

