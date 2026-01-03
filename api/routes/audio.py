"""Audio upload and streaming endpoints."""
import tempfile
import uuid
from pathlib import Path
from typing import Set

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

router = APIRouter()

ALLOWED_EXTENSIONS: Set[str] = {".wav", ".mp3", ".flac", ".m4a"}


@router.post("/audio/upload")
async def upload_audio(file: UploadFile = File(...)) -> JSONResponse:
    """
    Upload audio file for transcription.

    Returns:
        Session ID for tracking transcription
    """
    # Validate file type
    file_ext = Path(file.filename or "").suffix.lower()

    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Generate session ID
    session_id = str(uuid.uuid4())
    
    # Save uploaded file temporarily
    temp_dir = Path(tempfile.gettempdir()) / "voice_ehr_audio"
    temp_dir.mkdir(exist_ok=True)
    
    file_path = temp_dir / f"{session_id}{file_ext}"
    
    try:
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return JSONResponse({
            "session_id": session_id,
            "file_path": str(file_path),
            "filename": file.filename,
            "size": len(content)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving file: {str(e)}")


@router.post("/audio/stream")
async def stream_audio() -> JSONResponse:
    """
    Stream audio chunks for real-time transcription.

    Note: This endpoint should be used with WebSocket for real-time streaming.
    """
    return JSONResponse({
        "message": "Use WebSocket endpoint /ws/{session_id} for real-time audio streaming"
    })

