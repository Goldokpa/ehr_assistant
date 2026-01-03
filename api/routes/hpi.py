"""HPI extraction and management endpoints."""
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from models.hpi_schema import CompletenessResult, HPI, ManualEditRequest
from services.chunker_service import chunker_service
from services.completeness_checker import completeness_checker
from services.field_detector import field_detector
from services.llm_service import llm_service
from utils.logging import audit_logger

router = APIRouter()

# In-memory session storage (in production, use database or Redis)
session_storage: Dict[str, Dict[str, Any]] = {}


class ExtractHPIRequest(BaseModel):
    """Request model for HPI extraction."""
    session_id: str
    transcript: str
    specialty: Optional[str] = "general"


@router.post("/hpi/extract", response_model=HPI)
async def extract_hpi(request: ExtractHPIRequest) -> HPI:
    """
    Extract HPI structure from transcript.

    Args:
        request: Extraction request with transcript

    Returns:
        Extracted HPI structure
    """
    try:
        # Chunk transcript
        chunks = chunker_service.chunk_text(request.transcript)
        
        # Extract fields using rule-based detector
        hpi, ambiguous_fields = field_detector.extract_fields(request.transcript, chunks)
        
        # Resolve ambiguous fields using LLM if available
        if ambiguous_fields and llm_service.is_ready():
            hpi = llm_service.resolve_ambiguous_fields(
                hpi, ambiguous_fields, request.transcript, request.session_id
            )
        
        # Store in session
        session_storage[request.session_id] = {
            "hpi": hpi,
            "transcript": request.transcript,
            "chunks": chunks
        }
        
        # Log extraction
        audit_logger.log_hpi_extraction(
            session_id=request.session_id,
            hpi_data=hpi.model_dump(),
            extraction_method="rule_based_llm" if ambiguous_fields else "rule_based"
        )
        
        return hpi
        
    except Exception as e:
        audit_logger.log_error(
            session_id=request.session_id,
            error_type="hpi_extraction_error",
            error_message=str(e)
        )
        raise HTTPException(status_code=500, detail=f"HPI extraction error: {str(e)}")


@router.get("/hpi/{session_id}", response_model=HPI)
async def get_hpi(session_id: str) -> HPI:
    """
    Get current HPI structure for a session.

    Args:
        session_id: Session identifier

    Returns:
        Current HPI structure
    """
    if session_id not in session_storage:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return session_storage[session_id]["hpi"]


@router.put("/hpi/{session_id}/field")
async def edit_hpi_field(session_id: str, edit_request: ManualEditRequest) -> HPI:
    """
    Manually edit a specific HPI field.

    Args:
        session_id: Session identifier
        edit_request: Field edit request

    Returns:
        Updated HPI structure
    """
    if session_id not in session_storage:
        raise HTTPException(status_code=404, detail="Session not found")
    
    hpi = session_storage[session_id]["hpi"]
    
    try:
        # Parse field path (e.g., "hpi.severity" -> hpi.hpi.severity)
        parts = edit_request.field_path.split(".")
        
        if len(parts) == 1:
            # Top-level field
            setattr(hpi, parts[0], edit_request.value)
        elif len(parts) == 2 and parts[0] == "hpi":
            # HPI detail field
            setattr(hpi.hpi, parts[1], edit_request.value)
        else:
            raise ValueError(f"Invalid field path: {edit_request.field_path}")
        
        # Log manual edit
        audit_logger.log_manual_edit(
            session_id=session_id,
            field=edit_request.field_path,
            old_value=None,  # Could store previous value
            new_value=edit_request.value
        )
        
        # Update session storage
        session_storage[session_id]["hpi"] = hpi
        
        return hpi
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error editing field: {str(e)}")


@router.post("/hpi/{session_id}/validate", response_model=CompletenessResult)
async def validate_hpi(session_id: str, specialty: str = "general") -> CompletenessResult:
    """
    Run completeness check on HPI structure.

    Args:
        session_id: Session identifier
        specialty: Medical specialty for template selection

    Returns:
        Completeness check result
    """
    if session_id not in session_storage:
        raise HTTPException(status_code=404, detail="Session not found")
    
    hpi = session_storage[session_id]["hpi"]
    
    result = completeness_checker.check_completeness(hpi, specialty, session_id)
    
    return result

