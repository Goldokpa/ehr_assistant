"""Error recovery and retry endpoints."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Literal

from services.browser_automation import browser_automation_service
from utils.logging import audit_logger

router = APIRouter()


class ErrorRecoveryRequest(BaseModel):
    """Request model for error recovery action."""
    session_id: str
    field_path: str
    action: Literal["retry", "skip", "manual_fill"]
    manual_value: Optional[str] = None


@router.post("/automation/recover")
async def recover_from_error(request: ErrorRecoveryRequest):
    """
    Recover from a browser automation error.
    
    Args:
        request: Recovery request with action type
        
    Returns:
        Recovery result
    """
    if request.action == "retry":
        # Retry the failed action
        # TODO: Implement retry logic with field_path
        return JSONResponse({
            "success": True,
            "action": "retry",
            "message": "Retry attempted"
        })
    
    elif request.action == "skip":
        # Skip the failed field
        audit_logger.log_error(
            session_id=request.session_id,
            error_type="field_skipped",
            error_message=f"Skipped field: {request.field_path}"
        )
        return JSONResponse({
            "success": True,
            "action": "skip",
            "message": f"Field {request.field_path} skipped"
        })
    
    elif request.action == "manual_fill":
        # Manually fill the field with provided value
        if not request.manual_value:
            raise HTTPException(
                status_code=400,
                detail="manual_value is required for manual_fill action"
            )
        
        if not browser_automation_service.current_adapter:
            raise HTTPException(
                status_code=400,
                detail="No EHR adapter loaded"
            )
        
        try:
            result = await browser_automation_service.current_adapter.fill_field(
                request.field_path,
                request.manual_value
            )
            
            audit_logger.log_manual_edit(
                session_id=request.session_id,
                field=request.field_path,
                old_value=None,
                new_value=request.manual_value
            )
            
            return JSONResponse({
                "success": result.get("success", False),
                "action": "manual_fill",
                "result": result
            })
        
        except Exception as e:
            audit_logger.log_error(
                session_id=request.session_id,
                error_type="manual_fill_error",
                error_message=str(e)
            )
            raise HTTPException(status_code=500, detail=f"Manual fill error: {str(e)}")
    
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action: {request.action}. Must be 'retry', 'skip', or 'manual_fill'"
        )


class ErrorResponse(BaseModel):
    """Structured error response."""
    error_type: str
    error_message: str
    field_path: Optional[str] = None
    recovery_options: list[Literal["retry", "skip", "manual_fill"]]
    session_id: str


def create_error_response(
    error_type: str,
    error_message: str,
    session_id: str,
    field_path: Optional[str] = None
) -> ErrorResponse:
    """Create structured error response with recovery options."""
    return ErrorResponse(
        error_type=error_type,
        error_message=error_message,
        field_path=field_path,
        recovery_options=["retry", "skip", "manual_fill"],
        session_id=session_id
    )





