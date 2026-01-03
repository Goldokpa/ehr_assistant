"""Browser automation endpoints."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config.settings import settings
from services.browser_automation import browser_automation_service
from utils.logging import audit_logger

router = APIRouter()


class SyncRequest(BaseModel):
    """Request model for EHR sync."""
    session_id: str
    ehr_url: str
    confirm: bool = False


@router.post("/automation/sync")
async def sync_to_ehr(request: SyncRequest) -> JSONResponse:
    """
    Sync HPI to EHR (requires confirmation).

    Args:
        request: Sync request with session_id and EHR URL

    Returns:
        Sync result
    """
    if not request.confirm:
        raise HTTPException(
            status_code=400,
            detail="Sync requires explicit confirmation. Set confirm=true"
        )
    
    # Get HPI from session (would need session storage)
    # For now, placeholder
    from api.routes.hpi import session_storage
    
    if request.session_id not in session_storage:
        raise HTTPException(status_code=404, detail="Session not found")
    
    hpi = session_storage[request.session_id]["hpi"]
    
    try:
        # Navigate to EHR
        nav_result = await browser_automation_service.navigate_to_ehr(request.ehr_url)
        
        if not nav_result["success"]:
            raise HTTPException(status_code=500, detail="Could not connect to EHR")
        
        # Fill HPI
        result = await browser_automation_service.fill_hpi(hpi, request.session_id)
        
        return JSONResponse(result)
        
    except Exception as e:
        audit_logger.log_error(
            session_id=request.session_id,
            error_type="ehr_sync_error",
            error_message=str(e)
        )
        raise HTTPException(status_code=500, detail=f"EHR sync error: {str(e)}")


@router.get("/automation/status")
async def get_automation_status() -> JSONResponse:
    """Get browser automation status."""
    adapter = browser_automation_service.current_adapter
    return JSONResponse({
        "browser_launched": browser_automation_service.browser is not None,
        "adapter_loaded": adapter is not None,
        "adapter_name": adapter.get_ehr_name() if adapter else None,
        "is_paused": browser_automation_service.is_paused,
        "safe_mode": settings.safe_mode
    })


@router.post("/automation/pause")
async def pause_automation() -> JSONResponse:
    """Pause browser automation."""
    await browser_automation_service.pause()
    return JSONResponse({"status": "paused"})


@router.post("/automation/resume")
async def resume_automation() -> JSONResponse:
    """Resume browser automation."""
    await browser_automation_service.resume()
    return JSONResponse({"status": "resumed"})


@router.get("/automation/debug")
async def get_policy_debug() -> JSONResponse:
    """Get policy debug information."""
    debug_info = await browser_automation_service.get_policy_debug_info()
    return JSONResponse(debug_info)

