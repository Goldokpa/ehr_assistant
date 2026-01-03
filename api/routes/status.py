"""System status and configuration endpoints."""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Dict, Any

from config.settings import settings

router = APIRouter()


class SystemStatus(BaseModel):
    """System status response."""
    status: str
    version: str
    components: Dict[str, str]


class Configuration(BaseModel):
    """Configuration response."""
    ehr_adapter: str
    safe_mode: bool
    browser_headless: bool
    ehr_auto_detect: bool


class ConfigurationUpdate(BaseModel):
    """Configuration update request."""
    ehr_adapter: str | None = None
    safe_mode: bool | None = None
    browser_headless: bool | None = None
    ehr_auto_detect: bool | None = None


@router.get("/status", response_model=SystemStatus)
async def get_status():
    """Get system status and health."""
    return SystemStatus(
        status="running",
        version=settings.app_version,
        components={
            "stt": f"whisper-{settings.whisper_model_name}",
            "llm": settings.llm_provider,
            "browser": "playwright",
        }
    )


@router.get("/config", response_model=Configuration)
async def get_config():
    """Get current configuration."""
    return Configuration(
        ehr_adapter=settings.default_ehr_adapter,
        safe_mode=settings.safe_mode,
        browser_headless=settings.browser_headless,
        ehr_auto_detect=settings.ehr_auto_detect
    )


@router.put("/config", response_model=Configuration)
async def update_config(config_update: ConfigurationUpdate):
    """Update configuration."""
    # Update settings (in production, persist to database or config file)
    if config_update.ehr_adapter is not None:
        settings.default_ehr_adapter = config_update.ehr_adapter
    if config_update.safe_mode is not None:
        settings.safe_mode = config_update.safe_mode
    if config_update.browser_headless is not None:
        settings.browser_headless = config_update.browser_headless
    if config_update.ehr_auto_detect is not None:
        settings.ehr_auto_detect = config_update.ehr_auto_detect
    
    return Configuration(
        ehr_adapter=settings.default_ehr_adapter,
        safe_mode=settings.safe_mode,
        browser_headless=settings.browser_headless,
        ehr_auto_detect=settings.ehr_auto_detect
    )

