"""Configuration management using Pydantic Settings."""
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    app_name: str = "Voice EHR Assistant"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    
    # CORS
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    cors_allow_credentials: bool = True
    
    # Whisper STT
    whisper_model_name: str = "tiny"  # Options: tiny, base, small, medium, large
    whisper_device: str = "cuda"  # cpu or cuda (auto-detects if cuda available)
    
    # LLM / Policy Model (VLM)
    llm_provider: str = "huggingface"  # huggingface for VLM
    llm_model_path: str = "models/vlm_policy"
    llm_device: str = "cuda"  # Use CUDA if available, falls back to CPU
    vlm_vision_model: str = "openai/clip-vit-base-patch32"  # Vision encoder model
    vlm_llm_model: str = "liquid-ai/LFM2-350M"  # LLM for action generation (Liquid AI smaller model)
    huggingface_model_name: str = "liquid-ai/LFM2-350M"  # HF model for policy
    use_hf_grpo_trainer: bool = True  # Use Hugging Face TRL GRPO trainer
    
    # Note: Fine-tuning configuration is in config/training_config.py
    # Use FineTuningConfig for training-specific parameters
    
    # Browser Automation
    browser_headless: bool = True
    browser_timeout: int = 30000
    ehr_auto_detect: bool = True
    safe_mode: bool = True
    use_policy_model: bool = False  # Enable policy model for action selection
    
    # EHR Adapter
    default_ehr_adapter: str = "auto"  # auto, epic, cerner, emis
    
    # Security
    encrypt_logs: bool = True
    log_retention_days: int = 90
    
    # Session Management
    session_timeout_minutes: int = 60
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    @property
    def cors_origins_list(self) -> List[str]:
        """Parse CORS origins string into list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


# Global settings instance
settings = Settings()

