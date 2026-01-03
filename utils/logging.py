"""Responsible AI audit logging with encryption support."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import settings


class AuditLogger:
    """Audit logger for Responsible AI compliance."""
    
    def __init__(self, log_dir: str = "logs") -> None:
        """Initialize audit logger."""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.encrypt = settings.encrypt_logs

        # Set up standard logging
        self.logger = logging.getLogger("audit")
        self.logger.setLevel(getattr(logging, settings.log_level))

        if not self.logger.handlers:
            handler = logging.FileHandler(
                self.log_dir / f"audit_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log"
            )
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def log_transcription(
        self,
        session_id: str,
        transcript: str,
        confidence: float,
        audio_duration: Optional[float] = None
    ) -> None:
        """Log transcription event."""
        event = {
            "event_type": "transcription",
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "transcript_length": len(transcript),
            "confidence": confidence,
            "audio_duration": audio_duration,
        }
        self._write_log(event)
        self.logger.info(f"Transcription: session={session_id}, confidence={confidence:.2f}")
    
    def log_hpi_extraction(
        self,
        session_id: str,
        hpi_data: Dict[str, Any],
        extraction_method: str
    ) -> None:
        """Log HPI extraction event."""
        event = {
            "event_type": "hpi_extraction",
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "extraction_method": extraction_method,
            "fields_extracted": list(hpi_data.keys()) if isinstance(hpi_data, dict) else [],
        }
        self._write_log(event)
        self.logger.info(f"HPI Extraction: session={session_id}, method={extraction_method}")
    
    def log_browser_action(
        self,
        session_id: str,
        action_type: str,
        target_element: str,
        success: bool,
        error: Optional[str] = None,
        explainability: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log browser automation action."""
        event = {
            "event_type": "browser_action",
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action_type": action_type,
            "target_element": target_element,
            "success": success,
            "error": error,
            "explainability": explainability,
        }
        self._write_log(event)
        level = logging.INFO if success else logging.ERROR
        self.logger.log(
            level,
            f"Browser Action: session={session_id}, action={action_type}, success={success}"
        )
    
    def log_completeness_check(
        self,
        session_id: str,
        score: float,
        missing_fields: List[str]
    ) -> None:
        """Log completeness check result."""
        event = {
            "event_type": "completeness_check",
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "score": score,
            "missing_fields": missing_fields,
        }
        self._write_log(event)
        self.logger.info(f"Completeness: session={session_id}, score={score:.1f}%")
    
    def log_manual_edit(
        self,
        session_id: str,
        field: str,
        old_value: Any,
        new_value: Any
    ) -> None:
        """Log manual field edit."""
        event = {
            "event_type": "manual_edit",
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "field": field,
            "value_changed": True,
        }
        self._write_log(event)
        self.logger.info(f"Manual Edit: session={session_id}, field={field}")
    
    def log_error(
        self,
        session_id: str,
        error_type: str,
        error_message: str,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log error event."""
        event = {
            "event_type": "error",
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error_type": error_type,
            "error_message": error_message,
            "context": context,
        }
        self._write_log(event)
        self.logger.error(f"Error: session={session_id}, type={error_type}, message={error_message}")
    
    def _write_log(self, event: Dict[str, Any]) -> None:
        """Write log entry to file."""
        log_file = self.log_dir / f"audit_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

        # TODO: Add encryption if settings.encrypt_logs is True
        # This would use utils.encryption to encrypt the log file


# Global audit logger instance
audit_logger = AuditLogger()

