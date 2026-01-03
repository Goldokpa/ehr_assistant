"""Completeness checker for HPI validation."""
from typing import Dict, List, Optional

from models.hpi_schema import CompletenessResult, HPI
from utils.logging import audit_logger


class CompletenessChecker:
    """Service for checking HPI completeness using OLDCARTS template."""
    
    def __init__(self) -> None:
        """Initialize completeness checker."""
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict[str, Dict[str, List[str]]]:
        """Load completeness templates for different specialties."""
        return {
            "general": {
                "required_fields": [
                    "chief_complaint",
                    "hpi.onset",
                    "hpi.location",
                    "hpi.severity",
                ],
                "recommended_fields": [
                    "hpi.duration",
                    "hpi.characteristics",
                    "hpi.aggravating_factors",
                    "hpi.relieving_factors",
                    "hpi.radiation",
                    "hpi.timing",
                    "hpi.associated_symptoms",
                    "allergies",
                ],
            },
            "cardiology": {
                "required_fields": [
                    "chief_complaint",
                    "hpi.onset",
                    "hpi.location",
                    "hpi.severity",
                    "hpi.radiation",
                    "hpi.aggravating_factors",
                    "hpi.relieving_factors",
                ],
                "recommended_fields": [
                    "hpi.duration",
                    "hpi.characteristics",
                    "hpi.timing",
                    "hpi.associated_symptoms",
                    "allergies",
                    "pmh",
                ],
            },
            "orthopedic": {
                "required_fields": [
                    "chief_complaint",
                    "hpi.onset",
                    "hpi.location",
                    "hpi.severity",
                    "hpi.aggravating_factors",
                ],
                "recommended_fields": [
                    "hpi.duration",
                    "hpi.characteristics",
                    "hpi.relieving_factors",
                    "hpi.radiation",
                    "hpi.timing",
                    "allergies",
                ],
            },
            "emergency": {
                "required_fields": [
                    "chief_complaint",
                    "hpi.onset",
                    "hpi.location",
                    "hpi.severity",
                ],
                "recommended_fields": [
                    "hpi.duration",
                    "hpi.characteristics",
                    "hpi.associated_symptoms",
                    "allergies",
                ],
            },
        }
    
    def check_completeness(self, hpi: HPI, specialty: str = "general", session_id: Optional[str] = None) -> CompletenessResult:
        """
        Check completeness of HPI structure.
        
        Args:
            hpi: HPI structure to check
            specialty: Medical specialty for template selection
            session_id: Optional session ID for logging
            
        Returns:
            CompletenessResult with score and missing fields
        """
        template = self.templates.get(specialty, self.templates["general"])
        required_fields = template["required_fields"]
        recommended_fields = template["recommended_fields"]
        
        all_fields = required_fields + recommended_fields
        missing_required = []
        missing_recommended = []
        
        # Check each field
        for field_path in all_fields:
            is_present = self._check_field_exists(hpi, field_path)
            
            if field_path in required_fields and not is_present:
                missing_required.append(field_path)
            elif field_path in recommended_fields and not is_present:
                missing_recommended.append(field_path)
        
        # Calculate score
        total_required = len(required_fields)
        total_recommended = len(recommended_fields)
        
        present_required = total_required - len(missing_required)
        present_recommended = total_recommended - len(missing_recommended)
        
        # Score: 70% weight on required, 30% on recommended
        required_score = (present_required / total_required) * 70 if total_required > 0 else 0
        recommended_score = (present_recommended / total_recommended) * 30 if total_recommended > 0 else 0
        
        score = required_score + recommended_score
        
        # Generate prompts for missing fields
        prompts = self._generate_prompts(missing_required + missing_recommended, specialty)
        
        result = CompletenessResult(
            score=round(score, 1),
            missing_fields=missing_required + missing_recommended,
            prompts=prompts
        )
        
        # Log completeness check
        if session_id:
            audit_logger.log_completeness_check(
                session_id=session_id,
                score=score,
                missing_fields=result.missing_fields
            )
        
        return result
    
    def _check_field_exists(self, hpi: HPI, field_path: str) -> bool:
        """
        Check if a field exists and has a value.
        
        Args:
            hpi: HPI structure
            field_path: Dot-separated field path (e.g., "hpi.severity")
            
        Returns:
            True if field exists and has non-empty value
        """
        parts = field_path.split(".")
        
        if len(parts) == 1:
            # Top-level field
            field_name = parts[0]
            if field_name == "chief_complaint":
                return bool(hpi.chief_complaint and hpi.chief_complaint.strip())
            elif field_name == "pmh":
                return len(hpi.pmh) > 0
            elif field_name == "medications":
                return len(hpi.medications) > 0
            elif field_name == "allergies":
                return len(hpi.allergies) > 0
        
        elif len(parts) == 2:
            # Nested field (hpi.*)
            section, field_name = parts
            if section == "hpi":
                value = getattr(hpi.hpi, field_name, None)
                if value is None:
                    return False
                if isinstance(value, str):
                    return bool(value.strip())
                if isinstance(value, list):
                    return len(value) > 0
                return True
        
        return False
    
    def _generate_prompts(self, missing_fields: List[str], specialty: str) -> List[str]:
        """Generate prompts for missing fields."""
        prompt_templates = {
            "hpi.onset": "When did the symptoms start?",
            "hpi.location": "Where is the pain/symptom located?",
            "hpi.severity": "On a scale of 1-10, how severe is the pain?",
            "hpi.duration": "How long have the symptoms been present?",
            "hpi.characteristics": "Can you describe the quality of the pain?",
            "hpi.aggravating_factors": "What makes the symptoms worse?",
            "hpi.relieving_factors": "What makes the symptoms better?",
            "hpi.radiation": "Does the pain radiate anywhere?",
            "hpi.timing": "Is the pain constant or intermittent?",
            "hpi.associated_symptoms": "Are there any associated symptoms?",
            "allergies": "Any known allergies?",
            "chief_complaint": "What brings you in today?",
            "pmh": "Any past medical history?",
            "medications": "What medications are you currently taking?",
        }
        
        prompts = []
        for field in missing_fields:
            prompt = prompt_templates.get(field, f"Please provide information about {field}")
            prompts.append(prompt)
        
        return prompts


# Global completeness checker instance
completeness_checker = CompletenessChecker()

