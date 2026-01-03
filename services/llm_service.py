"""Edge LLM service for entity normalization and ambiguous field resolution."""
import json
import logging
from typing import Any, Dict, List, Optional

from config.settings import settings
from models.hpi_schema import HPI
from utils.logging import audit_logger

logger = logging.getLogger(__name__)


class LLMService:
    """Service for edge LLM inference for HPI field normalization."""
    
    def __init__(self) -> None:
        """Initialize LLM service."""
        self.provider = settings.llm_provider
        self.model_path = settings.llm_model_path
        self.device = settings.llm_device
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load LLM model based on provider."""
        try:
            if self.provider == "ollama":
                self._load_ollama_model()
            elif self.provider == "llama_cpp":
                self._load_llama_cpp_model()
            elif self.provider == "onnx":
                self._load_onnx_model()
            else:
                logger.warning("Unknown LLM provider: %s", self.provider)
                self.model = None
        except Exception as e:
            logger.error("Error loading LLM model: %s", e)
            self.model = None

    def _load_ollama_model(self) -> None:
        """Load Ollama model (placeholder)."""
        # TODO: Implement Ollama integration
        # import ollama
        # self.model = ollama.Model(model_name=self.model_path)
        logger.info("Ollama LLM model loading (placeholder)")
        self.model = None

    def _load_llama_cpp_model(self) -> None:
        """Load Llama.cpp model (placeholder)."""
        # TODO: Implement Llama.cpp integration
        # from llama_cpp import Llama
        # self.model = Llama(model_path=self.model_path)
        logger.info("Llama.cpp LLM model loading (placeholder)")
        self.model = None

    def _load_onnx_model(self) -> None:
        """Load ONNX model (placeholder)."""
        # TODO: Implement ONNX runtime integration
        # import onnxruntime as ort
        # self.model = ort.InferenceSession(self.model_path)
        logger.info("ONNX LLM model loading (placeholder)")
        self.model = None
    
    def normalize_entities(self, text: str, field_type: str, session_id: str) -> Dict[str, Any]:
        """
        Normalize entities using LLM.
        
        Args:
            text: Text to normalize
            field_type: Type of field (e.g., "location", "severity")
            session_id: Session ID for logging
            
        Returns:
            Dictionary with normalized value and explainability info
        """
        if not self.model:
            # Fallback: return original text
            return {
                "normalized_value": text,
                "confidence": 0.5,
                "reasoning": "LLM model not available, using original value"
            }
        
        # Build prompt for normalization
        prompt = self._build_normalization_prompt(text, field_type)
        
        # Get LLM response
        response = self._infer(prompt)
        
        # Parse response
        normalized = self._parse_normalization_response(response, field_type)
        
        # Log explainability
        audit_logger.log_hpi_extraction(
            session_id=session_id,
            hpi_data={"field": field_type, "normalized": normalized},
            extraction_method=f"llm_{self.provider}"
        )
        
        return normalized
    
    def resolve_ambiguous_fields(self, hpi: HPI, ambiguous_fields: List[str], transcript: str, session_id: str) -> HPI:
        """
        Resolve ambiguous fields using LLM.
        
        Args:
            hpi: Current HPI structure
            ambiguous_fields: List of field names that need resolution
            transcript: Original transcript text
            session_id: Session ID for logging
            
        Returns:
            Updated HPI with resolved fields
        """
        if not self.model or not ambiguous_fields:
            return hpi
        
        # Build prompt for field resolution
        prompt = self._build_resolution_prompt(hpi, ambiguous_fields, transcript)
        
        # Get LLM response
        response = self._infer(prompt)
        
        # Parse and update HPI
        resolved_values = self._parse_resolution_response(response, ambiguous_fields)
        
        # Update HPI with resolved values
        for field_name, value_info in resolved_values.items():
            if value_info.get("value"):
                # Set field value in HPI structure
                if hasattr(hpi.hpi, field_name):
                    setattr(hpi.hpi, field_name, value_info["value"])
        
        # Log extraction
        audit_logger.log_hpi_extraction(
            session_id=session_id,
            hpi_data={"resolved_fields": ambiguous_fields},
            extraction_method=f"llm_resolution_{self.provider}"
        )
        
        return hpi
    
    def _build_normalization_prompt(self, text: str, field_type: str) -> str:
        """Build prompt for entity normalization."""
        field_examples = {
            "location": {
                "examples": [
                    ("substernal", "central chest"),
                    ("epigastric", "upper abdomen"),
                    ("left chest", "left chest"),
                ],
                "description": "Normalize anatomical locations to standard medical terminology"
            },
            "severity": {
                "examples": [
                    ("mild", "1-3/10"),
                    ("moderate", "4-6/10"),
                    ("severe", "7-10/10"),
                ],
                "description": "Normalize severity descriptions to numeric scale or standard terms"
            },
            "onset": {
                "examples": [
                    ("yesterday", "1 day ago"),
                    ("this morning", "today"),
                ],
                "description": "Normalize time expressions to standard format"
            }
        }
        
        examples = field_examples.get(field_type, {}).get("examples", [])
        description = field_examples.get(field_type, {}).get("description", "Normalize the value")
        
        prompt = f"""Normalize the following medical field value:

Field Type: {field_type}
Description: {description}
Input: {text}

Examples:
"""
        for input_ex, output_ex in examples:
            prompt += f"  Input: {input_ex} -> Output: {output_ex}\n"
        
        prompt += f"\nNormalized Output: "
        
        return prompt
    
    def _build_resolution_prompt(self, hpi: HPI, ambiguous_fields: List[str], transcript: str) -> str:
        """Build prompt for ambiguous field resolution."""
        prompt = f"""Extract the following HPI fields from the medical transcript:

Missing/Ambiguous Fields: {', '.join(ambiguous_fields)}

Transcript:
{transcript}

Current HPI Data:
- Chief Complaint: {hpi.chief_complaint}
- Onset: {hpi.hpi.onset or 'Not specified'}
- Location: {hpi.hpi.location or 'Not specified'}
- Severity: {hpi.hpi.severity or 'Not specified'}

Please extract and normalize the missing fields. Return JSON format:
{{
"""
        for field in ambiguous_fields:
            prompt += f'  "{field}": "<normalized_value or null>",\n'
        prompt += '  "reasoning": "Brief explanation of extraction"\n'
        prompt += "}"
        
        return prompt
    
    def _infer(self, prompt: str) -> str:
        """
        Run inference with LLM model.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Model response text
        """
        if not self.model:
            return ""
        
        # TODO: Implement actual inference based on provider
        # This is placeholder structure
        
        if self.provider == "ollama":
            # response = self.model.generate(prompt)
            # return response
            pass
        elif self.provider == "llama_cpp":
            # response = self.model(prompt, max_tokens=200, stop=["\n\n"])
            # return response['choices'][0]['text']
            pass
        elif self.provider == "onnx":
            # Run ONNX inference
            pass
        
        # Fallback: return empty (will use rule-based results)
        return ""
    
    def _parse_normalization_response(self, response: str, field_type: str) -> Dict[str, Any]:
        """Parse LLM normalization response."""
        if not response:
            return {
                "normalized_value": None,
                "confidence": 0.0,
                "reasoning": "No LLM response"
            }
        
        # Try to parse as JSON first
        try:
            parsed = json.loads(response)
            return {
                "normalized_value": parsed.get("value") or parsed.get("normalized_value"),
                "confidence": parsed.get("confidence", 0.8),
                "reasoning": parsed.get("reasoning", "")
            }
        except json.JSONDecodeError:
            # Try to extract value from plain text
            # Remove common prefixes/suffixes
            value = response.strip()
            value = value.replace("Normalized Output:", "").strip()
            value = value.replace("Output:", "").strip()
            
            return {
                "normalized_value": value if value else None,
                "confidence": 0.7,
                "reasoning": "Extracted from plain text response"
            }
    
    def _parse_resolution_response(self, response: str, ambiguous_fields: List[str]) -> Dict[str, Dict[str, Any]]:
        """Parse LLM field resolution response."""
        resolved = {}
        
        if not response:
            return {field: {"value": None, "confidence": 0.0} for field in ambiguous_fields}
        
        # Try to parse as JSON
        try:
            parsed = json.loads(response)
            for field in ambiguous_fields:
                if field in parsed:
                    resolved[field] = {
                        "value": parsed[field],
                        "confidence": 0.8,
                        "reasoning": parsed.get("reasoning", "")
                    }
                else:
                    resolved[field] = {"value": None, "confidence": 0.0}
        except json.JSONDecodeError:
            # Fallback: assign None to all fields
            for field in ambiguous_fields:
                resolved[field] = {"value": None, "confidence": 0.0}
        
        return resolved
    
    def is_ready(self) -> bool:
        """Check if LLM service is ready."""
        return self.model is not None


# Global LLM service instance
llm_service = LLMService()

