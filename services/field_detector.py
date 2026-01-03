"""Rule-based field detector for HPI extraction."""
import re
from typing import Any, Dict, List, Optional, Tuple

from models.hpi_schema import HPI, HPIDetails, Medication
from services.chunker_service import chunker_service


class FieldDetector:
    """Rule-based detector for extracting HPI fields from text."""
    
    def __init__(self) -> None:
        """Initialize field detector with regex patterns."""
        self.patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> Dict[str, List[re.Pattern]]:
        """Compile regex patterns for field detection."""
        patterns = {
            "onset": [
                re.compile(r'\b(started|began|occurred|developed|onset|since|for)\s+(?:about|approximately|around)?\s*(\d+\s*(?:hours?|days?|weeks?|months?|years?)\s*(?:ago)?)', re.IGNORECASE),
                re.compile(r'\b(started|began|occurred|developed)\s+(?:this|last)\s+(?:morning|afternoon|evening|night|week|month)', re.IGNORECASE),
                re.compile(r'\b(?:started|began)\s+(?:yesterday|today)', re.IGNORECASE),
            ],
            "location": [
                re.compile(r'\b(located|location|in|at)\s+(?:the\s+)?(chest|abdomen|head|neck|back|arm|leg|substernal|epigastric|lower\s+right|lower\s+left|upper\s+right|upper\s+left)', re.IGNORECASE),
                re.compile(r'\b(chest\s+pain|abdominal\s+pain|headache|back\s+pain)', re.IGNORECASE),
            ],
            "severity": [
                re.compile(r'\b(?:severity|rated|rating|scale|pain\s+level)\s*(?:is|of|at)?\s*(\d+)\s*(?:out\s+of|/)\s*10', re.IGNORECASE),
                re.compile(r'\b(\d+)\s*(?:out\s+of|/)\s*10\s*(?:pain|severity)', re.IGNORECASE),
                re.compile(r'\b(mild|moderate|severe|intense|excruciating)\s+(?:pain|discomfort)', re.IGNORECASE),
            ],
            "duration": [
                re.compile(r'\b(for|lasting|duration|persisted|continuing)\s+(?:about|approximately|around)?\s*(\d+\s*(?:minutes?|hours?|days?|weeks?|months?))', re.IGNORECASE),
                re.compile(r'\b(\d+\s*(?:minutes?|hours?|days?|weeks?|months?))\s+(?:of|with)', re.IGNORECASE),
            ],
            "characteristics": [
                re.compile(r'\b(sharp|dull|aching|throbbing|burning|stabbing|pressure|squeezing|tight|radiating)', re.IGNORECASE),
                re.compile(r'\b(?:described\s+as|feels\s+like|characterized\s+as)\s+([^.,;]+)', re.IGNORECASE),
            ],
            "radiation": [
                re.compile(r'\b(radiates?|radiating|extends?|spreads?)\s+(?:to|into|down|up)\s+(?:the\s+)?([^.,;]+)', re.IGNORECASE),
                re.compile(r'\b(radiation|radiating)\s+(?:to|into)\s+(?:left|right|both)\s+(?:arm|shoulder|jaw|back)', re.IGNORECASE),
            ],
            "aggravating_factors": [
                re.compile(r'\b(worse|worsens|aggravated|exacerbated)\s+(?:by|with|when)\s+([^.,;]+)', re.IGNORECASE),
                re.compile(r'\b(?:made\s+worse|gets\s+worse|increases?)\s+(?:by|with|when)\s+([^.,;]+)', re.IGNORECASE),
            ],
            "relieving_factors": [
                re.compile(r'\b(better|improves|relieved|alleviated)\s+(?:by|with|when)\s+([^.,;]+)', re.IGNORECASE),
                re.compile(r'\b(?:made\s+better|gets\s+better|decreases?|relieved)\s+(?:by|with|when)\s+([^.,;]+)', re.IGNORECASE),
            ],
            "timing": [
                re.compile(r'\b(constant|intermittent|episodic|comes\s+and\s+goes|waxing\s+and\s+waning)', re.IGNORECASE),
                re.compile(r'\b(morning|afternoon|evening|night|nighttime|at\s+night)\s+(?:symptoms?|pain)', re.IGNORECASE),
            ],
            "associated_symptoms": [
                re.compile(r'\b(associated\s+with|accompanied\s+by|along\s+with|also\s+has|with)\s+([^.,;]+)', re.IGNORECASE),
                re.compile(r'\b(nausea|vomiting|dizziness|sweating|shortness\s+of\s+breath|fever|chills)', re.IGNORECASE),
            ],
            "medications": [
                re.compile(r'\b(taking|on|prescribed|medication)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(\d+\s*(?:mg|g|units?)?)\s*(?:twice\s+daily|once\s+daily|BD|QD|TID|QID|every\s+\d+\s+hours?)?', re.IGNORECASE),
                re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(\d+\s*(?:mg|g|units?)?)\s*(?:twice\s+daily|once\s+daily|BD|QD|TID|QID)', re.IGNORECASE),
            ],
            "allergies": [
                re.compile(r'\b(allergic|allergy|allergies)\s+(?:to|with)\s+([^.,;]+)', re.IGNORECASE),
                re.compile(r'\b(no\s+known\s+allergies|NKDA|NKA)', re.IGNORECASE),
            ],
            "pmh": [
                re.compile(r'\b(past\s+medical\s+history|PMH|history\s+of)\s+(?:includes?|:)?\s*([^.,;]+)', re.IGNORECASE),
                re.compile(r'\b(HTN|hypertension|T2DM|diabetes|COPD|asthma|CAD|coronary\s+artery\s+disease)', re.IGNORECASE),
            ],
        }
        return patterns
    
    def extract_fields(self, text: str, chunks: Optional[List[Dict]] = None) -> Tuple[HPI, List[str]]:
        """
        Extract HPI fields from text using rule-based patterns.
        
        Args:
            text: Full transcript text
            chunks: Optional pre-chunked text (if available)
            
        Returns:
            Tuple of (HPI object, list of ambiguous fields for LLM processing)
        """
        # Initialize HPI structure
        hpi = HPI(
            chief_complaint="",
            hpi=HPIDetails(),
            pmh=[],
            medications=[],
            allergies=[]
        )
        
        ambiguous_fields = []
        
        # Extract chief complaint (usually first sentence or explicit mention)
        cc = self._extract_chief_complaint(text)
        hpi.chief_complaint = cc if cc else "Not specified"
        
        # Extract HPI details
        hpi_details = self._extract_hpi_details(text)
        
        # Check which fields were found with high confidence
        for field_name, value in hpi_details.items():
            if value and value.get("confidence", 0) > 0.7:
                setattr(hpi.hpi, field_name, value["value"])
            elif value and value.get("confidence", 0) <= 0.7:
                ambiguous_fields.append(field_name)
        
        # Extract medications
        medications = self._extract_medications(text)
        hpi.medications = medications
        
        # Extract allergies
        allergies = self._extract_allergies(text)
        hpi.allergies = allergies
        
        # Extract PMH
        pmh = self._extract_pmh(text)
        hpi.pmh = pmh
        
        return hpi, ambiguous_fields
    
    def _extract_chief_complaint(self, text: str) -> str:
        """Extract chief complaint."""
        # Look for explicit mentions
        patterns = [
            re.compile(r'\b(chief\s+complaint|CC|reason\s+for\s+visit|presenting\s+complaint)\s*:?\s*([^.,;]+)', re.IGNORECASE),
            re.compile(r'\b(presents?\s+with|complains?\s+of|reporting)\s+([^.,;]+)', re.IGNORECASE),
        ]
        
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                return match.group(2).strip()
        
        # Fallback: first sentence
        if chunker_service.nlp:
            doc = chunker_service.nlp(text[:200])  # First 200 chars
            if doc.sents:
                return next(doc.sents).text.strip()
        
        # Simple fallback
        first_sentence = text.split('.')[0].strip()
        return first_sentence if len(first_sentence) < 100 else first_sentence[:100]
    
    def _extract_hpi_details(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Extract HPI details with confidence scores."""
        details = {}
        
        field_mapping = {
            "onset": "onset",
            "location": "location",
            "severity": "severity",
            "duration": "duration",
            "characteristics": "characteristics",
            "radiation": "radiation",
            "aggravating_factors": "aggravating_factors",
            "relieving_factors": "relieving_factors",
            "timing": "timing",
            "associated_symptoms": "associated_symptoms",
        }
        
        for field_key, field_name in field_mapping.items():
            if field_key in self.patterns:
                value, confidence = self._match_patterns(text, self.patterns[field_key], field_key)
                if value:
                    if field_key in ["aggravating_factors", "relieving_factors", "associated_symptoms"]:
                        details[field_name] = {
                            "value": value if isinstance(value, list) else [value],
                            "confidence": confidence
                        }
                    else:
                        details[field_name] = {
                            "value": value,
                            "confidence": confidence
                        }
        
        return details
    
    def _match_patterns(self, text: str, patterns: List[re.Pattern], field_type: str) -> Tuple[Optional[Any], float]:
        """Match patterns and extract values with confidence."""
        best_match = None
        best_confidence = 0.0
        
        for pattern in patterns:
            matches = pattern.finditer(text)
            for match in matches:
                confidence = 0.8  # Base confidence for regex match
                
                # Increase confidence if multiple groups matched
                if len(match.groups()) > 1:
                    confidence = 0.9
                
                if confidence > best_confidence:
                    # Extract value based on field type
                    if field_type in ["aggravating_factors", "relieving_factors", "associated_symptoms"]:
                        # Extract list of factors
                        if len(match.groups()) >= 2:
                            value = match.group(2).strip()
                        else:
                            value = match.group(1).strip()
                        best_match = value
                    else:
                        # Extract single value
                        if len(match.groups()) >= 2:
                            value = match.group(2).strip()
                        else:
                            value = match.group(1).strip()
                        best_match = value
                    best_confidence = confidence
        
        return best_match, best_confidence
    
    def _extract_medications(self, text: str) -> List[Medication]:
        """Extract medication information."""
        medications = []
        patterns = self.patterns.get("medications", [])
        
        for pattern in patterns:
            matches = pattern.finditer(text)
            for match in matches:
                groups = match.groups()
                if len(groups) >= 2:
                    name = groups[1] if len(groups) > 1 else groups[0]
                    dosage = groups[2] if len(groups) > 2 else None
                    frequency = None
                    if len(groups) > 3:
                        frequency = groups[3]
                    
                    medications.append(Medication(
                        name=name.strip(),
                        dosage=dosage.strip() if dosage else None,
                        frequency=frequency.strip() if frequency else None
                    ))
        
        return medications
    
    def _extract_allergies(self, text: str) -> List[str]:
        """Extract allergies."""
        allergies = []
        patterns = self.patterns.get("allergies", [])
        
        for pattern in patterns:
            matches = pattern.finditer(text)
            for match in matches:
                if "no known" in match.group(0).lower() or "NKDA" in match.group(0).upper():
                    return []  # No known allergies
                
                if len(match.groups()) >= 2:
                    allergy_text = match.group(2).strip()
                    # Split by common delimiters
                    allergy_list = re.split(r'[,;]', allergy_text)
                    allergies.extend([a.strip() for a in allergy_list if a.strip()])
        
        return list(set(allergies))  # Remove duplicates
    
    def _extract_pmh(self, text: str) -> List[str]:
        """Extract past medical history."""
        pmh = []
        patterns = self.patterns.get("pmh", [])
        
        for pattern in patterns:
            matches = pattern.finditer(text)
            for match in matches:
                if len(match.groups()) >= 2:
                    pmh_text = match.group(2).strip()
                    # Split by common delimiters
                    pmh_list = re.split(r'[,;]', pmh_text)
                    pmh.extend([p.strip() for p in pmh_list if p.strip()])
        
        # Also look for common medical abbreviations
        common_pmh = {
            "HTN": "Hypertension",
            "T2DM": "Type 2 Diabetes Mellitus",
            "DM": "Diabetes Mellitus",
            "COPD": "Chronic Obstructive Pulmonary Disease",
            "CAD": "Coronary Artery Disease",
            "CHF": "Congestive Heart Failure",
        }
        
        for abbrev, full_name in common_pmh.items():
            if re.search(rf'\b{abbrev}\b', text, re.IGNORECASE):
                if full_name not in pmh:
                    pmh.append(full_name)
        
        return list(set(pmh))  # Remove duplicates


# Global field detector instance
field_detector = FieldDetector()

