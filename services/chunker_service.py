"""Utterance chunking service for medical transcripts."""
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

import spacy

logger = logging.getLogger(__name__)


class ChunkerService:
    """Service for chunking transcripts into manageable units."""
    
    def __init__(self) -> None:
        """Initialize chunker service with spaCy model."""
        try:
            # Load spaCy English model
            # Note: Users need to run: python -m spacy download en_core_web_sm
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning(
                "spaCy English model not found. Please run: python -m spacy download en_core_web_sm"
            )
            self.nlp = None
    
    def chunk_text(self, text: str, max_chunk_length: int = 500) -> List[Dict[str, Any]]:
        """
        Chunk text into sentences and manageable units.
        
        Args:
            text: Input text to chunk
            max_chunk_length: Maximum character length per chunk
            
        Returns:
            List of chunk dictionaries with text, sentences, and metadata
        """
        if not self.nlp:
            # Fallback: simple sentence splitting
            return self._simple_chunk(text, max_chunk_length)
        
        # Process with spaCy
        doc = self.nlp(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sent in doc.sents:
            sent_text = sent.text.strip()
            sent_length = len(sent_text)
            
            # Check if adding this sentence would exceed max length
            if current_length + sent_length > max_chunk_length and current_chunk:
                # Save current chunk and start new one
                chunks.append({
                    "text": " ".join(current_chunk),
                    "sentences": current_chunk.copy(),
                    "char_count": current_length,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
                current_chunk = []
                current_length = 0
            
            current_chunk.append(sent_text)
            current_length += sent_length + 1  # +1 for space
        
        # Add remaining chunk
        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "sentences": current_chunk.copy(),
                "char_count": current_length,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

        return chunks

    def _simple_chunk(self, text: str, max_chunk_length: int) -> List[Dict[str, Any]]:
        """Simple chunking fallback when spaCy is not available."""
        sentences = text.split('. ')
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            
            if not sent.endswith('.'):
                sent += '.'
            
            sent_length = len(sent)
            
            if current_length + sent_length > max_chunk_length and current_chunk:
                chunks.append({
                    "text": " ".join(current_chunk),
                    "sentences": current_chunk.copy(),
                    "char_count": current_length,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
                current_chunk = []
                current_length = 0

            current_chunk.append(sent)
            current_length += sent_length + 2  # +2 for space and period

        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "sentences": current_chunk.copy(),
                "char_count": current_length,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

        return chunks
    
    def extract_medical_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract medical entities from text using spaCy.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with entity types and values
        """
        if not self.nlp:
            return {}
        
        doc = self.nlp(text)
        entities = {
            "persons": [],
            "orgs": [],
            "dates": [],
            "numbers": [],
        }
        
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                entities["persons"].append(ent.text)
            elif ent.label_ == "ORG":
                entities["orgs"].append(ent.text)
            elif ent.label_ == "DATE":
                entities["dates"].append(ent.text)
        
        # Extract numbers (for severity, dosage, etc.)
        for token in doc:
            if token.like_num:
                entities["numbers"].append(token.text)
        
        return entities
    
    def detect_pauses(self, text: str) -> List[int]:
        """
        Detect pause locations in text (for real-time processing).
        
        Args:
            text: Input text
            
        Returns:
            List of character indices where pauses occur
        """
        pause_indicators = ['.', '?', '!', ',', ';', ':']
        pause_locations = []
        
        for i, char in enumerate(text):
            if char in pause_indicators:
                pause_locations.append(i)
        
        return pause_locations


# Global chunker service instance
chunker_service = ChunkerService()

