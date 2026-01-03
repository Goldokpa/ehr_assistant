"""Whisper STT service for edge speech-to-text."""
import logging
import os
import tempfile
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import whisper

from config.settings import settings
from utils.logging import audit_logger

logger = logging.getLogger(__name__)


class STTService:
    """Service for speech-to-text using OpenAI Whisper."""
    
    def __init__(self):
        """Initialize STT service with Whisper model."""
        self.model_name = settings.whisper_model_name
        self.device = settings.whisper_device
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load Whisper model."""
        try:
            # Load Whisper model
            # Model options: tiny, base, small, medium, large
            self.model = whisper.load_model(self.model_name, device=self.device)
            logger.info(
                "Whisper STT model '%s' loaded on device '%s'",
                self.model_name,
                self.device
            )

        except Exception as e:
            logger.error(
                "Error loading Whisper model: %s. Make sure openai-whisper is installed.",
                e
            )
            self.model = None
    
    def preprocess_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Preprocess audio file for Whisper inference.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        try:
            # Whisper handles audio loading internally, but we preprocess for duration calculation
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=None)
            
            # Whisper expects audio in float32 format, normalized to [-1, 1]
            # librosa already loads in this format, but we ensure normalization
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            # Whisper internally resamples to 16kHz, but we keep original for duration calc
            return audio, sr
            
        except Exception as e:
            raise ValueError(f"Error preprocessing audio: {e}")
    
    def preprocess_audio_bytes(self, audio_bytes: bytes, sample_rate: int = 16000) -> np.ndarray:
        """
        Preprocess audio bytes for Whisper inference.
        
        Args:
            audio_bytes: Raw audio bytes (PCM format)
            sample_rate: Sample rate of audio
            
        Returns:
            Normalized audio array in float32 format
        """
        try:
            # Convert bytes to numpy array (assuming PCM int16 format)
            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            audio = audio / 32768.0  # Normalize to [-1, 1]
            
            # Whisper internally handles resampling, but we normalize
            audio = librosa.util.normalize(audio)
            
            return audio
            
        except Exception as e:
            raise ValueError(f"Error preprocessing audio bytes: {e}")
    
    def transcribe_file(self, audio_path: str, session_id: str) -> dict:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
            session_id: Session identifier for logging
            
        Returns:
            Dictionary with transcript, confidence, and metadata
        """
        try:
            # Preprocess audio for duration calculation
            audio, sr = self.preprocess_audio(audio_path)
            duration = len(audio) / sr
            
            # Transcribe using Whisper (pass file path directly)
            transcript, confidence = self._transcribe_file(audio_path)
            
            # Log transcription
            audit_logger.log_transcription(
                session_id=session_id,
                transcript=transcript,
                confidence=confidence,
                audio_duration=duration
            )
            
            return {
                "transcript": transcript,
                "confidence": confidence,
                "duration": duration,
                "sample_rate": sr
            }
            
        except Exception as e:
            audit_logger.log_error(
                session_id=session_id,
                error_type="transcription_error",
                error_message=str(e)
            )
            raise
    
    def transcribe_stream(self, audio_chunk: bytes, sample_rate: int, session_id: str) -> dict:
        """
        Transcribe audio chunk from stream.

        Args:
            audio_chunk: Audio bytes chunk
            sample_rate: Sample rate of audio
            session_id: Session identifier

        Returns:
            Dictionary with transcript chunk and confidence
        """
        try:
            # For streaming, save chunk to temp file and transcribe
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                # Convert audio bytes to WAV file
                audio = self.preprocess_audio_bytes(audio_chunk, sample_rate)
                sf.write(tmp_file.name, audio, sample_rate)
                tmp_path = tmp_file.name

            try:
                # Transcribe temp file
                transcript, confidence = self._transcribe_file(tmp_path)
            finally:
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            
            # Log transcription chunk (with reduced detail for streaming)
            if transcript:
                audit_logger.log_transcription(
                    session_id=session_id,
                    transcript=transcript,
                    confidence=confidence,
                    audio_duration=len(audio) / sample_rate
                )
            
            return {
                "transcript": transcript,
                "confidence": confidence,
                "is_final": False  # Streaming chunks are not final
            }
            
        except Exception as e:
            audit_logger.log_error(
                session_id=session_id,
                error_type="streaming_transcription_error",
                error_message=str(e)
            )
            raise
    
    def _transcribe_file(self, audio_path: str) -> Tuple[str, float]:
        """
        Internal transcription method using Whisper.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (transcript, confidence)
        """
        if self.model is None:
            raise ValueError("Whisper model not loaded. Check model initialization.")
        
        try:
            # Whisper transcribe returns a dict with 'text' and 'segments'
            result = self.model.transcribe(
                audio_path,
                language="en",  # English language
                fp16=False if self.device == "cpu" else True,  # FP16 only on GPU
                verbose=False  # Don't print progress
            )
            
            # Extract transcript
            transcript = result["text"].strip()
            
            # Calculate confidence from segments
            # Whisper provides 'no_speech_prob' which is inverse confidence
            segments = result.get("segments", [])
            if segments:
                # Lower no_speech_prob means higher confidence
                avg_no_speech = sum(seg.get("no_speech_prob", 0.5) for seg in segments) / len(segments)
                confidence = max(0.0, 1.0 - avg_no_speech)
            else:
                # If no segments but we have text, assume moderate confidence
                confidence = 0.7 if transcript else 0.0
            
            return transcript, confidence
            
        except Exception as e:
            logger.error("Whisper transcription error: %s", e)
            return "", 0.0
    
    def is_ready(self) -> bool:
        """Check if STT service is ready."""
        return self.model is not None


# Global STT service instance
stt_service = STTService()
