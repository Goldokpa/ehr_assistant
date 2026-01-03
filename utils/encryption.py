"""Local data encryption utilities for PHI protection."""
from cryptography.fernet import Fernet
from pathlib import Path
from typing import Optional
import os


class EncryptionManager:
    """Manages encryption keys and operations for local data protection."""
    
    def __init__(self, key_file: str = ".encryption_key"):
        """Initialize encryption manager."""
        self.key_file = Path(key_file)
        self.key = self._load_or_generate_key()
        self.cipher = Fernet(self.key)
    
    def _load_or_generate_key(self) -> bytes:
        """Load existing key or generate new one.""" 
        if self.key_file.exists():
            with open(self.key_file, "rb") as f:
                return f.read()
        else:
            # Generate new key
            key = Fernet.generate_key()
            # Store key securely (in production, use key management service)
            with open(self.key_file, "wb") as f:
                f.write(key)
            # Restrict permissions (Unix-like systems)
            try:
                os.chmod(self.key_file, 0o600)
            except OSError:
                pass  # Windows doesn't support chmod the same way
            return key
    
    def encrypt_data(self, data: bytes) -> bytes:
        """Encrypt data."""
        return self.cipher.encrypt(data)
    
    def decrypt_data(self, encrypted_data: bytes) -> bytes:
        """Decrypt data."""
        return self.cipher.decrypt(encrypted_data)
    
    def encrypt_string(self, text: str) -> str:
        """Encrypt string and return base64 encoded result."""
        encrypted = self.encrypt_data(text.encode("utf-8"))
        return encrypted.decode("utf-8")
    
    def decrypt_string(self, encrypted_text: str) -> str:
        """Decrypt base64 encoded string."""
        decrypted = self.decrypt_data(encrypted_text.encode("utf-8"))
        return decrypted.decode("utf-8")


# Global encryption manager instance
encryption_manager = EncryptionManager()





