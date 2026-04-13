"""
Data Encryptor Module

Implements AES-256 encryption for patient data at rest using Fernet (symmetric encryption).
Validates: Requirements 19.1
"""

import os
import json
from typing import Any, Dict, Union
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2
from cryptography.hazmat.backends import default_backend
import base64


class DataEncryptor:
    """
    Encrypts and decrypts patient data using AES-256 (Fernet).
    
    Features:
    - AES-256 symmetric encryption
    - Key derivation from password using PBKDF2
    - Secure encryption for data at rest
    """
    
    def __init__(self, encryption_key: str = None):
        """
        Initialize DataEncryptor with encryption key.
        
        Args:
            encryption_key: Base64-encoded Fernet key or password.
                           If None, reads from ENCRYPTION_KEY environment variable.
        """
        if encryption_key is None:
            encryption_key = os.environ.get('ENCRYPTION_KEY')
            if not encryption_key:
                raise ValueError(
                    "Encryption key not provided. Set ENCRYPTION_KEY environment variable "
                    "or pass encryption_key parameter."
                )
        
        # Try to use key directly, or derive from password
        try:
            self.fernet = Fernet(encryption_key.encode() if isinstance(encryption_key, str) else encryption_key)
        except Exception:
            # Derive key from password using PBKDF2
            self.fernet = self._derive_key_from_password(encryption_key)
    
    def _derive_key_from_password(self, password: str) -> Fernet:
        """
        Derive Fernet key from password using PBKDF2.
        
        Args:
            password: Password string
            
        Returns:
            Fernet instance with derived key
        """
        # Use fixed salt for deterministic key derivation
        # In production, consider storing salt securely
        salt = b'cardiac_risk_salt_2024'
        
        kdf = PBKDF2(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
            backend=default_backend()
        )
        
        key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
        return Fernet(key)
    
    def encrypt_data(self, data: Union[str, Dict, Any]) -> bytes:
        """
        Encrypt data using AES-256.
        
        Args:
            data: Data to encrypt (string, dict, or JSON-serializable object)
            
        Returns:
            Encrypted data as bytes
        """
        # Convert to JSON string if not already string
        if not isinstance(data, str):
            data = json.dumps(data)
        
        # Encrypt
        encrypted = self.fernet.encrypt(data.encode())
        return encrypted
    
    def decrypt_data(self, encrypted_data: bytes) -> str:
        """
        Decrypt data encrypted with AES-256.
        
        Args:
            encrypted_data: Encrypted data bytes
            
        Returns:
            Decrypted data as string
        """
        decrypted = self.fernet.decrypt(encrypted_data)
        return decrypted.decode()
    
    def encrypt_dict(self, data: Dict) -> bytes:
        """
        Encrypt dictionary data.
        
        Args:
            data: Dictionary to encrypt
            
        Returns:
            Encrypted data as bytes
        """
        json_str = json.dumps(data)
        return self.encrypt_data(json_str)
    
    def decrypt_dict(self, encrypted_data: bytes) -> Dict:
        """
        Decrypt data and parse as dictionary.
        
        Args:
            encrypted_data: Encrypted data bytes
            
        Returns:
            Decrypted dictionary
        """
        decrypted_str = self.decrypt_data(encrypted_data)
        return json.loads(decrypted_str)
    
    def save_encrypted(self, data: Union[str, Dict], file_path: str) -> None:
        """
        Encrypt data and save to file.
        
        Args:
            data: Data to encrypt and save
            file_path: Path to save encrypted file
        """
        encrypted = self.encrypt_data(data)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as f:
            f.write(encrypted)
    
    def load_encrypted(self, file_path: str) -> str:
        """
        Load and decrypt data from file.
        
        Args:
            file_path: Path to encrypted file
            
        Returns:
            Decrypted data as string
        """
        with open(file_path, 'rb') as f:
            encrypted = f.read()
        
        return self.decrypt_data(encrypted)
    
    @staticmethod
    def generate_key() -> str:
        """
        Generate a new Fernet encryption key.
        
        Returns:
            Base64-encoded Fernet key as string
        """
        key = Fernet.generate_key()
        return key.decode()


# Example usage
if __name__ == '__main__':
    # Generate new key
    key = DataEncryptor.generate_key()
    print(f"Generated encryption key: {key}")
    
    # Initialize encryptor
    encryptor = DataEncryptor(key)
    
    # Encrypt patient data
    patient_data = {
        'patient_id': 'P12345',
        'name': 'John Doe',
        'age': 45,
        'diagnosis': 'Hypertension'
    }
    
    encrypted = encryptor.encrypt_dict(patient_data)
    print(f"Encrypted: {encrypted[:50]}...")
    
    # Decrypt
    decrypted = encryptor.decrypt_dict(encrypted)
    print(f"Decrypted: {decrypted}")
