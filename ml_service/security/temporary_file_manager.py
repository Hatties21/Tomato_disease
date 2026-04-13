"""
Temporary File Manager Module

Implements automatic cleanup of temporary uploaded files.
Validates: Requirements 19.5
"""

import os
import time
import threading
import atexit
from typing import List, Optional
from pathlib import Path
import logging


class TemporaryFileManager:
    """
    Manages temporary file cleanup for uploaded files.
    
    Features:
    - Automatic file cleanup after specified time
    - Background cleanup thread
    - Cleanup on exit
    """
    
    def __init__(
        self,
        temp_dirs: List[str] = None,
        max_age_seconds: int = 300,  # 5 minutes
        cleanup_interval_seconds: int = 60  # 1 minute
    ):
        """
        Initialize TemporaryFileManager.
        
        Args:
            temp_dirs: List of temporary directories to monitor
            max_age_seconds: Maximum age of files before cleanup (default: 5 minutes)
            cleanup_interval_seconds: Interval between cleanup runs (default: 1 minute)
        """
        self.temp_dirs = temp_dirs or []
        self.max_age_seconds = max_age_seconds
        self.cleanup_interval_seconds = cleanup_interval_seconds
        
        # Track registered files
        self.registered_files = {}  # {file_path: timestamp}
        self.lock = threading.Lock()
        
        # Background cleanup thread
        self.cleanup_thread = None
        self.stop_cleanup = threading.Event()
        
        # Setup logger
        self.logger = logging.getLogger(__name__)
        
        # Register cleanup on exit
        atexit.register(self.cleanup_all)
    
    def register_file(self, file_path: str) -> None:
        """
        Register a temporary file for cleanup.
        
        Args:
            file_path: Path to temporary file
        """
        with self.lock:
            self.registered_files[file_path] = time.time()
            self.logger.debug(f"Registered temporary file: {file_path}")
    
    def unregister_file(self, file_path: str) -> None:
        """
        Unregister a file (e.g., if it was moved or should be kept).
        
        Args:
            file_path: Path to file
        """
        with self.lock:
            if file_path in self.registered_files:
                del self.registered_files[file_path]
                self.logger.debug(f"Unregistered file: {file_path}")
    
    def cleanup_old_files(self) -> int:
        """
        Clean up files older than max_age_seconds.
        
        Returns:
            Number of files deleted
        """
        current_time = time.time()
        deleted_count = 0
        
        with self.lock:
            files_to_delete = []
            
            # Find files to delete
            for file_path, timestamp in self.registered_files.items():
                age = current_time - timestamp
                if age > self.max_age_seconds:
                    files_to_delete.append(file_path)
            
            # Delete files
            for file_path in files_to_delete:
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        self.logger.info(f"Deleted temporary file: {file_path}")
                        deleted_count += 1
                    
                    # Remove from registry
                    del self.registered_files[file_path]
                    
                except Exception as e:
                    self.logger.error(f"Failed to delete {file_path}: {e}")
        
        # Also cleanup temp directories
        for temp_dir in self.temp_dirs:
            deleted_count += self._cleanup_directory(temp_dir, current_time)
        
        return deleted_count
    
    def _cleanup_directory(self, directory: str, current_time: float) -> int:
        """
        Clean up old files in directory.
        
        Args:
            directory: Directory path
            current_time: Current timestamp
            
        Returns:
            Number of files deleted
        """
        if not os.path.exists(directory):
            return 0
        
        deleted_count = 0
        
        try:
            for file_path in Path(directory).rglob('*'):
                if file_path.is_file():
                    # Check file age
                    file_age = current_time - os.path.getmtime(file_path)
                    
                    if file_age > self.max_age_seconds:
                        try:
                            os.remove(file_path)
                            self.logger.info(f"Deleted old file: {file_path}")
                            deleted_count += 1
                        except Exception as e:
                            self.logger.error(f"Failed to delete {file_path}: {e}")
        
        except Exception as e:
            self.logger.error(f"Error cleaning directory {directory}: {e}")
        
        return deleted_count
    
    def cleanup_all(self) -> int:
        """
        Clean up all registered files immediately.
        
        Returns:
            Number of files deleted
        """
        deleted_count = 0
        
        with self.lock:
            files_to_delete = list(self.registered_files.keys())
            
            for file_path in files_to_delete:
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        self.logger.info(f"Deleted file on cleanup: {file_path}")
                        deleted_count += 1
                    
                    del self.registered_files[file_path]
                    
                except Exception as e:
                    self.logger.error(f"Failed to delete {file_path}: {e}")
        
        return deleted_count
    
    def start_background_cleanup(self) -> None:
        """
        Start background cleanup thread.
        """
        if self.cleanup_thread is not None and self.cleanup_thread.is_alive():
            self.logger.warning("Background cleanup already running")
            return
        
        self.stop_cleanup.clear()
        self.cleanup_thread = threading.Thread(
            target=self._background_cleanup_loop,
            daemon=True
        )
        self.cleanup_thread.start()
        self.logger.info("Started background cleanup thread")
    
    def stop_background_cleanup(self) -> None:
        """
        Stop background cleanup thread.
        """
        if self.cleanup_thread is None:
            return
        
        self.stop_cleanup.set()
        self.cleanup_thread.join(timeout=5)
        self.logger.info("Stopped background cleanup thread")
    
    def _background_cleanup_loop(self) -> None:
        """
        Background cleanup loop.
        """
        while not self.stop_cleanup.is_set():
            try:
                deleted = self.cleanup_old_files()
                if deleted > 0:
                    self.logger.info(f"Background cleanup deleted {deleted} files")
            except Exception as e:
                self.logger.error(f"Error in background cleanup: {e}")
            
            # Wait for next cleanup interval
            self.stop_cleanup.wait(self.cleanup_interval_seconds)
    
    def get_registered_files_count(self) -> int:
        """
        Get count of registered files.
        
        Returns:
            Number of registered files
        """
        with self.lock:
            return len(self.registered_files)
    
    def get_registered_files(self) -> List[str]:
        """
        Get list of registered files.
        
        Returns:
            List of file paths
        """
        with self.lock:
            return list(self.registered_files.keys())


# Example usage
if __name__ == '__main__':
    import tempfile
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    
    # Initialize manager
    manager = TemporaryFileManager(
        temp_dirs=[temp_dir],
        max_age_seconds=10,  # 10 seconds for testing
        cleanup_interval_seconds=5
    )
    
    # Create test file
    test_file = os.path.join(temp_dir, 'test.txt')
    with open(test_file, 'w') as f:
        f.write('test data')
    
    # Register file
    manager.register_file(test_file)
    print(f"Registered files: {manager.get_registered_files_count()}")
    
    # Start background cleanup
    manager.start_background_cleanup()
    
    # Wait for cleanup
    print("Waiting for cleanup...")
    time.sleep(15)
    
    # Check if file was deleted
    print(f"File exists: {os.path.exists(test_file)}")
    print(f"Registered files: {manager.get_registered_files_count()}")
    
    # Stop cleanup
    manager.stop_background_cleanup()
    
    # Cleanup temp dir
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)
