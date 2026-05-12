"""
Prevent Windows from sleeping during training

Keeps system awake by simulating activity
"""

import ctypes
import time
import sys

# Windows constants
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002

def prevent_sleep():
    """Prevent Windows from sleeping"""
    print("🔒 Preventing system sleep...")
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    )
    print("✅ Sleep prevention activated!")

def allow_sleep():
    """Allow Windows to sleep again"""
    print("🔓 Allowing system sleep...")
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    print("✅ Sleep prevention deactivated!")

if __name__ == "__main__":
    prevent_sleep()
    
    try:
        print("\nPress Ctrl+C to stop and allow sleep again...")
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n\nStopping...")
        allow_sleep()
        sys.exit(0)
