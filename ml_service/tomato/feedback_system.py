"""
Feedback System for Active Learning

This module handles:
1. User feedback collection (wrong predictions)
2. Store feedback data
3. Trigger automatic retraining when threshold met
4. Deploy new model
"""

import json
import shutil
from pathlib import Path
from datetime import datetime
import sqlite3
from typing import Dict, List, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
FEEDBACK_DB = Path("data/feedback/feedback.db")
FEEDBACK_IMAGES_DIR = Path("data/feedback/images")
RETRAIN_DATASET_DIR = Path("data/feedback/retrain_dataset")

# Config
RETRAIN_THRESHOLD = 50  # Retrain when we have 50+ feedback samples
MIN_SAMPLES_PER_CLASS = 5  # Minimum samples per class to include in retrain


class FeedbackSystem:
    """
    Manage user feedback and automatic retraining
    """
    
    def __init__(self, db_path=None):
        """
        Initialize feedback system
        
        Args:
            db_path: Path to SQLite database (default: FEEDBACK_DB)
        """
        self.db_path = db_path or FEEDBACK_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        FEEDBACK_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_database()
    
    def _init_database(self):
        """Create database tables if not exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Feedback table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                predicted_confidence REAL NOT NULL,
                correct_class TEXT NOT NULL,
                user_comment TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                used_in_retrain BOOLEAN DEFAULT 0,
                image_quality TEXT,
                is_reliable BOOLEAN
            )
        """)
        
        # Retrain history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS retrain_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                num_samples INTEGER NOT NULL,
                old_model_path TEXT,
                new_model_path TEXT,
                old_accuracy REAL,
                new_accuracy REAL,
                improvement REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'pending'
            )
        """)
        
        conn.commit()
        conn.close()
        
        logger.info(f"Database initialized: {self.db_path}")
    
    def submit_feedback(self, 
                       image_path: str,
                       predicted_class: str,
                       predicted_confidence: float,
                       correct_class: str,
                       user_comment: str = "",
                       image_quality: str = "GOOD",
                       is_reliable: bool = True,
                       user_id: str = "anonymous") -> Dict:
        """
        Submit user feedback for wrong prediction
        
        Args:
            image_path: Path to the image
            predicted_class: What model predicted
            predicted_confidence: Model confidence
            correct_class: Correct class (user provided)
            user_comment: Optional user comment
            image_quality: Image quality assessment
            is_reliable: Whether diagnosis was reliable
            user_id: User ID for tracking
            
        Returns:
            dict with feedback_id, validation status, and metadata
        """
        # Validate feedback first
        from feedback_validator import get_validator
        
        validator = get_validator(self.db_path)
        is_valid, reason, metadata = validator.validate_feedback(
            user_id=user_id,
            image_path=image_path,
            predicted_class=predicted_class,
            predicted_confidence=predicted_confidence,
            correct_class=correct_class
        )
        
        if not is_valid:
            logger.warning(f"Feedback rejected: {reason}")
            return {
                "success": False,
                "feedback_id": None,
                "reason": reason,
                "metadata": metadata
            }
        
        # Copy image to feedback directory
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Create unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        feedback_image_name = f"{timestamp}_{correct_class}_{image_path.name}"
        feedback_image_path = FEEDBACK_IMAGES_DIR / feedback_image_name
        
        # Copy image
        shutil.copy2(image_path, feedback_image_path)
        
        # Insert to database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO feedback 
            (image_path, predicted_class, predicted_confidence, correct_class, 
             user_comment, image_quality, is_reliable)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            str(feedback_image_path),
            predicted_class,
            predicted_confidence,
            correct_class,
            user_comment,
            image_quality,
            is_reliable
        ))
        
        feedback_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        logger.info(f"Feedback submitted: ID={feedback_id}, "
                   f"Predicted={predicted_class}, Correct={correct_class}")
        
        # Save validation status
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        validation_status = 'approved' if metadata.get('auto_accept') else 'pending'
        requires_review = metadata.get('requires_review', False)
        
        cursor.execute("""
            INSERT INTO feedback_validation
            (feedback_id, validation_status, validation_reason, requires_review)
            VALUES (?, ?, ?, ?)
        """, (feedback_id, validation_status, reason, requires_review))
        
        conn.commit()
        conn.close()
        
        # Update user reputation
        validator.update_user_reputation(user_id, feedback_accepted=True)
        
        # Check if we should trigger retrain
        self._check_retrain_threshold()
        
        return {
            "success": True,
            "feedback_id": feedback_id,
            "reason": reason,
            "metadata": metadata,
            "requires_review": requires_review
        }
    
    def get_feedback_stats(self) -> Dict:
        """
        Get feedback statistics
        
        Returns:
            dict: Statistics about feedback data
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total feedback
        cursor.execute("SELECT COUNT(*) FROM feedback")
        total_feedback = cursor.fetchone()[0]
        
        # Unused feedback (not yet used in retrain)
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE used_in_retrain = 0")
        unused_feedback = cursor.fetchone()[0]
        
        # Feedback by class
        cursor.execute("""
            SELECT correct_class, COUNT(*) 
            FROM feedback 
            WHERE used_in_retrain = 0
            GROUP BY correct_class
        """)
        feedback_by_class = dict(cursor.fetchall())
        
        # Most confused classes
        cursor.execute("""
            SELECT predicted_class, correct_class, COUNT(*) as count
            FROM feedback
            GROUP BY predicted_class, correct_class
            ORDER BY count DESC
            LIMIT 10
        """)
        confusion_pairs = cursor.fetchall()
        
        conn.close()
        
        return {
            "total_feedback": total_feedback,
            "unused_feedback": unused_feedback,
            "feedback_by_class": feedback_by_class,
            "confusion_pairs": confusion_pairs,
            "ready_for_retrain": unused_feedback >= RETRAIN_THRESHOLD
        }
    
    def _check_retrain_threshold(self):
        """Check if we have enough feedback to trigger retrain"""
        stats = self.get_feedback_stats()
        
        if stats["ready_for_retrain"]:
            logger.info(f"⚠️  Retrain threshold reached! "
                       f"Unused feedback: {stats['unused_feedback']}")
            logger.info("Consider running: python retrain_with_feedback.py")
    
    def prepare_retrain_dataset(self) -> Path:
        """
        Prepare dataset for retraining with feedback data
        
        Returns:
            Path to prepared dataset directory
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get unused feedback
        cursor.execute("""
            SELECT id, image_path, correct_class
            FROM feedback
            WHERE used_in_retrain = 0
        """)
        feedback_samples = cursor.fetchall()
        
        if not feedback_samples:
            logger.warning("No feedback samples to prepare")
            return None
        
        logger.info(f"Preparing {len(feedback_samples)} feedback samples for retrain")
        
        # Create retrain dataset structure
        RETRAIN_DATASET_DIR.mkdir(parents=True, exist_ok=True)
        
        # Organize by class
        class_counts = {}
        for feedback_id, image_path, correct_class in feedback_samples:
            # Create class directory
            class_dir = RETRAIN_DATASET_DIR / correct_class
            class_dir.mkdir(exist_ok=True)
            
            # Copy image
            src_path = Path(image_path)
            if src_path.exists():
                dst_path = class_dir / f"feedback_{feedback_id}_{src_path.name}"
                shutil.copy2(src_path, dst_path)
                
                class_counts[correct_class] = class_counts.get(correct_class, 0) + 1
        
        conn.close()
        
        logger.info(f"Retrain dataset prepared: {RETRAIN_DATASET_DIR}")
        logger.info(f"Samples per class: {class_counts}")
        
        return RETRAIN_DATASET_DIR
    
    def mark_feedback_used(self, feedback_ids: List[int]):
        """
        Mark feedback samples as used in retraining
        
        Args:
            feedback_ids: List of feedback IDs
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        placeholders = ','.join('?' * len(feedback_ids))
        cursor.execute(f"""
            UPDATE feedback
            SET used_in_retrain = 1
            WHERE id IN ({placeholders})
        """, feedback_ids)
        
        conn.commit()
        conn.close()
        
        logger.info(f"Marked {len(feedback_ids)} feedback samples as used")
    
    def log_retrain(self, 
                   num_samples: int,
                   old_model_path: str,
                   new_model_path: str,
                   old_accuracy: float = None,
                   new_accuracy: float = None) -> int:
        """
        Log retraining event
        
        Args:
            num_samples: Number of feedback samples used
            old_model_path: Path to old model
            new_model_path: Path to new model
            old_accuracy: Old model accuracy
            new_accuracy: New model accuracy
            
        Returns:
            retrain_id: ID of retrain record
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        improvement = None
        if old_accuracy and new_accuracy:
            improvement = new_accuracy - old_accuracy
        
        cursor.execute("""
            INSERT INTO retrain_history
            (num_samples, old_model_path, new_model_path, 
             old_accuracy, new_accuracy, improvement, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            num_samples,
            old_model_path,
            new_model_path,
            old_accuracy,
            new_accuracy,
            improvement,
            'completed'
        ))
        
        retrain_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        logger.info(f"Retrain logged: ID={retrain_id}, "
                   f"Samples={num_samples}, Improvement={improvement}")
        
        return retrain_id
    
    def get_retrain_history(self, limit: int = 10) -> List[Dict]:
        """
        Get retraining history
        
        Args:
            limit: Maximum number of records to return
            
        Returns:
            List of retrain records
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, num_samples, old_accuracy, new_accuracy, 
                   improvement, timestamp, status
            FROM retrain_history
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))
        
        columns = [desc[0] for desc in cursor.description]
        records = [dict(zip(columns, row)) for row in cursor.fetchall()]
        
        conn.close()
        
        return records


# ============================================================================
# Convenience Functions
# ============================================================================

_feedback_system = None


def get_feedback_system() -> FeedbackSystem:
    """Get global feedback system instance (singleton)"""
    global _feedback_system
    
    if _feedback_system is None:
        _feedback_system = FeedbackSystem()
    
    return _feedback_system


def submit_feedback(image_path: str,
                   predicted_class: str,
                   predicted_confidence: float,
                   correct_class: str,
                   user_comment: str = "") -> int:
    """Convenience function to submit feedback"""
    system = get_feedback_system()
    return system.submit_feedback(
        image_path, predicted_class, predicted_confidence,
        correct_class, user_comment
    )


def get_feedback_stats() -> Dict:
    """Convenience function to get feedback stats"""
    system = get_feedback_system()
    return system.get_feedback_stats()


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Feedback System - Test")
    print("=" * 80)
    
    # Initialize system
    system = FeedbackSystem()
    
    # Get stats
    stats = get_feedback_stats()
    
    print(f"\n📊 Feedback Statistics:")
    print(f"   Total feedback: {stats['total_feedback']}")
    print(f"   Unused feedback: {stats['unused_feedback']}")
    print(f"   Ready for retrain: {stats['ready_for_retrain']}")
    
    if stats['feedback_by_class']:
        print(f"\n📈 Feedback by class:")
        for cls, count in stats['feedback_by_class'].items():
            print(f"   {cls}: {count}")
    
    if stats['confusion_pairs']:
        print(f"\n🔀 Most confused pairs:")
        for pred, correct, count in stats['confusion_pairs'][:5]:
            print(f"   {pred} → {correct}: {count} times")
    
    print("=" * 80)
