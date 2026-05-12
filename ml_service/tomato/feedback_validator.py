"""
Feedback Validator - Phòng Chống Báo Cáo Giả

Module này xử lý các trường hợp:
1. Spam/Flood: User submit quá nhiều feedback trong thời gian ngắn
2. Malicious: User cố tình báo cáo sai để phá hoại model
3. Low Quality: Feedback chất lượng thấp, không đáng tin cậy
4. Duplicate: Feedback trùng lặp
5. Inconsistent: Feedback mâu thuẫn với nhau

Chiến lược:
- Rate limiting: Giới hạn số feedback/user/thời gian
- Consistency check: Kiểm tra tính nhất quán
- Confidence threshold: Chỉ chấp nhận feedback cho dự đoán có confidence cao
- Majority voting: Cần nhiều user đồng ý mới chấp nhận
- User reputation: Track độ tin cậy của từng user
- Admin review: Feedback đáng ngờ cần admin duyệt
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import hashlib
import logging

logger = logging.getLogger(__name__)

# Configuration
RATE_LIMIT_WINDOW = 3600  # 1 hour in seconds
MAX_FEEDBACK_PER_HOUR = 10  # Max 10 feedback/user/hour
MIN_CONFIDENCE_FOR_FEEDBACK = 70.0  # Chỉ chấp nhận feedback cho dự đoán >= 70%
DUPLICATE_THRESHOLD = 0.95  # Image similarity threshold
MIN_USER_REPUTATION = 0.3  # Minimum reputation to auto-accept
CONSENSUS_THRESHOLD = 3  # Cần 3 users đồng ý mới chấp nhận

class FeedbackValidator:
    """
    Validate feedback để phòng chống báo cáo giả
    """
    
    def __init__(self, db_path: Path):
        """
        Initialize validator
        
        Args:
            db_path: Path to feedback database
        """
        self.db_path = db_path
        self._init_tables()
    
    def _init_tables(self):
        """Create additional tables for validation"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # User reputation table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_reputation (
                user_id TEXT PRIMARY KEY,
                total_feedback INTEGER DEFAULT 0,
                accepted_feedback INTEGER DEFAULT 0,
                rejected_feedback INTEGER DEFAULT 0,
                reputation_score REAL DEFAULT 1.0,
                is_blocked BOOLEAN DEFAULT 0,
                last_feedback_time DATETIME,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Feedback validation table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback_validation (
                feedback_id INTEGER PRIMARY KEY,
                validation_status TEXT DEFAULT 'pending',
                validation_reason TEXT,
                requires_review BOOLEAN DEFAULT 0,
                reviewed_by TEXT,
                reviewed_at DATETIME,
                FOREIGN KEY (feedback_id) REFERENCES feedback(id)
            )
        """)
        
        # Consensus tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback_consensus (
                image_hash TEXT,
                predicted_class TEXT,
                correct_class TEXT,
                vote_count INTEGER DEFAULT 1,
                user_ids TEXT,
                PRIMARY KEY (image_hash, predicted_class, correct_class)
            )
        """)
        
        conn.commit()
        conn.close()
        
        logger.info("Validation tables initialized")
    
    def validate_feedback(self,
                         user_id: str,
                         image_path: str,
                         predicted_class: str,
                         predicted_confidence: float,
                         correct_class: str) -> Tuple[bool, str, Dict]:
        """
        Validate feedback trước khi chấp nhận
        
        Args:
            user_id: User ID
            image_path: Path to image
            predicted_class: Predicted class
            predicted_confidence: Prediction confidence
            correct_class: User-provided correct class
            
        Returns:
            (is_valid, reason, metadata)
        """
        metadata = {
            "checks_passed": [],
            "checks_failed": [],
            "requires_review": False,
            "auto_accept": False
        }
        
        # Check 1: Rate limiting
        is_rate_ok, rate_reason = self._check_rate_limit(user_id)
        if not is_rate_ok:
            metadata["checks_failed"].append("rate_limit")
            return False, rate_reason, metadata
        metadata["checks_passed"].append("rate_limit")
        
        # Check 2: User reputation
        reputation = self._get_user_reputation(user_id)
        if reputation["is_blocked"]:
            metadata["checks_failed"].append("user_blocked")
            return False, f"User bị chặn do vi phạm quy định", metadata
        metadata["checks_passed"].append("user_not_blocked")
        metadata["user_reputation"] = reputation["reputation_score"]
        
        # Check 3: Confidence threshold
        if predicted_confidence < MIN_CONFIDENCE_FOR_FEEDBACK:
            # Cho phép feedback nhưng cần review
            metadata["requires_review"] = True
            metadata["checks_failed"].append("low_confidence")
            logger.warning(f"Low confidence feedback: {predicted_confidence:.1f}% < {MIN_CONFIDENCE_FOR_FEEDBACK}%")
        else:
            metadata["checks_passed"].append("confidence_threshold")
        
        # Check 4: Duplicate detection
        is_duplicate, dup_reason = self._check_duplicate(image_path, predicted_class, correct_class)
        if is_duplicate:
            metadata["checks_failed"].append("duplicate")
            return False, dup_reason, metadata
        metadata["checks_passed"].append("not_duplicate")
        
        # Check 5: Consistency check
        is_consistent, cons_reason = self._check_consistency(
            user_id, predicted_class, correct_class
        )
        if not is_consistent:
            metadata["requires_review"] = True
            metadata["checks_failed"].append("inconsistent")
            logger.warning(f"Inconsistent feedback: {cons_reason}")
        else:
            metadata["checks_passed"].append("consistent")
        
        # Check 6: Consensus voting
        consensus_status = self._check_consensus(
            image_path, predicted_class, correct_class, user_id
        )
        metadata["consensus"] = consensus_status
        
        # Decision logic
        if reputation["reputation_score"] >= 0.8 and len(metadata["checks_failed"]) == 0:
            # High reputation user, auto-accept
            metadata["auto_accept"] = True
            return True, "Feedback được chấp nhận (user uy tín)", metadata
        
        if metadata["requires_review"]:
            # Cần admin review
            return True, "Feedback cần được admin xem xét", metadata
        
        if len(metadata["checks_failed"]) > 0:
            # Có lỗi, reject
            return False, f"Feedback không hợp lệ: {', '.join(metadata['checks_failed'])}", metadata
        
        # All checks passed
        return True, "Feedback hợp lệ", metadata
    
    def _check_rate_limit(self, user_id: str) -> Tuple[bool, str]:
        """
        Kiểm tra rate limit
        
        Returns:
            (is_ok, reason)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Count feedback in last hour
        time_threshold = datetime.now() - timedelta(seconds=RATE_LIMIT_WINDOW)
        
        cursor.execute("""
            SELECT COUNT(*) FROM feedback
            WHERE timestamp > ?
        """, (time_threshold,))
        
        count = cursor.fetchone()[0]
        conn.close()
        
        if count >= MAX_FEEDBACK_PER_HOUR:
            return False, f"Vượt quá giới hạn {MAX_FEEDBACK_PER_HOUR} feedback/giờ. Vui lòng thử lại sau."
        
        return True, "OK"
    
    def _get_user_reputation(self, user_id: str) -> Dict:
        """
        Lấy reputation của user
        
        Returns:
            dict with reputation info
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT total_feedback, accepted_feedback, rejected_feedback,
                   reputation_score, is_blocked
            FROM user_reputation
            WHERE user_id = ?
        """, (user_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            # New user, default reputation
            return {
                "total_feedback": 0,
                "accepted_feedback": 0,
                "rejected_feedback": 0,
                "reputation_score": 1.0,  # Start with perfect score
                "is_blocked": False
            }
        
        return {
            "total_feedback": row[0],
            "accepted_feedback": row[1],
            "rejected_feedback": row[2],
            "reputation_score": row[3],
            "is_blocked": bool(row[4])
        }
    
    def _check_duplicate(self, image_path: str, predicted_class: str, 
                        correct_class: str) -> Tuple[bool, str]:
        """
        Kiểm tra feedback trùng lặp
        
        Returns:
            (is_duplicate, reason)
        """
        # Tạo hash của image
        image_hash = self._hash_image(image_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check if same image + same correction exists
        cursor.execute("""
            SELECT COUNT(*) FROM feedback
            WHERE image_path LIKE ?
            AND predicted_class = ?
            AND correct_class = ?
        """, (f"%{image_hash}%", predicted_class, correct_class))
        
        count = cursor.fetchone()[0]
        conn.close()
        
        if count > 0:
            return True, "Feedback trùng lặp đã tồn tại"
        
        return False, "OK"
    
    def _hash_image(self, image_path: str) -> str:
        """
        Tạo hash của image để detect duplicate
        
        Returns:
            hash string
        """
        try:
            from PIL import Image
            import io
            
            # Load and resize image to standard size
            img = Image.open(image_path)
            img = img.resize((64, 64))  # Small size for fast hashing
            
            # Convert to bytes
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            img_bytes = img_bytes.getvalue()
            
            # Create hash
            return hashlib.md5(img_bytes).hexdigest()[:16]
        except Exception as e:
            logger.warning(f"Failed to hash image: {str(e)}")
            # Fallback to filename
            return hashlib.md5(image_path.encode()).hexdigest()[:16]
    
    def _check_consistency(self, user_id: str, predicted_class: str,
                          correct_class: str) -> Tuple[bool, str]:
        """
        Kiểm tra tính nhất quán của feedback
        
        Ví dụ: User luôn báo cáo Early_Blight → Late_Blight (đáng ngờ)
        
        Returns:
            (is_consistent, reason)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get user's feedback history
        cursor.execute("""
            SELECT predicted_class, correct_class, COUNT(*) as count
            FROM feedback
            GROUP BY predicted_class, correct_class
            HAVING count > 5
        """)
        
        patterns = cursor.fetchall()
        conn.close()
        
        # Check if this user always reports same pattern
        for pred, corr, count in patterns:
            if pred == predicted_class and corr == correct_class and count > 10:
                return False, f"Pattern đáng ngờ: {pred} → {corr} xuất hiện {count} lần"
        
        return True, "OK"
    
    def _check_consensus(self, image_path: str, predicted_class: str,
                        correct_class: str, user_id: str) -> Dict:
        """
        Kiểm tra consensus voting
        
        Nếu nhiều users đồng ý về cùng một correction, tăng độ tin cậy
        
        Returns:
            dict with consensus info
        """
        image_hash = self._hash_image(image_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check existing consensus
        cursor.execute("""
            SELECT vote_count, user_ids
            FROM feedback_consensus
            WHERE image_hash = ?
            AND predicted_class = ?
            AND correct_class = ?
        """, (image_hash, predicted_class, correct_class))
        
        row = cursor.fetchone()
        
        if row:
            vote_count = row[0]
            user_ids = row[1].split(',')
            
            if user_id not in user_ids:
                # New vote
                vote_count += 1
                user_ids.append(user_id)
                
                cursor.execute("""
                    UPDATE feedback_consensus
                    SET vote_count = ?, user_ids = ?
                    WHERE image_hash = ?
                    AND predicted_class = ?
                    AND correct_class = ?
                """, (vote_count, ','.join(user_ids), image_hash, predicted_class, correct_class))
            
            conn.commit()
            conn.close()
            
            return {
                "vote_count": vote_count,
                "has_consensus": vote_count >= CONSENSUS_THRESHOLD,
                "threshold": CONSENSUS_THRESHOLD
            }
        else:
            # First vote
            cursor.execute("""
                INSERT INTO feedback_consensus
                (image_hash, predicted_class, correct_class, vote_count, user_ids)
                VALUES (?, ?, ?, 1, ?)
            """, (image_hash, predicted_class, correct_class, user_id))
            
            conn.commit()
            conn.close()
            
            return {
                "vote_count": 1,
                "has_consensus": False,
                "threshold": CONSENSUS_THRESHOLD
            }
    
    def update_user_reputation(self, user_id: str, feedback_accepted: bool):
        """
        Cập nhật reputation của user sau khi feedback được xử lý
        
        Args:
            user_id: User ID
            feedback_accepted: True nếu feedback được chấp nhận
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get current reputation
        cursor.execute("""
            SELECT total_feedback, accepted_feedback, rejected_feedback, reputation_score
            FROM user_reputation
            WHERE user_id = ?
        """, (user_id,))
        
        row = cursor.fetchone()
        
        if row:
            total, accepted, rejected, score = row
            total += 1
            
            if feedback_accepted:
                accepted += 1
                # Increase reputation
                score = min(1.0, score + 0.05)
            else:
                rejected += 1
                # Decrease reputation
                score = max(0.0, score - 0.1)
            
            # Check if should block user
            is_blocked = False
            if rejected > 10 and rejected / total > 0.5:
                # More than 50% rejected and > 10 rejections
                is_blocked = True
                logger.warning(f"User {user_id} blocked due to low reputation")
            
            cursor.execute("""
                UPDATE user_reputation
                SET total_feedback = ?,
                    accepted_feedback = ?,
                    rejected_feedback = ?,
                    reputation_score = ?,
                    is_blocked = ?,
                    last_feedback_time = ?
                WHERE user_id = ?
            """, (total, accepted, rejected, score, is_blocked, datetime.now(), user_id))
        else:
            # New user
            cursor.execute("""
                INSERT INTO user_reputation
                (user_id, total_feedback, accepted_feedback, rejected_feedback,
                 reputation_score, last_feedback_time)
                VALUES (?, 1, ?, ?, ?, ?)
            """, (user_id, 1 if feedback_accepted else 0, 0 if feedback_accepted else 1,
                  1.0 if feedback_accepted else 0.9, datetime.now()))
        
        conn.commit()
        conn.close()
        
        logger.info(f"Updated reputation for user {user_id}: accepted={feedback_accepted}")
    
    def get_pending_reviews(self) -> List[Dict]:
        """
        Lấy danh sách feedback cần admin review
        
        Returns:
            List of feedback requiring review
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT f.id, f.image_path, f.predicted_class, f.correct_class,
                   f.predicted_confidence, f.timestamp, fv.validation_reason
            FROM feedback f
            JOIN feedback_validation fv ON f.id = fv.feedback_id
            WHERE fv.validation_status = 'pending'
            AND fv.requires_review = 1
            ORDER BY f.timestamp DESC
        """)
        
        columns = ['id', 'image_path', 'predicted_class', 'correct_class',
                  'confidence', 'timestamp', 'reason']
        
        results = []
        for row in cursor.fetchall():
            results.append(dict(zip(columns, row)))
        
        conn.close()
        
        return results
    
    def approve_feedback(self, feedback_id: int, admin_id: str):
        """
        Admin approve feedback
        
        Args:
            feedback_id: Feedback ID
            admin_id: Admin user ID
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE feedback_validation
            SET validation_status = 'approved',
                reviewed_by = ?,
                reviewed_at = ?
            WHERE feedback_id = ?
        """, (admin_id, datetime.now(), feedback_id))
        
        conn.commit()
        conn.close()
        
        logger.info(f"Feedback {feedback_id} approved by {admin_id}")
    
    def reject_feedback(self, feedback_id: int, admin_id: str, reason: str):
        """
        Admin reject feedback
        
        Args:
            feedback_id: Feedback ID
            admin_id: Admin user ID
            reason: Rejection reason
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE feedback_validation
            SET validation_status = 'rejected',
                validation_reason = ?,
                reviewed_by = ?,
                reviewed_at = ?
            WHERE feedback_id = ?
        """, (reason, admin_id, datetime.now(), feedback_id))
        
        # Mark feedback as not usable for retrain
        cursor.execute("""
            UPDATE feedback
            SET used_in_retrain = -1
            WHERE id = ?
        """, (feedback_id,))
        
        conn.commit()
        conn.close()
        
        logger.info(f"Feedback {feedback_id} rejected by {admin_id}: {reason}")


# ============================================================================
# Convenience Functions
# ============================================================================

_validator = None

def get_validator(db_path=None) -> FeedbackValidator:
    """Get global validator instance"""
    global _validator
    
    if _validator is None:
        from feedback_system import FEEDBACK_DB
        _validator = FeedbackValidator(db_path or FEEDBACK_DB)
    
    return _validator


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Feedback Validator - Test")
    print("=" * 80)
    
    from feedback_system import FEEDBACK_DB
    validator = FeedbackValidator(FEEDBACK_DB)
    
    # Test validation
    print("\n1. Testing validation...")
    is_valid, reason, metadata = validator.validate_feedback(
        user_id="test_user",
        image_path="test_image.jpg",
        predicted_class="Early_Blight",
        predicted_confidence=95.0,
        correct_class="Late_Blight"
    )
    
    print(f"   Valid: {is_valid}")
    print(f"   Reason: {reason}")
    print(f"   Checks passed: {metadata['checks_passed']}")
    print(f"   Checks failed: {metadata['checks_failed']}")
    print(f"   Requires review: {metadata['requires_review']}")
    
    # Test reputation
    print("\n2. Testing reputation...")
    reputation = validator._get_user_reputation("test_user")
    print(f"   Reputation score: {reputation['reputation_score']:.2f}")
    print(f"   Total feedback: {reputation['total_feedback']}")
    
    print("\n" + "=" * 80)
