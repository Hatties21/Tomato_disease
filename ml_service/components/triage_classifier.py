"""
Triage Classifier Component

This module implements the triage classification system that assigns urgency levels
to X-ray findings based on detected diseases and their characteristics.

Triage Levels:
- CRITICAL: Emergency cases requiring immediate attention (Pneumothorax, Massive Effusion)
- URGENT: Cases needing prompt attention (TB, Large Masses, Pneumonia)
- ROUTINE: Standard follow-up cases (Mild findings, small abnormalities)
- NORMAL: No significant abnormalities detected

Author: Medical AI Team
Date: 2026-01-28
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TriageLevel(Enum):
    """Triage level enumeration"""
    CRITICAL = "critical"  # 🔴 Emergency
    URGENT = "urgent"      # 🟡 Needs prompt attention
    ROUTINE = "routine"    # 🟢 Standard follow-up
    NORMAL = "normal"      # ⚪ No abnormalities


@dataclass
class TriageRule:
    """Triage rule for a specific disease"""
    disease_name: str
    level: TriageLevel
    priority: int  # Higher = more urgent (0-100)
    min_confidence: float
    min_area: Optional[float] = None  # Minimum bounding box area (optional)
    
    def matches(self, detection) -> bool:
        """
        Check if detection matches this rule
        
        Args:
            detection: Detection object with disease_name, confidence, bbox
            
        Returns:
            True if detection matches rule conditions
        """
        # Check disease name
        if detection.disease_name != self.disease_name:
            return False
        
        # Check confidence threshold
        if detection.confidence < self.min_confidence:
            return False
        
        # Check area threshold if specified
        if self.min_area is not None:
            area = detection.get_area()
            if area < self.min_area:
                return False
        
        return True


class TriageClassifier:
    """
    Triage Classifier for X-ray findings
    
    Assigns urgency levels based on detected diseases and their characteristics.
    Uses rule-based system with priority scoring.
    """
    
    # Triage level constants
    CRITICAL = TriageLevel.CRITICAL.value
    URGENT = TriageLevel.URGENT.value
    ROUTINE = TriageLevel.ROUTINE.value
    NORMAL = TriageLevel.NORMAL.value
    
    def __init__(self):
        """Initialize triage classifier with predefined rules"""
        self.rules = self._initialize_rules()
        logger.info(f"TriageClassifier initialized with {len(self.rules)} rules")
    
    def _initialize_rules(self) -> List[TriageRule]:
        """
        Initialize triage rules for all diseases
        
        Returns:
            List of TriageRule objects
        """
        rules = [
            # CRITICAL LEVEL (Priority 90-100)
            TriageRule(
                disease_name="Pneumothorax",
                level=TriageLevel.CRITICAL,
                priority=100,
                min_confidence=0.7
            ),
            TriageRule(
                disease_name="Pleural Effusion",
                level=TriageLevel.CRITICAL,
                priority=95,
                min_confidence=0.7,
                min_area=50000  # Massive effusion
            ),
            
            # URGENT LEVEL (Priority 70-89)
            TriageRule(
                disease_name="Tuberculosis",
                level=TriageLevel.URGENT,
                priority=80,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Mass",
                level=TriageLevel.URGENT,
                priority=75,
                min_confidence=0.6,
                min_area=10000  # Large mass
            ),
            TriageRule(
                disease_name="Nodule",
                level=TriageLevel.URGENT,
                priority=73,
                min_confidence=0.7,
                min_area=5000  # Large nodule
            ),
            TriageRule(
                disease_name="Pneumonia",
                level=TriageLevel.URGENT,
                priority=70,
                min_confidence=0.7
            ),
            
            # ROUTINE LEVEL (Priority 40-69)
            TriageRule(
                disease_name="Infiltration",
                level=TriageLevel.ROUTINE,
                priority=60,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Consolidation",
                level=TriageLevel.ROUTINE,
                priority=58,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Atelectasis",
                level=TriageLevel.ROUTINE,
                priority=55,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Pleural Effusion",
                level=TriageLevel.ROUTINE,
                priority=50,
                min_confidence=0.6,
                min_area=None  # Small/moderate effusion
            ),
            TriageRule(
                disease_name="Mass",
                level=TriageLevel.ROUTINE,
                priority=48,
                min_confidence=0.5,
                min_area=None  # Small mass
            ),
            TriageRule(
                disease_name="Nodule",
                level=TriageLevel.ROUTINE,
                priority=45,
                min_confidence=0.6,
                min_area=None  # Small nodule
            ),
            TriageRule(
                disease_name="Edema",
                level=TriageLevel.ROUTINE,
                priority=43,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Emphysema",
                level=TriageLevel.ROUTINE,
                priority=40,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Fibrosis",
                level=TriageLevel.ROUTINE,
                priority=40,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Pleural Thickening",
                level=TriageLevel.ROUTINE,
                priority=38,
                min_confidence=0.6
            ),
            TriageRule(
                disease_name="Cardiomegaly",
                level=TriageLevel.ROUTINE,
                priority=35,
                min_confidence=0.7
            ),
            TriageRule(
                disease_name="Hernia",
                level=TriageLevel.ROUTINE,
                priority=30,
                min_confidence=0.7
            ),
        ]
        
        return rules
    
    def classify(self, detections: List) -> str:
        """
        Classify triage level based on detections
        
        Args:
            detections: List of Detection objects
            
        Returns:
            Triage level string (critical, urgent, routine, or normal)
        """
        if not detections or len(detections) == 0:
            return self.NORMAL
        
        # Get priority score for each detection
        max_priority = 0
        max_level = TriageLevel.NORMAL
        
        for detection in detections:
            priority, level = self.get_priority_score(detection)
            if priority > max_priority:
                max_priority = priority
                max_level = level
        
        # Return the highest priority level found
        return max_level.value
    
    def get_priority_score(self, detection) -> Tuple[int, TriageLevel]:
        """
        Get priority score for a single detection
        
        Args:
            detection: Detection object with disease_name, confidence, bbox
            
        Returns:
            Tuple of (priority_score, triage_level)
        """
        # Find matching rules
        matching_rules = []
        for rule in self.rules:
            if rule.matches(detection):
                matching_rules.append(rule)
        
        # If no rules match, return default routine level
        if not matching_rules:
            return (0, TriageLevel.NORMAL)
        
        # Return the highest priority rule
        best_rule = max(matching_rules, key=lambda r: r.priority)
        return (best_rule.priority, best_rule.level)
    
    def get_triage_summary(self, detections: List) -> Dict:
        """
        Get detailed triage summary
        
        Args:
            detections: List of Detection objects
            
        Returns:
            Dictionary with triage summary information
        """
        if not detections or len(detections) == 0:
            return {
                'triage_level': self.NORMAL,
                'priority_score': 0,
                'critical_findings': [],
                'urgent_findings': [],
                'routine_findings': [],
                'total_findings': 0
            }
        
        # Classify each detection
        critical_findings = []
        urgent_findings = []
        routine_findings = []
        max_priority = 0
        
        for detection in detections:
            priority, level = self.get_priority_score(detection)
            
            finding_info = {
                'disease': detection.disease_name,
                'confidence': detection.confidence,
                'priority': priority
            }
            
            if level == TriageLevel.CRITICAL:
                critical_findings.append(finding_info)
            elif level == TriageLevel.URGENT:
                urgent_findings.append(finding_info)
            elif level == TriageLevel.ROUTINE:
                routine_findings.append(finding_info)
            
            max_priority = max(max_priority, priority)
        
        # Determine overall triage level
        if critical_findings:
            triage_level = self.CRITICAL
        elif urgent_findings:
            triage_level = self.URGENT
        elif routine_findings:
            triage_level = self.ROUTINE
        else:
            triage_level = self.NORMAL
        
        return {
            'triage_level': triage_level,
            'priority_score': max_priority,
            'critical_findings': critical_findings,
            'urgent_findings': urgent_findings,
            'routine_findings': routine_findings,
            'total_findings': len(detections)
        }
    
    def get_triage_color(self, triage_level: str) -> str:
        """
        Get color code for triage level
        
        Args:
            triage_level: Triage level string
            
        Returns:
            Color code (hex or name)
        """
        color_map = {
            self.CRITICAL: '#FF0000',  # Red
            self.URGENT: '#FFA500',    # Orange
            self.ROUTINE: '#00FF00',   # Green
            self.NORMAL: '#FFFFFF'     # White
        }
        return color_map.get(triage_level, '#FFFFFF')
    
    def get_triage_emoji(self, triage_level: str) -> str:
        """
        Get emoji for triage level
        
        Args:
            triage_level: Triage level string
            
        Returns:
            Emoji string
        """
        emoji_map = {
            self.CRITICAL: '🔴',
            self.URGENT: '🟡',
            self.ROUTINE: '🟢',
            self.NORMAL: '⚪'
        }
        return emoji_map.get(triage_level, '⚪')
    
    def get_triage_description(self, triage_level: str) -> str:
        """
        Get description for triage level
        
        Args:
            triage_level: Triage level string
            
        Returns:
            Description string
        """
        description_map = {
            self.CRITICAL: 'Emergency - Requires immediate attention',
            self.URGENT: 'Urgent - Needs prompt medical evaluation',
            self.ROUTINE: 'Routine - Standard follow-up recommended',
            self.NORMAL: 'Normal - No significant abnormalities detected'
        }
        return description_map.get(triage_level, 'Unknown')


# ============================================================================
# Utility Functions
# ============================================================================

def create_triage_report(detections: List, classifier: TriageClassifier = None) -> str:
    """
    Create a formatted triage report
    
    Args:
        detections: List of Detection objects
        classifier: TriageClassifier instance (creates new if None)
        
    Returns:
        Formatted report string
    """
    if classifier is None:
        classifier = TriageClassifier()
    
    summary = classifier.get_triage_summary(detections)
    
    report = []
    report.append("=" * 60)
    report.append("TRIAGE REPORT")
    report.append("=" * 60)
    report.append(f"Triage Level: {summary['triage_level'].upper()} {classifier.get_triage_emoji(summary['triage_level'])}")
    report.append(f"Priority Score: {summary['priority_score']}")
    report.append(f"Description: {classifier.get_triage_description(summary['triage_level'])}")
    report.append(f"Total Findings: {summary['total_findings']}")
    report.append("")
    
    if summary['critical_findings']:
        report.append("🔴 CRITICAL FINDINGS:")
        for finding in summary['critical_findings']:
            report.append(f"  - {finding['disease']} (confidence: {finding['confidence']:.2f}, priority: {finding['priority']})")
        report.append("")
    
    if summary['urgent_findings']:
        report.append("🟡 URGENT FINDINGS:")
        for finding in summary['urgent_findings']:
            report.append(f"  - {finding['disease']} (confidence: {finding['confidence']:.2f}, priority: {finding['priority']})")
        report.append("")
    
    if summary['routine_findings']:
        report.append("🟢 ROUTINE FINDINGS:")
        for finding in summary['routine_findings']:
            report.append(f"  - {finding['disease']} (confidence: {finding['confidence']:.2f}, priority: {finding['priority']})")
        report.append("")
    
    report.append("=" * 60)
    
    return "\n".join(report)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # This is for testing purposes only
    from lung_detection_model import Detection
    
    # Create sample detections
    detections = [
        Detection(
            bbox=[100, 100, 200, 200],
            confidence=0.85,
            class_id=0,
            disease_name="Pneumothorax"
        ),
        Detection(
            bbox=[300, 300, 400, 400],
            confidence=0.75,
            class_id=1,
            disease_name="Pneumonia"
        )
    ]
    
    # Create classifier
    classifier = TriageClassifier()
    
    # Classify
    triage_level = classifier.classify(detections)
    print(f"Triage Level: {triage_level}")
    
    # Get detailed summary
    summary = classifier.get_triage_summary(detections)
    print(f"\nDetailed Summary:")
    print(f"  Priority Score: {summary['priority_score']}")
    print(f"  Critical Findings: {len(summary['critical_findings'])}")
    print(f"  Urgent Findings: {len(summary['urgent_findings'])}")
    print(f"  Routine Findings: {len(summary['routine_findings'])}")
    
    # Generate report
    report = create_triage_report(detections, classifier)
    print(f"\n{report}")
