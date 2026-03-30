"""
Segmentation Data Models

This module defines data models for SAM 3 lung segmentation integration.
Includes SegmentationMask, SegmentationResult, TemporalComparison, and related models.

Key Features:
- SegmentationMask: Pixel-level mask with metadata
- SegmentationResult: Complete prediction result with segmentation
- TemporalComparison: Visit-to-visit disease tracking
- ProgressionTrend: Longitudinal disease progression analysis
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
import cv2

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# SegmentationMask Data Model
# ============================================================================

@dataclass
class SegmentationMask:
    """
    Pixel-level segmentation mask with metadata
    
    Attributes:
        mask: Binary mask (H, W) with 0/1 values, dtype: uint8
        confidence: Mask confidence score (0.0 to 1.0)
        bbox: Bounding box (x_min, y_min, x_max, y_max)
        disease_name: Disease type
        area_pixels: Area in pixels
        area_percentage: Percentage of lung area (0.0 to 100.0)
        severity_level: 'minimal', 'mild', 'moderate', 'severe', 'critical'
    """
    mask: np.ndarray
    confidence: float
    bbox: Tuple[int, int, int, int]
    disease_name: str
    area_pixels: int = 0
    area_percentage: float = 0.0
    severity_level: str = "unknown"
    
    def to_dict(self) -> Dict:
        """
        Convert to dictionary for JSON serialization
        
        Note: mask array is not included in dict (too large).
        Use to_rle() or save mask separately.
        
        Returns:
            Dictionary representation without mask array
        """
        return {
            'confidence': float(self.confidence),
            'bbox': list(self.bbox),
            'disease_name': self.disease_name,
            'area_pixels': int(self.area_pixels),
            'area_percentage': float(self.area_percentage),
            'severity_level': self.severity_level,
            'mask_shape': self.mask.shape if self.mask is not None else None
        }
    
    def to_rle(self) -> Dict:
        """
        Convert mask to Run-Length Encoding (RLE) format
        
        RLE format is compact and efficient for storage/transmission.
        Format: {'size': [H, W], 'counts': [run1, run2, ...]}
        
        Returns:
            Dictionary with RLE encoded mask
        """
        if self.mask is None or self.mask.size == 0:
            return {'size': [0, 0], 'counts': []}
        
        # Flatten mask to 1D
        flat_mask = self.mask.flatten()
        
        # Run-length encoding
        counts = []
        current_value = flat_mask[0]
        current_count = 1
        
        for value in flat_mask[1:]:
            if value == current_value:
                current_count += 1
            else:
                counts.append(int(current_count))
                current_value = value
                current_count = 1
        
        # Append last run
        counts.append(int(current_count))
        
        return {
            'size': list(self.mask.shape),
            'counts': counts,
            'disease_name': self.disease_name,
            'confidence': float(self.confidence),
            'bbox': list(self.bbox)
        }
    
    @staticmethod
    def from_rle(rle_dict: Dict) -> 'SegmentationMask':
        """
        Create SegmentationMask from RLE format
        
        Args:
            rle_dict: Dictionary with RLE encoded mask
            
        Returns:
            SegmentationMask object
        """
        size = rle_dict['size']
        counts = rle_dict['counts']
        
        # Decode RLE
        flat_mask = []
        current_value = 0
        
        for count in counts:
            flat_mask.extend([current_value] * count)
            current_value = 1 - current_value
        
        # Reshape to original size
        mask = np.array(flat_mask, dtype=np.uint8).reshape(size)
        
        return SegmentationMask(
            mask=mask,
            confidence=rle_dict.get('confidence', 0.0),
            bbox=tuple(rle_dict.get('bbox', [0, 0, 0, 0])),
            disease_name=rle_dict.get('disease_name', 'unknown')
        )
    
    def to_polygon(self) -> List[List[int]]:
        """
        Convert mask to polygon coordinates (contours)
        
        Returns:
            List of polygons, each polygon is a list of [x, y] coordinates
        """
        if self.mask is None or self.mask.size == 0:
            return []
        
        # Find contours
        contours, _ = cv2.findContours(
            self.mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Convert contours to polygon format
        polygons = []
        for contour in contours:
            # Flatten contour and convert to list
            polygon = contour.reshape(-1, 2).tolist()
            if len(polygon) >= 3:  # Valid polygon needs at least 3 points
                polygons.append(polygon)
        
        return polygons
    
    def iou(self, other: 'SegmentationMask') -> float:
        """
        Calculate Intersection over Union with another mask
        
        Args:
            other: Another SegmentationMask object
            
        Returns:
            IoU score (0.0 to 1.0)
        """
        if self.mask is None or other.mask is None:
            return 0.0
        
        # Ensure masks have same shape
        if self.mask.shape != other.mask.shape:
            return 0.0
        
        # Calculate intersection and union
        intersection = np.logical_and(self.mask, other.mask).sum()
        union = np.logical_or(self.mask, other.mask).sum()
        
        if union == 0:
            return 0.0
        
        return float(intersection / union)
    
    def get_contours(self) -> List[np.ndarray]:
        """
        Extract contour points from mask
        
        Returns:
            List of contour arrays, each shape (N, 1, 2)
        """
        if self.mask is None or self.mask.size == 0:
            return []
        
        contours, _ = cv2.findContours(
            self.mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        return list(contours)
    
    def __repr__(self) -> str:
        """String representation"""
        return (f"SegmentationMask(disease='{self.disease_name}', "
                f"area={self.area_pixels}px ({self.area_percentage:.1f}%), "
                f"severity='{self.severity_level}', conf={self.confidence:.3f})")


# ============================================================================
# SegmentationResult Data Model
# ============================================================================

@dataclass
class SegmentationResult:
    """
    Complete prediction result with segmentation masks
    
    Extends detection results with pixel-level segmentation data,
    area measurements, severity scores, and performance metrics.
    
    Attributes:
        detections: List of Detection objects from YOLO
        segmentation_masks: List of SegmentationMask objects
        total_affected_area_percentage: Total lung area affected (0.0 to 100.0)
        severity_scores: Dict mapping disease_name -> severity_score (0-100)
        visualization_path: Path to saved visualization image
        detection_time_ms: YOLO detection time in milliseconds
        segmentation_time_ms: SAM 3 segmentation time in milliseconds
        timestamp: Result generation timestamp
    """
    detections: List[Any]  # List of Detection objects
    segmentation_masks: List[SegmentationMask] = field(default_factory=list)
    total_affected_area_percentage: float = 0.0
    severity_scores: Dict[str, float] = field(default_factory=dict)
    visualization_path: Optional[str] = None
    detection_time_ms: float = 0.0
    segmentation_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        """
        Convert to dictionary for JSON serialization
        
        Returns:
            Dictionary representation
        """
        return {
            'detections': [det.to_dict() if hasattr(det, 'to_dict') else det for det in self.detections],
            'segmentation_masks': [mask.to_dict() for mask in self.segmentation_masks],
            'total_affected_area_percentage': float(self.total_affected_area_percentage),
            'severity_scores': {k: float(v) for k, v in self.severity_scores.items()},
            'visualization_path': self.visualization_path,
            'detection_time_ms': float(self.detection_time_ms),
            'segmentation_time_ms': float(self.segmentation_time_ms),
            'total_time_ms': float(self.detection_time_ms + self.segmentation_time_ms),
            'timestamp': self.timestamp,
            'num_detections': len(self.detections),
            'num_masks': len(self.segmentation_masks)
        }
    
    def to_json(self) -> str:
        """
        Convert to JSON string
        
        Returns:
            JSON string representation
        """
        return json.dumps(self.to_dict(), indent=2)
    
    def get_critical_masks(self, severity_threshold: str = 'severe') -> List[SegmentationMask]:
        """
        Get masks with severity level >= threshold
        
        Args:
            severity_threshold: Minimum severity level
                              ('minimal', 'mild', 'moderate', 'severe', 'critical')
        
        Returns:
            List of critical SegmentationMask objects
        """
        severity_order = ['minimal', 'mild', 'moderate', 'severe', 'critical']
        
        if severity_threshold not in severity_order:
            return []
        
        threshold_idx = severity_order.index(severity_threshold)
        
        critical_masks = []
        for mask in self.segmentation_masks:
            if mask.severity_level in severity_order:
                mask_idx = severity_order.index(mask.severity_level)
                if mask_idx >= threshold_idx:
                    critical_masks.append(mask)
        
        return critical_masks
    
    def __repr__(self) -> str:
        """String representation"""
        return (f"SegmentationResult(detections={len(self.detections)}, "
                f"masks={len(self.segmentation_masks)}, "
                f"affected_area={self.total_affected_area_percentage:.1f}%, "
                f"time={self.detection_time_ms + self.segmentation_time_ms:.1f}ms)")


# ============================================================================
# TemporalComparison Data Model
# ============================================================================

@dataclass
class TemporalComparison:
    """
    Comparison between two patient visits
    
    Tracks disease progression or improvement between visits.
    
    Attributes:
        patient_id: Patient identifier
        visit1_date: First visit date (ISO format)
        visit2_date: Second visit date (ISO format)
        disease_name: Disease being tracked
        area_change_percentage: Change in affected area (positive = worse, negative = better)
        progression_status: 'improved', 'stable', 'progressed'
        visit1_area_percentage: Area percentage at first visit
        visit2_area_percentage: Area percentage at second visit
        visit1_severity: Severity level at first visit
        visit2_severity: Severity level at second visit
        comparison_visualization_path: Path to side-by-side comparison image
    """
    patient_id: str
    visit1_date: str
    visit2_date: str
    disease_name: str
    area_change_percentage: float = 0.0
    progression_status: str = "stable"
    visit1_area_percentage: float = 0.0
    visit2_area_percentage: float = 0.0
    visit1_severity: str = "unknown"
    visit2_severity: str = "unknown"
    comparison_visualization_path: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """
        Convert to dictionary for JSON serialization
        
        Returns:
            Dictionary representation
        """
        return {
            'patient_id': self.patient_id,
            'visit1_date': self.visit1_date,
            'visit2_date': self.visit2_date,
            'disease_name': self.disease_name,
            'area_change_percentage': float(self.area_change_percentage),
            'progression_status': self.progression_status,
            'visit1_area_percentage': float(self.visit1_area_percentage),
            'visit2_area_percentage': float(self.visit2_area_percentage),
            'visit1_severity': self.visit1_severity,
            'visit2_severity': self.visit2_severity,
            'comparison_visualization_path': self.comparison_visualization_path
        }
    
    def __repr__(self) -> str:
        """String representation"""
        return (f"TemporalComparison(patient='{self.patient_id}', "
                f"disease='{self.disease_name}', "
                f"status='{self.progression_status}', "
                f"change={self.area_change_percentage:+.1f}%)")


# ============================================================================
# ProgressionTrend Data Model
# ============================================================================

@dataclass
class ProgressionTrend:
    """
    Multi-visit disease progression trend analysis
    
    Analyzes disease progression across multiple visits.
    
    Attributes:
        patient_id: Patient identifier
        disease_name: Disease being tracked
        visit_dates: List of visit dates (ISO format)
        area_percentages: List of area percentages for each visit
        severity_levels: List of severity levels for each visit
        trend: 'improving', 'stable', 'worsening'
        average_change_per_month: Average area change per month (percentage points)
        num_visits: Number of visits analyzed
    """
    patient_id: str
    disease_name: str
    visit_dates: List[str] = field(default_factory=list)
    area_percentages: List[float] = field(default_factory=list)
    severity_levels: List[str] = field(default_factory=list)
    trend: str = "stable"
    average_change_per_month: float = 0.0
    num_visits: int = 0
    
    def to_dict(self) -> Dict:
        """
        Convert to dictionary for JSON serialization
        
        Returns:
            Dictionary representation
        """
        return {
            'patient_id': self.patient_id,
            'disease_name': self.disease_name,
            'visit_dates': self.visit_dates,
            'area_percentages': [float(x) for x in self.area_percentages],
            'severity_levels': self.severity_levels,
            'trend': self.trend,
            'average_change_per_month': float(self.average_change_per_month),
            'num_visits': self.num_visits
        }
    
    def __repr__(self) -> str:
        """String representation"""
        return (f"ProgressionTrend(patient='{self.patient_id}', "
                f"disease='{self.disease_name}', "
                f"trend='{self.trend}', "
                f"visits={self.num_visits})")


# ============================================================================
# SegmentationConfig Data Model
# ============================================================================

@dataclass
class SegmentationConfig:
    """
    Configuration for SAM 3 segmentation pipeline
    
    Attributes:
        # SAM 3 Model Settings
        sam3_model_path: Path to SAM 3 model weights
        sam3_model_variant: 'vit_h', 'vit_l', or 'vit_b'
        sam3_device: 'cuda' or 'cpu'
        
        # Pipeline Settings
        enable_segmentation: Enable/disable segmentation
        enable_text_prompts: Enable text-guided segmentation
        confidence_threshold: Minimum confidence for segmentation
        
        # Severity Thresholds (percentage of lung area)
        severity_thresholds: Dict mapping severity level -> (min%, max%)
        disease_specific_thresholds: Dict mapping disease -> custom thresholds
        
        # Performance Settings
        batch_size: Batch size for parallel processing
        enable_caching: Enable SAM 3 embedding caching
        max_cache_size: Maximum cache size in MB
        
        # Visualization Settings
        visualization_enabled: Enable visualization generation
        visualization_opacity: Overlay opacity (0.0 to 1.0)
        disease_colors: Dict mapping disease -> RGB color
        
        # Export Settings
        export_formats: List of export formats ('png', 'coco_json', 'rle')
        export_dir: Directory for exported masks
        
        # Temporal Tracking Settings
        temporal_tracking_enabled: Enable temporal tracking
        temporal_storage_backend: 'filesystem' or 'database'
        temporal_storage_path: Path for temporal data storage
    """
    # SAM 3 Model Settings
    sam3_model_path: str = "models/sam3/sam3_vit_h.pth"
    sam3_model_variant: str = "vit_h"
    sam3_device: str = "cuda"
    
    # Pipeline Settings
    enable_segmentation: bool = True
    enable_text_prompts: bool = False
    confidence_threshold: float = 0.5
    
    # Severity Thresholds (default)
    severity_thresholds: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'minimal': (0.0, 10.0),
        'mild': (10.0, 25.0),
        'moderate': (25.0, 50.0),
        'severe': (50.0, 75.0),
        'critical': (75.0, 100.0)
    })
    
    # Disease-specific thresholds
    disease_specific_thresholds: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=lambda: {
        'Pneumothorax': {
            'minimal': (0.0, 5.0),
            'mild': (5.0, 15.0),
            'moderate': (15.0, 30.0),
            'severe': (30.0, 50.0),
            'critical': (50.0, 100.0)
        },
        'Pleural Effusion': {
            'minimal': (0.0, 10.0),
            'mild': (10.0, 25.0),
            'moderate': (25.0, 50.0),
            'severe': (50.0, 75.0),
            'critical': (75.0, 100.0)
        }
    })
    
    # Performance Settings
    batch_size: int = 4
    enable_caching: bool = True
    max_cache_size: int = 1024  # MB
    
    # Visualization Settings
    visualization_enabled: bool = True
    visualization_opacity: float = 0.4
    disease_colors: Dict[str, Tuple[int, int, int]] = field(default_factory=lambda: {
        'Pneumonia': (255, 0, 0),        # Red
        'Pneumothorax': (255, 165, 0),   # Orange
        'Pleural Effusion': (0, 0, 255), # Blue
        'Atelectasis': (255, 255, 0),    # Yellow
        'Infiltration': (255, 0, 255),   # Magenta
        'Mass': (128, 0, 128),           # Purple
        'Nodule': (0, 255, 255),         # Cyan
        'Tuberculosis': (255, 128, 0),   # Dark Orange
        'default': (0, 255, 0)           # Green
    })
    
    # Export Settings
    export_formats: List[str] = field(default_factory=lambda: ['png', 'coco_json', 'rle'])
    export_dir: str = "backend/uploads/segmentation_masks"
    
    # Temporal Tracking Settings
    temporal_tracking_enabled: bool = True
    temporal_storage_backend: str = "filesystem"
    temporal_storage_path: str = "backend/uploads/temporal_data"
    
    def to_dict(self) -> Dict:
        """
        Convert to dictionary for JSON serialization
        
        Returns:
            Dictionary representation
        """
        return asdict(self)
    
    def validate(self) -> bool:
        """
        Validate configuration parameters
        
        Returns:
            True if valid, raises ValidationError otherwise
        """
        # Validate model variant
        if self.sam3_model_variant not in ['vit_h', 'vit_l', 'vit_b']:
            raise ValidationError(f"Invalid SAM 3 model variant: {self.sam3_model_variant}")
        
        # Validate device
        if self.sam3_device not in ['cuda', 'cpu']:
            raise ValidationError(f"Invalid device: {self.sam3_device}")
        
        # Validate confidence threshold
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValidationError(f"Confidence threshold must be in [0.0, 1.0]: {self.confidence_threshold}")
        
        # Validate visualization opacity
        if not 0.0 <= self.visualization_opacity <= 1.0:
            raise ValidationError(f"Visualization opacity must be in [0.0, 1.0]: {self.visualization_opacity}")
        
        # Validate export formats
        valid_formats = ['png', 'coco_json', 'rle']
        for fmt in self.export_formats:
            if fmt not in valid_formats:
                raise ValidationError(f"Invalid export format: {fmt}")
        
        # Validate storage backend
        if self.temporal_storage_backend not in ['filesystem', 'database']:
            raise ValidationError(f"Invalid storage backend: {self.temporal_storage_backend}")
        
        return True
    
    def __repr__(self) -> str:
        """String representation"""
        return (f"SegmentationConfig(model={self.sam3_model_variant}, "
                f"device={self.sam3_device}, "
                f"segmentation_enabled={self.enable_segmentation})")


# ============================================================================
# Custom Exceptions
# ============================================================================

class SegmentationError(Exception):
    """Base exception for segmentation errors"""
    pass


class ModelLoadError(SegmentationError):
    """SAM 3 model loading failed"""
    pass


class InferenceError(SegmentationError):
    """Segmentation inference failed"""
    pass


class ValidationError(SegmentationError):
    """Data validation failed"""
    pass


class ExportError(SegmentationError):
    """Mask export failed"""
    pass


def main():
    """Test all segmentation data models"""
    try:
        print("Testing Segmentation Data Models")
        print("=" * 80)
        
        # ========================================================================
        # Test SegmentationMask
        # ========================================================================
        print("\n1. Testing SegmentationMask...")
        print("-" * 80)
        
        # Create test mask
        test_mask = np.zeros((512, 512), dtype=np.uint8)
        test_mask[100:200, 150:250] = 1  # 100x100 region
        
        # Create SegmentationMask
        seg_mask = SegmentationMask(
            mask=test_mask,
            confidence=0.85,
            bbox=(150, 100, 250, 200),
            disease_name="Pneumonia",
            area_pixels=10000,
            area_percentage=15.5,
            severity_level="moderate"
        )
        
        print(f"✓ Created: {seg_mask}")
        
        # Test methods
        mask_dict = seg_mask.to_dict()
        print(f"  to_dict() keys: {list(mask_dict.keys())}")
        
        rle = seg_mask.to_rle()
        print(f"  to_rle() counts: {len(rle['counts'])} runs")
        
        restored = SegmentationMask.from_rle(rle)
        print(f"  from_rle() equal: {np.array_equal(seg_mask.mask, restored.mask)}")
        
        polygons = seg_mask.to_polygon()
        print(f"  to_polygon(): {len(polygons)} polygons")
        
        # ========================================================================
        # Test SegmentationResult
        # ========================================================================
        print("\n2. Testing SegmentationResult...")
        print("-" * 80)
        
        # Create mock detections
        mock_detections = [
            {'disease_name': 'Pneumonia', 'bbox': [150, 100, 250, 200], 'confidence': 0.85},
            {'disease_name': 'Infiltration', 'bbox': [300, 200, 400, 300], 'confidence': 0.75}
        ]
        
        # Create second mask
        test_mask2 = np.zeros((512, 512), dtype=np.uint8)
        test_mask2[200:300, 300:400] = 1
        
        seg_mask2 = SegmentationMask(
            mask=test_mask2,
            confidence=0.75,
            bbox=(300, 200, 400, 300),
            disease_name="Infiltration",
            area_pixels=10000,
            area_percentage=12.0,
            severity_level="mild"
        )
        
        # Create SegmentationResult
        seg_result = SegmentationResult(
            detections=mock_detections,
            segmentation_masks=[seg_mask, seg_mask2],
            total_affected_area_percentage=27.5,
            severity_scores={'Pneumonia': 65.0, 'Infiltration': 45.0},
            detection_time_ms=150.5,
            segmentation_time_ms=320.8
        )
        
        print(f"✓ Created: {seg_result}")
        
        result_dict = seg_result.to_dict()
        print(f"  to_dict() keys: {list(result_dict.keys())}")
        print(f"  Total time: {result_dict['total_time_ms']:.1f}ms")
        
        critical_masks = seg_result.get_critical_masks('moderate')
        print(f"  get_critical_masks('moderate'): {len(critical_masks)} masks")
        
        json_str = seg_result.to_json()
        print(f"  to_json() length: {len(json_str)} chars")
        
        # ========================================================================
        # Test TemporalComparison
        # ========================================================================
        print("\n3. Testing TemporalComparison...")
        print("-" * 80)
        
        temporal_comp = TemporalComparison(
            patient_id="P12345",
            visit1_date="2024-01-15",
            visit2_date="2024-02-15",
            disease_name="Pneumonia",
            area_change_percentage=5.5,
            progression_status="progressed",
            visit1_area_percentage=15.5,
            visit2_area_percentage=21.0,
            visit1_severity="moderate",
            visit2_severity="severe"
        )
        
        print(f"✓ Created: {temporal_comp}")
        
        comp_dict = temporal_comp.to_dict()
        print(f"  to_dict() keys: {list(comp_dict.keys())}")
        print(f"  Status: {comp_dict['progression_status']}")
        print(f"  Change: {comp_dict['area_change_percentage']:+.1f}%")
        
        # ========================================================================
        # Test ProgressionTrend
        # ========================================================================
        print("\n4. Testing ProgressionTrend...")
        print("-" * 80)
        
        progression = ProgressionTrend(
            patient_id="P12345",
            disease_name="Pneumonia",
            visit_dates=["2024-01-15", "2024-02-15", "2024-03-15"],
            area_percentages=[15.5, 21.0, 18.5],
            severity_levels=["moderate", "severe", "moderate"],
            trend="stable",
            average_change_per_month=1.5,
            num_visits=3
        )
        
        print(f"✓ Created: {progression}")
        
        trend_dict = progression.to_dict()
        print(f"  to_dict() keys: {list(trend_dict.keys())}")
        print(f"  Trend: {trend_dict['trend']}")
        print(f"  Visits: {trend_dict['num_visits']}")
        print(f"  Avg change/month: {trend_dict['average_change_per_month']:+.1f}%")
        
        # ========================================================================
        # Test SegmentationConfig
        # ========================================================================
        print("\n5. Testing SegmentationConfig...")
        print("-" * 80)
        
        config = SegmentationConfig(
            sam3_model_path="models/sam3/sam3_vit_h.pth",
            sam3_model_variant="vit_h",
            sam3_device="cuda",
            enable_segmentation=True,
            confidence_threshold=0.5
        )
        
        print(f"✓ Created: {config}")
        
        # Test validation
        try:
            config.validate()
            print("  validate(): ✓ Configuration valid")
        except ValidationError as e:
            print(f"  validate(): ✗ {e}")
        
        config_dict = config.to_dict()
        print(f"  to_dict() keys: {len(config_dict)} parameters")
        print(f"  Model: {config_dict['sam3_model_variant']}")
        print(f"  Device: {config_dict['sam3_device']}")
        print(f"  Severity thresholds: {len(config_dict['severity_thresholds'])} levels")
        
        # Test invalid config
        print("\n  Testing invalid configuration...")
        invalid_config = SegmentationConfig(
            sam3_model_variant="invalid_variant"
        )
        
        try:
            invalid_config.validate()
            print("    ✗ Should have raised ValidationError")
        except ValidationError as e:
            print(f"    ✓ Caught ValidationError: {e}")
        
        # ========================================================================
        # Test Custom Exceptions
        # ========================================================================
        print("\n6. Testing Custom Exceptions...")
        print("-" * 80)
        
        exceptions = [
            SegmentationError("Base error"),
            ModelLoadError("Model load failed"),
            InferenceError("Inference failed"),
            ValidationError("Validation failed"),
            ExportError("Export failed")
        ]
        
        for exc in exceptions:
            print(f"  {exc.__class__.__name__}: {exc}")
        
        print("\n" + "=" * 80)
        print("✓ All segmentation data model tests successful!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
