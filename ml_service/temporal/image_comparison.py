"""
Serial Image Comparison Engine

This module implements algorithms for comparing serial chest X-rays to detect
changes in disease status over time.
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
from ml_service.logger import logging
from ml_service.exceptions import TemporalAnalysisException
import sys


@dataclass
class ImageComparisonResult:
    """Result of comparing two serial images"""
    change_status: str  # 'improved', 'stable', 'worsened'
    change_score: float  # 0-1, magnitude of change
    new_findings: List[str]  # Diseases present in current but not previous
    resolved_findings: List[str]  # Diseases present in previous but not current
    pixel_difference_map: Optional[np.ndarray]  # Difference heatmap
    registration_quality: float  # 0-1, quality of image alignment
    comparison_confidence: float  # 0-1, confidence in comparison
    detailed_changes: Dict[str, Dict]  # Per-disease change details
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'change_status': self.change_status,
            'change_score': self.change_score,
            'new_findings': self.new_findings,
            'resolved_findings': self.resolved_findings,
            'registration_quality': self.registration_quality,
            'comparison_confidence': self.comparison_confidence,
            'detailed_changes': self.detailed_changes,
            'has_difference_map': self.pixel_difference_map is not None
        }


class SerialImageComparator:
    """
    Compare serial chest X-rays to detect disease progression or resolution
    
    This class implements:
    1. Image registration for alignment
    2. Pixel-wise difference calculation
    3. Disease-specific change detection
    4. Classification of changes (improved/stable/worsened)
    """
    
    def __init__(self):
        """Initialize the serial image comparator"""
        self.logger = logging
        
        # Thresholds for change detection
        self.STABLE_THRESHOLD = 0.15  # Changes < 15% considered stable
        self.SIGNIFICANT_CHANGE_THRESHOLD = 0.30  # Changes > 30% significant
        
        # Registration parameters
        self.MAX_ITERATIONS = 5000
        self.TERMINATION_EPS = 1e-10
        
    def compare_serial_images(
        self,
        previous_image: np.ndarray,
        current_image: np.ndarray,
        previous_predictions: Dict[str, float],
        current_predictions: Dict[str, float],
        previous_date: datetime,
        current_date: datetime
    ) -> ImageComparisonResult:
        """
        Compare two serial chest X-rays
        
        Args:
            previous_image: Previous X-ray image (H x W x C)
            current_image: Current X-ray image (H x W x C)
            previous_predictions: Disease probabilities from previous study
            current_predictions: Disease probabilities from current study
            previous_date: Date of previous study
            current_date: Date of current study
            
        Returns:
            ImageComparisonResult with detailed comparison
        """
        try:
            # Validate inputs
            if previous_image.shape != current_image.shape:
                self.logger.info("Images have different shapes, resizing to match")
                current_image = cv2.resize(
                    current_image,
                    (previous_image.shape[1], previous_image.shape[0])
                )
            
            # Register images for alignment
            aligned_current, registration_quality = self._register_images(
                previous_image, current_image
            )
            
            # Calculate pixel-wise differences
            difference_map = self._calculate_difference_map(
                previous_image, aligned_current
            )
            
            # Detect new and resolved findings
            new_findings = self._detect_new_findings(
                previous_predictions, current_predictions
            )
            resolved_findings = self._detect_resolved_findings(
                previous_predictions, current_predictions
            )
            
            # Calculate per-disease changes
            detailed_changes = self._calculate_detailed_changes(
                previous_predictions, current_predictions
            )
            
            # Determine overall change status
            change_status, change_score = self._classify_change(
                previous_predictions,
                current_predictions,
                new_findings,
                resolved_findings,
                detailed_changes
            )
            
            # Calculate comparison confidence
            comparison_confidence = self._calculate_comparison_confidence(
                registration_quality,
                previous_predictions,
                current_predictions
            )
            
            result = ImageComparisonResult(
                change_status=change_status,
                change_score=change_score,
                new_findings=new_findings,
                resolved_findings=resolved_findings,
                pixel_difference_map=difference_map,
                registration_quality=registration_quality,
                comparison_confidence=comparison_confidence,
                detailed_changes=detailed_changes
            )
            
            self.logger.info(
                f"Serial comparison complete: {change_status} "
                f"(score: {change_score:.3f}, confidence: {comparison_confidence:.3f})"
            )
            
            return result
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def _register_images(
        self,
        reference: np.ndarray,
        moving: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Register (align) two images using Enhanced Correlation Coefficient (ECC)
        
        Args:
            reference: Reference image
            moving: Image to be aligned
            
        Returns:
            Tuple of (aligned_image, registration_quality)
        """
        try:
            # Convert to grayscale if needed
            if len(reference.shape) == 3:
                ref_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
            else:
                ref_gray = reference
                
            if len(moving.shape) == 3:
                mov_gray = cv2.cvtColor(moving, cv2.COLOR_RGB2GRAY)
            else:
                mov_gray = moving
            
            # Define motion model (affine transformation)
            warp_mode = cv2.MOTION_AFFINE
            warp_matrix = np.eye(2, 3, dtype=np.float32)
            
            # Define termination criteria
            criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                self.MAX_ITERATIONS,
                self.TERMINATION_EPS
            )
            
            # Run ECC algorithm
            try:
                cc, warp_matrix = cv2.findTransformECC(
                    ref_gray,
                    mov_gray,
                    warp_matrix,
                    warp_mode,
                    criteria
                )
                registration_quality = float(cc)
            except cv2.error:
                # If ECC fails, use identity transform
                self.logger.warning("ECC registration failed, using identity transform")
                registration_quality = 0.5
            
            # Apply transformation
            aligned = cv2.warpAffine(
                moving,
                warp_matrix,
                (reference.shape[1], reference.shape[0]),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
            )
            
            return aligned, registration_quality
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def _calculate_difference_map(
        self,
        image1: np.ndarray,
        image2: np.ndarray
    ) -> np.ndarray:
        """
        Calculate pixel-wise difference between two images
        
        Args:
            image1: First image
            image2: Second image
            
        Returns:
            Difference map (normalized to [0, 1])
        """
        try:
            # Convert to grayscale if needed
            if len(image1.shape) == 3:
                img1_gray = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
            else:
                img1_gray = image1
                
            if len(image2.shape) == 3:
                img2_gray = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)
            else:
                img2_gray = image2
            
            # Normalize images
            img1_norm = img1_gray.astype(np.float32) / 255.0
            img2_norm = img2_gray.astype(np.float32) / 255.0
            
            # Calculate absolute difference
            diff = np.abs(img1_norm - img2_norm)
            
            # Apply Gaussian blur to reduce noise
            diff_blurred = cv2.GaussianBlur(diff, (5, 5), 0)
            
            return diff_blurred
            
        except Exception as e:
            raise TemporalAnalysisException(e, sys)
    
    def _detect_new_findings(
        self,
        previous_predictions: Dict[str, float],
        current_predictions: Dict[str, float],
        threshold: float = 0.5
    ) -> List[str]:
        """
        Detect diseases present in current but not in previous study
        
        Args:
            previous_predictions: Previous disease probabilities
            current_predictions: Current disease probabilities
            threshold: Probability threshold for considering disease present
            
        Returns:
            List of newly detected diseases
        """
        new_findings = []
        
        for disease, current_prob in current_predictions.items():
            previous_prob = previous_predictions.get(disease, 0.0)
            
            # Disease is new if:
            # 1. Current probability > threshold
            # 2. Previous probability < threshold
            # 3. Significant increase in probability
            if (current_prob > threshold and
                previous_prob < threshold and
                (current_prob - previous_prob) > 0.3):
                new_findings.append(disease)
        
        return new_findings
    
    def _detect_resolved_findings(
        self,
        previous_predictions: Dict[str, float],
        current_predictions: Dict[str, float],
        threshold: float = 0.5
    ) -> List[str]:
        """
        Detect diseases present in previous but not in current study
        
        Args:
            previous_predictions: Previous disease probabilities
            current_predictions: Current disease probabilities
            threshold: Probability threshold for considering disease present
            
        Returns:
            List of resolved diseases
        """
        resolved_findings = []
        
        for disease, previous_prob in previous_predictions.items():
            current_prob = current_predictions.get(disease, 0.0)
            
            # Disease is resolved if:
            # 1. Previous probability > threshold
            # 2. Current probability < threshold
            # 3. Significant decrease in probability
            if (previous_prob > threshold and
                current_prob < threshold and
                (previous_prob - current_prob) > 0.3):
                resolved_findings.append(disease)
        
        return resolved_findings
    
    def _calculate_detailed_changes(
        self,
        previous_predictions: Dict[str, float],
        current_predictions: Dict[str, float]
    ) -> Dict[str, Dict]:
        """
        Calculate detailed changes for each disease
        
        Args:
            previous_predictions: Previous disease probabilities
            current_predictions: Current disease probabilities
            
        Returns:
            Dictionary mapping disease to change details
        """
        detailed_changes = {}
        
        all_diseases = set(previous_predictions.keys()) | set(current_predictions.keys())
        
        for disease in all_diseases:
            prev_prob = previous_predictions.get(disease, 0.0)
            curr_prob = current_predictions.get(disease, 0.0)
            
            change = curr_prob - prev_prob
            percent_change = (change / max(prev_prob, 0.01)) * 100
            
            # Classify change
            if abs(change) < self.STABLE_THRESHOLD:
                status = 'stable'
            elif change > 0:
                status = 'worsened' if change > self.SIGNIFICANT_CHANGE_THRESHOLD else 'slightly_worsened'
            else:
                status = 'improved' if abs(change) > self.SIGNIFICANT_CHANGE_THRESHOLD else 'slightly_improved'
            
            detailed_changes[disease] = {
                'previous_probability': round(prev_prob, 3),
                'current_probability': round(curr_prob, 3),
                'absolute_change': round(change, 3),
                'percent_change': round(percent_change, 1),
                'status': status
            }
        
        return detailed_changes
    
    def _classify_change(
        self,
        previous_predictions: Dict[str, float],
        current_predictions: Dict[str, float],
        new_findings: List[str],
        resolved_findings: List[str],
        detailed_changes: Dict[str, Dict]
    ) -> Tuple[str, float]:
        """
        Classify overall change status
        
        Args:
            previous_predictions: Previous disease probabilities
            current_predictions: Current disease probabilities
            new_findings: List of new diseases
            resolved_findings: List of resolved diseases
            detailed_changes: Per-disease change details
            
        Returns:
            Tuple of (change_status, change_score)
        """
        # Calculate weighted change score
        total_change = 0.0
        num_diseases = 0
        
        for disease, changes in detailed_changes.items():
            # Weight by maximum probability (more important diseases)
            weight = max(
                previous_predictions.get(disease, 0.0),
                current_predictions.get(disease, 0.0)
            )
            total_change += changes['absolute_change'] * weight
            num_diseases += 1
        
        # Normalize change score
        if num_diseases > 0:
            change_score = abs(total_change / num_diseases)
        else:
            change_score = 0.0
        
        # Determine status
        if len(new_findings) > 0:
            # New diseases appeared - worsened
            status = 'worsened'
        elif len(resolved_findings) > 0:
            # Diseases resolved - improved
            status = 'improved'
        elif change_score < self.STABLE_THRESHOLD:
            # Minimal changes - stable
            status = 'stable'
        elif total_change > 0:
            # Overall increase in disease burden - worsened
            status = 'worsened'
        else:
            # Overall decrease in disease burden - improved
            status = 'improved'
        
        return status, change_score
    
    def _calculate_comparison_confidence(
        self,
        registration_quality: float,
        previous_predictions: Dict[str, float],
        current_predictions: Dict[str, float]
    ) -> float:
        """
        Calculate confidence in the comparison
        
        Args:
            registration_quality: Quality of image alignment (0-1)
            previous_predictions: Previous disease probabilities
            current_predictions: Current disease probabilities
            
        Returns:
            Confidence score (0-1)
        """
        # Factor 1: Registration quality (40% weight)
        reg_score = registration_quality * 0.4
        
        # Factor 2: Prediction confidence (30% weight each)
        prev_confidence = np.mean([
            max(p, 1-p) for p in previous_predictions.values()
        ]) if previous_predictions else 0.5
        
        curr_confidence = np.mean([
            max(p, 1-p) for p in current_predictions.values()
        ]) if current_predictions else 0.5
        
        pred_score = (prev_confidence * 0.3 + curr_confidence * 0.3)
        
        # Total confidence
        confidence = reg_score + pred_score
        
        return min(confidence, 1.0)
