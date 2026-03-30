"""
Export utilities for X-ray lung detection results.

This module provides functionality for exporting detection results in various formats:
- PNG: Annotated images with bounding boxes and heatmaps
- PDF: Comprehensive reports with findings and visualizations
- HL7 FHIR: Structured clinical data format for EHR integration

Requirements: 20.1, 20.2, 20.3, 20.4, 20.5
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

# PDF generation
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


@dataclass
class Detection:
    """Detection result with bounding box and confidence."""
    disease_name: str
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    confidence: float
    class_id: int


class ExportUtils:
    """Utility class for exporting detection results in various formats."""
    
    # Color palette for bounding boxes (BGR format for OpenCV)
    COLORS = [
        (255, 0, 0),      # Red
        (0, 255, 0),      # Green
        (0, 0, 255),      # Blue
        (255, 255, 0),    # Cyan
        (255, 0, 255),    # Magenta
        (0, 255, 255),    # Yellow
        (128, 0, 0),      # Dark Red
        (0, 128, 0),      # Dark Green
        (0, 0, 128),      # Dark Blue
        (128, 128, 0),    # Olive
    ]
    
    # Triage level colors
    TRIAGE_COLORS = {
        'critical': (0, 0, 255),    # Red
        'urgent': (0, 255, 255),    # Yellow
        'routine': (0, 255, 0),     # Green
        'normal': (255, 255, 255),  # White
    }
    
    def __init__(self, output_dir: str = "backend/uploads/exports"):
        """
        Initialize export utilities.
        
        Args:
            output_dir: Directory to save exported files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def generate_unique_filename(self, 
                                 image_id: str,
                                 patient_id: Optional[str],
                                 extension: str) -> str:
        """
        Generate unique filename with timestamp and patient ID.
        
        Args:
            image_id: Image identifier
            patient_id: Patient identifier (optional)
            extension: File extension (e.g., 'png', 'pdf')
            
        Returns:
            Unique filename string
            
        Validates: Requirements 20.5
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        if patient_id:
            filename = f"{patient_id}_{image_id}_{timestamp}.{extension}"
        else:
            filename = f"{image_id}_{timestamp}.{extension}"
            
        return filename
    
    def export_annotated_png(self,
                            image_path: str,
                            detections: List[Detection],
                            triage_level: str,
                            output_filename: Optional[str] = None,
                            heatmap_overlay: Optional[np.ndarray] = None) -> str:
        """
        Export annotated image with bounding boxes as PNG.
        
        Args:
            image_path: Path to original image
            detections: List of detection results
            triage_level: Triage classification level
            output_filename: Optional custom filename
            heatmap_overlay: Optional heatmap to overlay (H, W, 3) RGB array
            
        Returns:
            Path to saved PNG file
            
        Validates: Requirements 20.1
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert to RGB for consistent color handling
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap if provided
        if heatmap_overlay is not None:
            # Ensure heatmap is same size as image
            if heatmap_overlay.shape[:2] != image.shape[:2]:
                heatmap_overlay = cv2.resize(heatmap_overlay, 
                                            (image.shape[1], image.shape[0]))
            
            # Blend with alpha=0.4
            image = cv2.addWeighted(image, 0.6, heatmap_overlay, 0.4, 0)
        
        # Draw bounding boxes
        for idx, detection in enumerate(detections):
            color = self.COLORS[idx % len(self.COLORS)]
            x_min, y_min, x_max, y_max = detection.bbox
            
            # Draw rectangle
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Draw label with confidence
            label = f"{detection.disease_name}: {detection.confidence:.2f}"
            
            # Calculate text size for background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )
            
            # Draw background rectangle for text
            cv2.rectangle(image,
                         (x_min, y_min - text_height - 10),
                         (x_min + text_width, y_min),
                         color, -1)
            
            # Draw text
            cv2.putText(image, label,
                       (x_min, y_min - 5),
                       font, font_scale, (255, 255, 255), thickness)
        
        # Draw triage level indicator in top-left corner
        triage_color = self.TRIAGE_COLORS.get(triage_level.lower(), (255, 255, 255))
        triage_text = f"Triage: {triage_level.upper()}"
        
        # Draw triage background
        cv2.rectangle(image, (10, 10), (250, 50), triage_color, -1)
        cv2.putText(image, triage_text, (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Generate filename if not provided
        if output_filename is None:
            image_id = os.path.splitext(os.path.basename(image_path))[0]
            output_filename = self.generate_unique_filename(
                image_id, None, 'png'
            )
        
        # Save image
        output_path = os.path.join(self.output_dir, output_filename)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, image_bgr)
        
        return output_path

    def export_pdf_report(self,
                         image_path: str,
                         annotated_image_path: str,
                         detections: List[Detection],
                         triage_level: str,
                         patient_metadata: Optional[Dict] = None,
                         heatmap_paths: Optional[Dict[str, str]] = None,
                         output_filename: Optional[str] = None) -> str:
        """
        Export comprehensive PDF report with findings.
        
        Args:
            image_path: Path to original image
            annotated_image_path: Path to annotated image with bounding boxes
            detections: List of detection results
            triage_level: Triage classification level
            patient_metadata: Optional patient information
            heatmap_paths: Optional dictionary of disease -> heatmap path
            output_filename: Optional custom filename
            
        Returns:
            Path to saved PDF file
            
        Validates: Requirements 20.2, 20.3
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError(
                "reportlab is required for PDF export. "
                "Install with: pip install reportlab"
            )
        
        # Generate filename if not provided
        if output_filename is None:
            image_id = os.path.splitext(os.path.basename(image_path))[0]
            patient_id = patient_metadata.get('patient_id') if patient_metadata else None
            output_filename = self.generate_unique_filename(
                image_id, patient_id, 'pdf'
            )
        
        output_path = os.path.join(self.output_dir, output_filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1a1a1a'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        story.append(Paragraph("X-Ray Lung Detection Report", title_style))
        story.append(Spacer(1, 0.2 * inch))
        
        # Patient metadata section
        if patient_metadata:
            story.append(Paragraph("Patient Information", styles['Heading2']))
            
            patient_data = [
                ['Patient ID:', patient_metadata.get('patient_id', 'N/A')],
                ['Age:', str(patient_metadata.get('patient_age', 'N/A'))],
                ['Gender:', patient_metadata.get('patient_gender', 'N/A')],
                ['View Position:', patient_metadata.get('view_position', 'N/A')],
                ['Scan Date:', patient_metadata.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))],
            ]
            
            patient_table = Table(patient_data, colWidths=[2*inch, 4*inch])
            patient_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(patient_table)
            story.append(Spacer(1, 0.3 * inch))
        
        # Triage section
        story.append(Paragraph("Triage Classification", styles['Heading2']))
        
        triage_color_map = {
            'critical': colors.red,
            'urgent': colors.yellow,
            'routine': colors.green,
            'normal': colors.white,
        }
        triage_color = triage_color_map.get(triage_level.lower(), colors.white)
        
        triage_data = [['Triage Level:', triage_level.upper()]]
        triage_table = Table(triage_data, colWidths=[2*inch, 4*inch])
        triage_table.setStyle(TableStyle([
            ('BACKGROUND', (1, 0), (1, 0), triage_color),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(triage_table)
        story.append(Spacer(1, 0.3 * inch))
        
        # Findings section
        story.append(Paragraph("Detected Findings", styles['Heading2']))
        
        if detections:
            findings_data = [['Disease', 'Confidence', 'Location (x, y, w, h)']]
            
            for detection in detections:
                x_min, y_min, x_max, y_max = detection.bbox
                width = x_max - x_min
                height = y_max - y_min
                
                findings_data.append([
                    detection.disease_name,
                    f"{detection.confidence:.2%}",
                    f"({x_min}, {y_min}, {width}, {height})"
                ])
            
            findings_table = Table(findings_data, colWidths=[2.5*inch, 1.5*inch, 2*inch])
            findings_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
            ]))
            story.append(findings_table)
        else:
            story.append(Paragraph("No abnormalities detected.", styles['Normal']))
        
        story.append(Spacer(1, 0.3 * inch))
        
        # Annotated image
        story.append(Paragraph("Annotated X-Ray Image", styles['Heading2']))
        
        if os.path.exists(annotated_image_path):
            # Resize image to fit page
            img = RLImage(annotated_image_path, width=5*inch, height=5*inch)
            story.append(img)
        
        story.append(Spacer(1, 0.3 * inch))
        
        # Heatmaps section
        if heatmap_paths:
            story.append(Paragraph("Explainability Heatmaps", styles['Heading2']))
            
            for disease, heatmap_path in heatmap_paths.items():
                if os.path.exists(heatmap_path):
                    story.append(Paragraph(f"{disease}:", styles['Heading3']))
                    img = RLImage(heatmap_path, width=3*inch, height=3*inch)
                    story.append(img)
                    story.append(Spacer(1, 0.2 * inch))
        
        # Footer
        story.append(Spacer(1, 0.5 * inch))
        footer_text = (
            "This report was generated by an AI-powered lung detection system. "
            "All findings should be reviewed and validated by a qualified radiologist. "
            "This system is intended for clinical decision support only."
        )
        story.append(Paragraph(footer_text, styles['Italic']))
        
        # Build PDF
        doc.build(story)
        
        return output_path
    
    def export_fhir_format(self,
                          image_id: str,
                          detections: List[Detection],
                          triage_level: str,
                          patient_metadata: Optional[Dict] = None,
                          output_filename: Optional[str] = None) -> str:
        """
        Export findings in HL7 FHIR format for EHR integration.
        
        Args:
            image_id: Image identifier
            detections: List of detection results
            triage_level: Triage classification level
            patient_metadata: Optional patient information
            output_filename: Optional custom filename
            
        Returns:
            Path to saved FHIR JSON file
            
        Validates: Requirements 20.4
        """
        # Generate filename if not provided
        if output_filename is None:
            patient_id = patient_metadata.get('patient_id') if patient_metadata else None
            output_filename = self.generate_unique_filename(
                image_id, patient_id, 'json'
            )
        
        output_path = os.path.join(self.output_dir, output_filename)
        
        # Create FHIR DiagnosticReport resource
        fhir_report = {
            "resourceType": "DiagnosticReport",
            "id": image_id,
            "status": "final",
            "category": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                    "code": "RAD",
                    "display": "Radiology"
                }]
            }],
            "code": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": "36643-5",
                    "display": "Chest X-ray"
                }],
                "text": "Chest X-ray AI Analysis"
            },
            "effectiveDateTime": datetime.now().isoformat(),
            "issued": datetime.now().isoformat(),
        }
        
        # Add patient reference if available
        if patient_metadata and patient_metadata.get('patient_id'):
            fhir_report["subject"] = {
                "reference": f"Patient/{patient_metadata['patient_id']}",
                "display": patient_metadata.get('patient_name', 'Unknown')
            }
        
        # Add triage priority
        priority_map = {
            'critical': 'stat',
            'urgent': 'urgent',
            'routine': 'routine',
            'normal': 'routine'
        }
        fhir_report["priority"] = priority_map.get(triage_level.lower(), 'routine')
        
        # Add conclusion
        if detections:
            conclusion_parts = []
            for detection in detections:
                conclusion_parts.append(
                    f"{detection.disease_name} detected with {detection.confidence:.1%} confidence"
                )
            fhir_report["conclusion"] = "; ".join(conclusion_parts)
        else:
            fhir_report["conclusion"] = "No abnormalities detected"
        
        # Add coded diagnoses
        fhir_report["conclusionCode"] = []
        
        # SNOMED CT codes for common lung diseases
        snomed_codes = {
            "Pneumothorax": "36118008",
            "Pleural Effusion": "60046008",
            "Pneumonia": "233604007",
            "Tuberculosis": "56717001",
            "Atelectasis": "46621007",
            "Cardiomegaly": "8186001",
            "Mass": "300848003",
            "Nodule": "27925004",
            "Infiltration": "17919002",
            "Consolidation": "75033006",
            "Edema": "19242006",
            "Emphysema": "87433001",
            "Fibrosis": "51615001",
            "Pleural Thickening": "60046008",
        }
        
        for detection in detections:
            if detection.disease_name in snomed_codes:
                fhir_report["conclusionCode"].append({
                    "coding": [{
                        "system": "http://snomed.info/sct",
                        "code": snomed_codes[detection.disease_name],
                        "display": detection.disease_name
                    }],
                    "text": f"{detection.disease_name} (confidence: {detection.confidence:.2%})"
                })
        
        # Add observations for each detection
        fhir_report["result"] = []
        
        for idx, detection in enumerate(detections):
            observation = {
                "reference": f"Observation/{image_id}-{idx}",
                "display": f"{detection.disease_name} detection"
            }
            fhir_report["result"].append(observation)
        
        # Add imaging study reference
        fhir_report["imagingStudy"] = [{
            "reference": f"ImagingStudy/{image_id}",
            "display": "Chest X-ray study"
        }]
        
        # Add metadata
        fhir_report["meta"] = {
            "versionId": "1",
            "lastUpdated": datetime.now().isoformat(),
            "source": "AI Lung Detection System",
            "profile": ["http://hl7.org/fhir/StructureDefinition/DiagnosticReport"]
        }
        
        # Save FHIR JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(fhir_report, f, indent=2, ensure_ascii=False)
        
        return output_path


def create_export_utils(output_dir: str = "backend/uploads/exports") -> ExportUtils:
    """
    Factory function to create ExportUtils instance.
    
    Args:
        output_dir: Directory to save exported files
        
    Returns:
        ExportUtils instance
    """
    return ExportUtils(output_dir=output_dir)
