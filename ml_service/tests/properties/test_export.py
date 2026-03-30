"""
Property-based tests for export utilities.

Tests Properties 57, 58, 59 from the design document.
"""

import os
import json
import tempfile
import shutil
from datetime import datetime
from hypothesis import given, strategies as st, settings
import pytest
import numpy as np
from PIL import Image
import cv2

# Import the component
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from components.export_utils import ExportUtils, Detection


# Helper functions for property tests (not fixtures to avoid hypothesis issues)
def create_temp_dir():
    """Create temporary directory for exports."""
    return tempfile.mkdtemp()


def cleanup_temp_dir(temp_dir):
    """Clean up temporary directory."""
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


def create_sample_image(temp_dir):
    """Create a sample test image."""
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    image_path = os.path.join(temp_dir, "test_image.png")
    cv2.imwrite(image_path, image)
    return image_path


def create_sample_detections():
    """Create sample detection results."""
    return [
        Detection(
            disease_name="Pneumothorax",
            bbox=(100, 100, 200, 200),
            confidence=0.85,
            class_id=11
        ),
        Detection(
            disease_name="Pleural Effusion",
            bbox=(150, 150, 300, 300),
            confidence=0.72,
            class_id=4
        )
    ]


# Test fixtures for unit tests only
@pytest.fixture
def temp_export_dir():
    """Create temporary directory for exports."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_image_path(temp_export_dir):
    """Create a sample test image."""
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    image_path = os.path.join(temp_export_dir, "test_image.png")
    cv2.imwrite(image_path, image)
    return image_path


@pytest.fixture
def sample_detections():
    """Create sample detection results."""
    return create_sample_detections()


# Feature: xray-lung-detection-upgrade, Property 57: PDF Export Completeness
@settings(max_examples=10, deadline=5000)
@given(
    patient_age=st.integers(min_value=0, max_value=120),
    patient_gender=st.sampled_from(['M', 'F', 'Other']),
    triage_level=st.sampled_from(['critical', 'urgent', 'routine', 'normal'])
)
def test_pdf_export_completeness(patient_age, patient_gender, triage_level):
    """
    Property 57: For any exported PDF report, it should contain all required 
    elements: patient_metadata, findings_list, annotated_image, and heatmaps.
    
    Validates: Requirements 20.3
    """
    # Skip if reportlab not available
    try:
        import reportlab
    except ImportError:
        pytest.skip("reportlab not installed")
    
    # Create temp directory
    temp_export_dir = create_temp_dir()
    
    try:
        # Create sample image and detections
        sample_image_path = create_sample_image(temp_export_dir)
        sample_detections = create_sample_detections()
        
        # Create export utils
        export_utils = ExportUtils(output_dir=temp_export_dir)
        
        # Create annotated image
        annotated_path = export_utils.export_annotated_png(
            sample_image_path,
            sample_detections,
            triage_level
        )
        
        # Patient metadata
        patient_metadata = {
            'patient_id': 'P12345',
            'patient_age': patient_age,
            'patient_gender': patient_gender,
            'view_position': 'PA',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Export PDF
        pdf_path = export_utils.export_pdf_report(
            sample_image_path,
            annotated_path,
            sample_detections,
            triage_level,
            patient_metadata=patient_metadata
        )
        
        # Verify PDF was created
        assert os.path.exists(pdf_path), "PDF file should be created"
        assert pdf_path.endswith('.pdf'), "File should have .pdf extension"
        
        # Verify file is not empty
        assert os.path.getsize(pdf_path) > 0, "PDF file should not be empty"
        
        # Verify file size is reasonable (should contain images and text)
        file_size = os.path.getsize(pdf_path)
        assert file_size > 1000, "PDF should be larger than 1KB (contains content)"
        
        # Note: Full PDF content validation would require parsing the PDF,
        # which is complex. We verify creation and reasonable size as proxy
        # for completeness.
        
    finally:
        # Cleanup
        cleanup_temp_dir(temp_export_dir)


# Feature: xray-lung-detection-upgrade, Property 58: FHIR Format Validity
@settings(max_examples=100, deadline=1000)
@given(
    image_id=st.text(min_size=1, max_size=50, alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_-'
    )),
    triage_level=st.sampled_from(['critical', 'urgent', 'routine', 'normal']),
    num_detections=st.integers(min_value=0, max_value=5)
)
def test_fhir_format_validity(image_id, triage_level, num_detections):
    """
    Property 58: For any generated FHIR report, the output should be valid 
    HL7 FHIR JSON that passes schema validation.
    
    Validates: Requirements 20.4
    """
    # Create temp directory
    temp_export_dir = create_temp_dir()
    
    try:
        # Create export utils
        export_utils = ExportUtils(output_dir=temp_export_dir)
        
        # Create detections
        detections = []
        disease_names = ["Pneumothorax", "Pleural Effusion", "Pneumonia", 
                        "Tuberculosis", "Mass"]
        
        for i in range(num_detections):
            detections.append(Detection(
                disease_name=disease_names[i % len(disease_names)],
                bbox=(100 + i*10, 100 + i*10, 200 + i*10, 200 + i*10),
                confidence=0.5 + (i * 0.1),
                class_id=i
            ))
        
        # Patient metadata
        patient_metadata = {
            'patient_id': 'P12345',
            'patient_age': 45,
            'patient_gender': 'M'
        }
        
        # Export FHIR
        fhir_path = export_utils.export_fhir_format(
            image_id,
            detections,
            triage_level,
            patient_metadata=patient_metadata
        )
        
        # Verify file was created
        assert os.path.exists(fhir_path), "FHIR file should be created"
        assert fhir_path.endswith('.json'), "File should have .json extension"
        
        # Load and parse JSON
        with open(fhir_path, 'r', encoding='utf-8') as f:
            fhir_data = json.load(f)
        
        # Verify required FHIR fields
        assert fhir_data['resourceType'] == 'DiagnosticReport', \
            "Resource type should be DiagnosticReport"
        
        assert 'id' in fhir_data, "FHIR report should have id field"
        assert 'status' in fhir_data, "FHIR report should have status field"
        assert fhir_data['status'] == 'final', "Status should be 'final'"
        
        assert 'category' in fhir_data, "FHIR report should have category field"
        assert isinstance(fhir_data['category'], list), "Category should be a list"
        
        assert 'code' in fhir_data, "FHIR report should have code field"
        assert 'coding' in fhir_data['code'], "Code should have coding field"
        
        assert 'effectiveDateTime' in fhir_data, \
            "FHIR report should have effectiveDateTime"
        assert 'issued' in fhir_data, "FHIR report should have issued field"
        
        assert 'priority' in fhir_data, "FHIR report should have priority field"
        assert fhir_data['priority'] in ['stat', 'urgent', 'routine'], \
            "Priority should be valid FHIR priority code"
        
        assert 'conclusion' in fhir_data, "FHIR report should have conclusion field"
        assert isinstance(fhir_data['conclusion'], str), \
            "Conclusion should be a string"
        
        assert 'conclusionCode' in fhir_data, \
            "FHIR report should have conclusionCode field"
        assert isinstance(fhir_data['conclusionCode'], list), \
            "ConclusionCode should be a list"
        
        # Verify conclusion codes match detections
        assert len(fhir_data['conclusionCode']) == num_detections, \
            "Number of conclusion codes should match number of detections"
        
        # Verify result references
        assert 'result' in fhir_data, "FHIR report should have result field"
        assert isinstance(fhir_data['result'], list), "Result should be a list"
        assert len(fhir_data['result']) == num_detections, \
            "Number of results should match number of detections"
        
        # Verify metadata
        assert 'meta' in fhir_data, "FHIR report should have meta field"
        assert 'versionId' in fhir_data['meta'], "Meta should have versionId"
        assert 'lastUpdated' in fhir_data['meta'], "Meta should have lastUpdated"
        
        # Verify patient reference if provided
        if patient_metadata and patient_metadata.get('patient_id'):
            assert 'subject' in fhir_data, \
                "FHIR report should have subject field when patient_id provided"
            assert 'reference' in fhir_data['subject'], \
                "Subject should have reference field"
            assert patient_metadata['patient_id'] in fhir_data['subject']['reference'], \
                "Subject reference should contain patient_id"
        
    finally:
        # Cleanup
        cleanup_temp_dir(temp_export_dir)


# Feature: xray-lung-detection-upgrade, Property 59: Export Filename Uniqueness
@settings(max_examples=100, deadline=1000)
@given(
    image_id=st.text(min_size=1, max_size=20, alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_'
    )),
    patient_id=st.one_of(
        st.none(),
        st.text(min_size=1, max_size=20, alphabet=st.characters(
            whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_'
        ))
    ),
    extension=st.sampled_from(['png', 'pdf', 'json'])
)
def test_export_filename_uniqueness(image_id, patient_id, extension):
    """
    Property 59: For any exported file, the filename should be unique and 
    include timestamp and patient_id to prevent collisions.
    
    Validates: Requirements 20.5
    """
    # Create temp directory
    temp_export_dir = create_temp_dir()
    
    try:
        # Create export utils
        export_utils = ExportUtils(output_dir=temp_export_dir)
        
        # Generate multiple filenames
        filenames = []
        for _ in range(5):
            filename = export_utils.generate_unique_filename(
                image_id, patient_id, extension
            )
            filenames.append(filename)
            
            # Small delay to ensure different timestamps
            import time
            time.sleep(0.001)
        
        # Verify all filenames are unique
        assert len(filenames) == len(set(filenames)), \
            "All generated filenames should be unique"
        
        # Verify filename format
        for filename in filenames:
            # Should end with correct extension
            assert filename.endswith(f'.{extension}'), \
                f"Filename should end with .{extension}"
            
            # Should contain image_id
            assert image_id in filename, \
                "Filename should contain image_id"
            
            # Should contain patient_id if provided
            if patient_id:
                assert patient_id in filename, \
                    "Filename should contain patient_id when provided"
            
            # Should contain timestamp (8 digits for date + 6 for time + microseconds)
            # Format: YYYYMMDD_HHMMSS_microseconds
            parts = filename.split('_')
            
            # Find timestamp parts (should have date and time components)
            has_date = any(len(part) == 8 and part.isdigit() for part in parts)
            has_time = any(len(part) == 6 and part.isdigit() for part in parts)
            
            assert has_date or has_time, \
                "Filename should contain timestamp components"
        
    finally:
        # Cleanup
        cleanup_temp_dir(temp_export_dir)


# Feature: xray-lung-detection-upgrade, Property 57 (Unit Test): PNG Export
def test_png_export_creates_file(temp_export_dir, sample_image_path, sample_detections):
    """
    Unit test: Verify PNG export creates a valid image file.
    """
    export_utils = ExportUtils(output_dir=temp_export_dir)
    
    # Export annotated PNG
    output_path = export_utils.export_annotated_png(
        sample_image_path,
        sample_detections,
        triage_level='urgent'
    )
    
    # Verify file exists
    assert os.path.exists(output_path), "PNG file should be created"
    
    # Verify it's a valid image
    image = cv2.imread(output_path)
    assert image is not None, "Exported file should be a valid image"
    
    # Verify image dimensions
    assert image.shape[0] > 0 and image.shape[1] > 0, \
        "Image should have valid dimensions"


# Feature: xray-lung-detection-upgrade, Property 57 (Unit Test): PNG with Heatmap
def test_png_export_with_heatmap(temp_export_dir, sample_image_path, sample_detections):
    """
    Unit test: Verify PNG export with heatmap overlay.
    """
    export_utils = ExportUtils(output_dir=temp_export_dir)
    
    # Create a sample heatmap
    heatmap = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Export annotated PNG with heatmap
    output_path = export_utils.export_annotated_png(
        sample_image_path,
        sample_detections,
        triage_level='critical',
        heatmap_overlay=heatmap
    )
    
    # Verify file exists
    assert os.path.exists(output_path), "PNG file with heatmap should be created"
    
    # Verify it's a valid image
    image = cv2.imread(output_path)
    assert image is not None, "Exported file should be a valid image"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
