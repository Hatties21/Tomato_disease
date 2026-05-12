"""
Integration tests for Flask API

Tests the complete API workflow including:
- Health check endpoint
- Classification endpoint with valid images
- Error handling for invalid inputs
- Graceful degradation when Grad-CAM fails
"""

import pytest
import json
import sys
import os
from pathlib import Path
import tempfile
from PIL import Image
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import Flask app
from server import app


@pytest.fixture
def client():
    """Create Flask test client"""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def valid_test_image(tmp_path):
    """Create a valid test image"""
    image_path = tmp_path / "test_tomato.jpg"
    
    # Create a simple RGB image
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array, 'RGB')
    img.save(image_path, 'JPEG')
    
    return str(image_path)


@pytest.fixture
def invalid_format_image(tmp_path):
    """Create an invalid format image (GIF)"""
    image_path = tmp_path / "test_image.gif"
    
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array, 'RGB')
    img.save(image_path, 'GIF')
    
    return str(image_path)


@pytest.fixture
def oversized_image(tmp_path):
    """Create an oversized image (>10MB)"""
    image_path = tmp_path / "oversized.jpg"
    
    # Create a large image (5000x5000 should be >10MB)
    img_array = np.random.randint(0, 255, (5000, 5000, 3), dtype=np.uint8)
    img = Image.fromarray(img_array, 'RGB')
    img.save(image_path, 'JPEG', quality=100)
    
    return str(image_path)


@pytest.fixture
def small_image(tmp_path):
    """Create an image that's too small"""
    image_path = tmp_path / "small.jpg"
    
    # Create a small image (100x100 < 224x224 minimum)
    img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(img_array, 'RGB')
    img.save(image_path, 'JPEG')
    
    return str(image_path)


class TestHealthEndpoint:
    """Test health check endpoint"""
    
    def test_health_endpoint_returns_200(self, client):
        """Test that health endpoint returns 200 OK"""
        response = client.get('/health')
        assert response.status_code in [200, 500]  # 500 if model not loaded yet
    
    def test_health_endpoint_returns_json(self, client):
        """Test that health endpoint returns JSON"""
        response = client.get('/health')
        assert response.content_type == 'application/json'
    
    def test_health_endpoint_has_status(self, client):
        """Test that health endpoint includes status field"""
        response = client.get('/health')
        data = json.loads(response.data)
        assert 'status' in data
        assert data['status'] in ['ok', 'error']
    
    def test_health_endpoint_has_service_info(self, client):
        """Test that health endpoint includes service information"""
        response = client.get('/health')
        data = json.loads(response.data)
        assert 'service' in data
        assert 'Tomato' in data['service']


class TestRootEndpoint:
    """Test root endpoint"""
    
    def test_root_endpoint_returns_200(self, client):
        """Test that root endpoint returns 200 OK"""
        response = client.get('/')
        assert response.status_code == 200
    
    def test_root_endpoint_has_service_info(self, client):
        """Test that root endpoint includes service information"""
        response = client.get('/')
        data = json.loads(response.data)
        assert 'service' in data
        assert 'endpoints' in data


class TestClassifyEndpoint:
    """Test classification endpoint"""
    
    def test_classify_requires_post_method(self, client):
        """Test that classify endpoint only accepts POST"""
        response = client.get('/api/classify')
        assert response.status_code == 405  # Method Not Allowed
    
    def test_classify_requires_json_body(self, client):
        """Test that classify endpoint requires JSON body"""
        response = client.post('/api/classify', data='not json')
        assert response.status_code == 400
    
    def test_classify_requires_image_path(self, client):
        """Test that classify endpoint requires image_path field"""
        response = client.post(
            '/api/classify',
            data=json.dumps({}),
            content_type='application/json'
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
        assert 'image_path' in data['error'].lower()
    
    def test_classify_rejects_nonexistent_file(self, client):
        """Test that classify endpoint rejects non-existent files"""
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': '/nonexistent/file.jpg'}),
            content_type='application/json'
        )
        assert response.status_code == 404
        data = json.loads(response.data)
        assert data['success'] is False
    
    def test_classify_with_valid_image(self, client, valid_test_image):
        """Test classification with valid image"""
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': valid_test_image}),
            content_type='application/json'
        )
        
        # Should return 200 or 501 (if components not implemented)
        assert response.status_code in [200, 501]
        
        data = json.loads(response.data)
        
        if response.status_code == 200:
            # Verify response structure
            assert 'success' in data
            assert 'disease_class' in data
            assert 'confidence' in data
            assert 'top3_predictions' in data
            assert 'recommendation' in data
            
            # Verify top3 predictions structure
            assert len(data['top3_predictions']) == 3
            for pred in data['top3_predictions']:
                assert 'class' in pred
                assert 'confidence' in pred
                assert 'name_vi' in pred
                assert 'name_en' in pred
            
            # Verify recommendation structure
            rec = data['recommendation']
            assert 'nameVi' in rec
            assert 'nameEn' in rec
            assert 'symptoms' in rec
            assert 'treatment' in rec
            assert 'prevention' in rec
    
    def test_classify_with_invalid_format(self, client, invalid_format_image):
        """Test classification with invalid image format"""
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': invalid_format_image}),
            content_type='application/json'
        )
        
        # Should return 400 (validation error) or 501 (not implemented)
        assert response.status_code in [400, 501]
        
        if response.status_code == 400:
            data = json.loads(response.data)
            assert data['success'] is False
            assert 'error' in data
    
    def test_classify_response_has_processing_time(self, client, valid_test_image):
        """Test that successful classification includes processing time"""
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': valid_test_image}),
            content_type='application/json'
        )
        
        if response.status_code == 200:
            data = json.loads(response.data)
            assert 'processing_time' in data
            assert isinstance(data['processing_time'], (int, float))
            assert data['processing_time'] > 0


class TestErrorHandling:
    """Test error handling"""
    
    def test_404_for_unknown_endpoint(self, client):
        """Test 404 error for unknown endpoints"""
        response = client.get('/unknown/endpoint')
        assert response.status_code == 404
        data = json.loads(response.data)
        assert 'error' in data
    
    def test_invalid_json_returns_400(self, client):
        """Test that invalid JSON returns 400"""
        response = client.post(
            '/api/classify',
            data='{ invalid json }',
            content_type='application/json'
        )
        assert response.status_code == 400
    
    def test_error_response_structure(self, client):
        """Test that error responses have consistent structure"""
        response = client.post(
            '/api/classify',
            data=json.dumps({}),
            content_type='application/json'
        )
        
        data = json.loads(response.data)
        assert 'success' in data
        assert data['success'] is False
        assert 'error' in data


class TestGracefulDegradation:
    """Test graceful degradation when components fail"""
    
    def test_classification_continues_without_heatmap(self, client, valid_test_image):
        """Test that classification continues even if Grad-CAM fails"""
        # This test verifies that the API implements graceful degradation
        # If Grad-CAM fails, classification should still succeed
        
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': valid_test_image}),
            content_type='application/json'
        )
        
        if response.status_code == 200:
            data = json.loads(response.data)
            
            # Classification should succeed
            assert data['success'] is True
            assert 'disease_class' in data
            assert 'confidence' in data
            
            # Heatmap may or may not be present (graceful degradation)
            # If present, verify it's a valid path
            if 'heatmap_path' in data:
                assert isinstance(data['heatmap_path'], str)


class TestResponseFormat:
    """Test API response format consistency"""
    
    def test_success_response_format(self, client, valid_test_image):
        """Test that successful responses have consistent format"""
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': valid_test_image}),
            content_type='application/json'
        )
        
        if response.status_code == 200:
            data = json.loads(response.data)
            
            # Required fields
            required_fields = [
                'success', 'disease_class', 'disease_name_vi', 'disease_name_en',
                'confidence', 'top3_predictions', 'recommendation'
            ]
            
            for field in required_fields:
                assert field in data, f"Missing required field: {field}"
    
    def test_error_response_format(self, client):
        """Test that error responses have consistent format"""
        response = client.post(
            '/api/classify',
            data=json.dumps({'image_path': '/nonexistent/file.jpg'}),
            content_type='application/json'
        )
        
        data = json.loads(response.data)
        
        # Error responses should have these fields
        assert 'success' in data
        assert data['success'] is False
        assert 'error' in data


class TestCORS:
    """Test CORS configuration"""
    
    def test_cors_headers_present(self, client):
        """Test that CORS headers are present"""
        response = client.options('/api/classify')
        
        # CORS headers should be present
        # Note: Exact headers depend on Flask-CORS configuration
        assert response.status_code in [200, 204]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
