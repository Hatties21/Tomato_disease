/**
 * Medical Image Viewer Component
 * Displays chest X-rays with zoom/pan controls and Grad-CAM heatmap overlay
 * Uses Cornerstone.js for medical image rendering
 */

import React, { useEffect, useRef, useState } from 'react';
import * as cornerstone from 'cornerstone-core';
import * as cornerstoneWADOImageLoader from 'cornerstone-wado-image-loader';
import * as dicomParser from 'dicom-parser';
import './MedicalImageViewer.css';

// Initialize Cornerstone WADO Image Loader
cornerstoneWADOImageLoader.external.cornerstone = cornerstone;
cornerstoneWADOImageLoader.external.dicomParser = dicomParser;

const MedicalImageViewer = ({ 
  imageUrl, 
  heatmaps = {}, 
  showHeatmap = true,
  onImageLoad,
  className = ''
}) => {
  const imageRef = useRef(null);
  const [isLoaded, setIsLoaded] = useState(false);
  const [error, setError] = useState(null);
  const [selectedDisease, setSelectedDisease] = useState(null);
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  useEffect(() => {
    if (!imageRef.current || !imageUrl) return;

    const element = imageRef.current;
    
    // Enable the element for Cornerstone
    try {
      cornerstone.enable(element);
      
      // Load the image
      loadImage(imageUrl);
    } catch (err) {
      console.error('Error enabling Cornerstone:', err);
      setError('Failed to initialize image viewer');
    }

    return () => {
      try {
        cornerstone.disable(element);
      } catch (err) {
        console.error('Error disabling Cornerstone:', err);
      }
    };
  }, [imageUrl]);

  const loadImage = async (url) => {
    try {
      setIsLoaded(false);
      setError(null);

      // Determine if it's a DICOM file or regular image
      const isDicom = url.toLowerCase().endsWith('.dcm');
      
      let imageId;
      if (isDicom) {
        imageId = `wadouri:${url}`;
      } else {
        // For regular images (PNG, JPEG), use a simple loader
        imageId = url;
      }

      const image = await cornerstone.loadImage(imageId);
      cornerstone.displayImage(imageRef.current, image);
      
      setIsLoaded(true);
      if (onImageLoad) {
        onImageLoad(image);
      }
    } catch (err) {
      console.error('Error loading image:', err);
      setError('Failed to load image. Please check the file format.');
      
      // Fallback: Try loading as regular image
      loadRegularImage(url);
    }
  };

  const loadRegularImage = (url) => {
    const img = new Image();
    img.onload = () => {
      const canvas = imageRef.current;
      const ctx = canvas.getContext('2d');
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);
      setIsLoaded(true);
      setError(null);
    };
    img.onerror = () => {
      setError('Failed to load image');
    };
    img.src = url;
  };

  const handleZoomIn = () => {
    const newZoom = Math.min(zoom * 1.2, 5.0);
    setZoom(newZoom);
    applyViewport(newZoom, pan);
  };

  const handleZoomOut = () => {
    const newZoom = Math.max(zoom / 1.2, 0.5);
    setZoom(newZoom);
    applyViewport(newZoom, pan);
  };

  const handleReset = () => {
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
    applyViewport(1.0, { x: 0, y: 0 });
  };

  const applyViewport = (newZoom, newPan) => {
    try {
      const viewport = cornerstone.getViewport(imageRef.current);
      if (viewport) {
        viewport.scale = newZoom;
        viewport.translation = newPan;
        cornerstone.setViewport(imageRef.current, viewport);
      }
    } catch (err) {
      console.error('Error applying viewport:', err);
    }
  };

  const handleMouseDown = (e) => {
    setIsDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handleMouseMove = (e) => {
    if (!isDragging) return;
    
    const newPan = {
      x: e.clientX - dragStart.x,
      y: e.clientY - dragStart.y
    };
    setPan(newPan);
    applyViewport(zoom, newPan);
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  const handleHeatmapToggle = (disease) => {
    if (selectedDisease === disease) {
      setSelectedDisease(null);
    } else {
      setSelectedDisease(disease);
    }
  };

  const availableHeatmaps = Object.keys(heatmaps || {}).filter(
    disease => heatmaps[disease]
  );

  return (
    <div className={`medical-image-viewer ${className}`}>
      <div className="viewer-header">
        <h3>Medical Image Viewer</h3>
        <div className="viewer-controls">
          <button 
            className="btn btn-sm btn-outline-primary" 
            onClick={handleZoomIn}
            title="Zoom In"
          >
            <i className="bi bi-zoom-in"></i> Zoom In
          </button>
          <button 
            className="btn btn-sm btn-outline-primary" 
            onClick={handleZoomOut}
            title="Zoom Out"
          >
            <i className="bi bi-zoom-out"></i> Zoom Out
          </button>
          <button 
            className="btn btn-sm btn-outline-secondary" 
            onClick={handleReset}
            title="Reset View"
          >
            <i className="bi bi-arrow-counterclockwise"></i> Reset
          </button>
          <span className="zoom-level">Zoom: {(zoom * 100).toFixed(0)}%</span>
        </div>
      </div>

      <div className="viewer-container">
        <div 
          className="image-canvas-wrapper"
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          style={{ cursor: isDragging ? 'grabbing' : 'grab' }}
        >
          <div
            ref={imageRef}
            className="image-canvas"
            style={{
              width: '100%',
              height: '500px',
              backgroundColor: '#000'
            }}
          />
          
          {/* Heatmap overlay */}
          {showHeatmap && selectedDisease && heatmaps[selectedDisease] && (
            <img
              src={heatmaps[selectedDisease]}
              alt={`${selectedDisease} heatmap`}
              className="heatmap-overlay"
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                width: '100%',
                height: '100%',
                opacity: 0.5,
                pointerEvents: 'none',
                mixBlendMode: 'multiply'
              }}
            />
          )}
        </div>

        {error && (
          <div className="alert alert-warning mt-2">
            <i className="bi bi-exclamation-triangle"></i> {error}
          </div>
        )}

        {!isLoaded && !error && (
          <div className="loading-spinner">
            <div className="spinner-border text-primary" role="status">
              <span className="visually-hidden">Loading image...</span>
            </div>
          </div>
        )}
      </div>

      {/* Heatmap selector */}
      {showHeatmap && availableHeatmaps.length > 0 && (
        <div className="heatmap-selector mt-3">
          <h5>Grad-CAM Heatmaps</h5>
          <p className="text-muted small">
            Click to overlay heatmap showing areas of interest for each detected disease
          </p>
          <div className="heatmap-buttons">
            {availableHeatmaps.map(disease => (
              <button
                key={disease}
                className={`btn btn-sm ${
                  selectedDisease === disease 
                    ? 'btn-primary' 
                    : 'btn-outline-primary'
                }`}
                onClick={() => handleHeatmapToggle(disease)}
              >
                {disease.replace(/_/g, ' ')}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="viewer-instructions mt-2">
        <small className="text-muted">
          <i className="bi bi-info-circle"></i> 
          Use mouse to pan (drag) and buttons to zoom. 
          Click heatmap buttons to overlay AI attention areas.
        </small>
      </div>
    </div>
  );
};

export default MedicalImageViewer;
