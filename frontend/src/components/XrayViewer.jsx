/**
 * X-ray Viewer Component
 * 
 * Displays X-ray images with detection results:
 * - Side-by-side view (original + annotated)
 * - Bounding box overlays
 * - Heatmap toggle and opacity control
 * - Zoom and pan functionality
 * 
 * Requirements: 1, 2, 3, 4, 5, 6, 7, 8, 9
 */

import React, { useState, useRef, useEffect } from 'react';
import HeatmapRenderer from './HeatmapRenderer';
import { getAvailableColormaps, getColormapLabel } from '../utils/colormaps';
import './XrayViewer.css';

/**
 * Map bounding box coordinates from model space to display space
 * @param {Array} bbox - [x_min, y_min, x_max, y_max] in model space
 * @param {Object} modelSize - {width, height} of model input
 * @param {Object} displaySize - {width, height} of display image
 * @returns {Array} - [x_min, y_min, x_max, y_max] in display space
 */
const mapBboxToDisplay = (bbox, modelSize, displaySize) => {
  const [x_min, y_min, x_max, y_max] = bbox;
  
  // Calculate scale factors
  const scaleX = displaySize.width / modelSize.width;
  const scaleY = displaySize.height / modelSize.height;
  
  // Apply scaling
  const mappedBbox = [
    x_min * scaleX,
    y_min * scaleY,
    x_max * scaleX,
    y_max * scaleY
  ];
  
  // Clamp to valid ranges
  const clampedBbox = [
    Math.max(0, Math.min(displaySize.width, mappedBbox[0])),
    Math.max(0, Math.min(displaySize.height, mappedBbox[1])),
    Math.max(0, Math.min(displaySize.width, mappedBbox[2])),
    Math.max(0, Math.min(displaySize.height, mappedBbox[3]))
  ];
  
  console.log('[XrayViewer] Coordinate mapping:', {
    original: bbox,
    modelSize,
    displaySize,
    scaleX: scaleX.toFixed(3),
    scaleY: scaleY.toFixed(3),
    mapped: clampedBbox.map(v => v.toFixed(1))
  });
  
  return clampedBbox;
};

const XrayViewer = ({ 
  originalImage, 
  annotatedImage, 
  detections = [], 
  heatmaps = {},
  onDetectionClick 
}) => {
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.4);
  const [heatmapSettings, setHeatmapSettings] = useState({
    opacity: 0.4,
    colormap: 'jet',
    blurRadius: 8,
    showLegend: true
  });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [panStart, setPanStart] = useState({ x: 0, y: 0 });
  const [selectedDetection, setSelectedDetection] = useState(null);
  const [hoveredDetection, setHoveredDetection] = useState(null);
  const [tooltip, setTooltip] = useState({ show: false, x: 0, y: 0, content: null });
  const [error, setError] = useState(null);
  
  const canvasRef = useRef(null);
  const imageRef = useRef(null);
  const tooltipTimeoutRef = useRef(null);

  // Model size (YOLOv8 default input size)
  const MODEL_SIZE = { width: 640, height: 640 };

  /**
   * Check if a point is inside a bounding box
   */
  const isPointInBox = (x, y, bbox) => {
    const [x_min, y_min, x_max, y_max] = bbox;
    return x >= x_min && x <= x_max && y >= y_min && y <= y_max;
  };

  /**
   * Draw bounding boxes on canvas
   */
  const drawBoundingBoxes = () => {
    try {
      const canvas = canvasRef.current;
      if (!canvas) {
        console.warn('[XrayViewer] Canvas ref not available');
        return;
      }
      
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        console.error('[XrayViewer] Failed to get canvas context');
        return;
      }
      
      const img = imageRef.current;
      if (!img || !img.naturalWidth) {
        console.warn('[XrayViewer] Image not loaded yet');
        return;
      }
      
      if (!Array.isArray(detections) || detections.length === 0) {
        console.info('[XrayViewer] No detections to render');
        return;
      }
      
      console.log(`[XrayViewer] Rendering ${detections.length} bounding boxes`);
      console.log('[XrayViewer] Canvas dimensions:', canvas.width, 'x', canvas.height);
      console.log('[XrayViewer] Image dimensions:', img.naturalWidth, 'x', img.naturalHeight);
      
      // Clear canvas
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      
      const displaySize = {
        width: img.naturalWidth,
        height: img.naturalHeight
      };
      
      // Draw each detection
      detections.forEach((detection, index) => {
        try {
          if (!detection.bbox || detection.bbox.length !== 4) {
            console.warn(`[XrayViewer] Invalid bbox for detection ${index}:`, detection);
            return;
          }
          
          const { bbox, disease_name, confidence } = detection;
          
          // Map coordinates from model space to display space
          const [x_min, y_min, x_max, y_max] = mapBboxToDisplay(
            bbox,
            MODEL_SIZE,
            displaySize
          );
          
          const width = x_max - x_min;
          const height = y_max - y_min;
          
          // Determine color and style based on state
          const isSelected = selectedDetection === index;
          const isHovered = hoveredDetection === index;
          let color, lineWidth;
          
          if (isSelected) {
            color = '#00ff00'; // Green for selected
            lineWidth = 4;
          } else if (isHovered) {
            color = '#ffff00'; // Yellow for hovered
            lineWidth = 3;
          } else {
            // Color by confidence level
            if (confidence > 0.7) {
              color = '#ff0000'; // Red for high confidence
            } else if (confidence > 0.5) {
              color = '#ffa500'; // Orange for medium confidence
            } else {
              color = '#ffff00'; // Yellow for low confidence
            }
            lineWidth = 2;
          }
          
          // Draw rectangle
          ctx.strokeStyle = color;
          ctx.lineWidth = lineWidth;
          ctx.strokeRect(x_min, y_min, width, height);
          
          // Draw label
          const label = `${disease_name}: ${(confidence * 100).toFixed(1)}%`;
          ctx.font = (isSelected || isHovered) ? 'bold 16px Arial' : '14px Arial';
          const textMetrics = ctx.measureText(label);
          const textWidth = textMetrics.width;
          const textHeight = 20;
          
          // Draw label background
          ctx.fillStyle = color;
          ctx.fillRect(x_min, y_min - textHeight - 5, textWidth + 10, textHeight);
          
          // Draw label text
          ctx.fillStyle = '#ffffff';
          ctx.fillText(label, x_min + 5, y_min - 10);
          
          console.debug(`[XrayViewer] Drew bbox ${index}:`, {
            disease: disease_name,
            confidence: confidence.toFixed(3),
            bbox: [x_min.toFixed(1), y_min.toFixed(1), x_max.toFixed(1), y_max.toFixed(1)],
            color
          });
          
        } catch (err) {
          console.error(`[XrayViewer] Error drawing detection ${index}:`, err);
        }
      });
      
    } catch (err) {
      console.error('[XrayViewer] Fatal error in drawBoundingBoxes:', err);
      setError('Failed to render bounding boxes. Please try again.');
    }
  };

  /**
   * Handle image load event and initialize canvas
   */
  useEffect(() => {
    const img = imageRef.current;
    if (!img) return;
    
    const handleImageLoad = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      
      console.log('[XrayViewer] Image loaded, initializing canvas');
      console.log('[XrayViewer] Image natural dimensions:', img.naturalWidth, 'x', img.naturalHeight);
      
      // Set canvas size to match image natural dimensions
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      
      console.log('[XrayViewer] Canvas initialized:', canvas.width, 'x', canvas.height);
      
      // Draw bounding boxes
      drawBoundingBoxes();
    };
    
    // Check if image is already loaded
    if (img.complete && img.naturalWidth > 0) {
      handleImageLoad();
    } else {
      img.addEventListener('load', handleImageLoad);
      return () => img.removeEventListener('load', handleImageLoad);
    }
  }, [annotatedImage, originalImage]);

  /**
   * Redraw bounding boxes when detections or selection changes
   */
  useEffect(() => {
    if (imageRef.current && imageRef.current.complete) {
      drawBoundingBoxes();
    }
  }, [detections, selectedDetection, hoveredDetection]);

  /**
   * Handle canvas mouse move for hover detection
   */
  const handleCanvasMouseMove = (e) => {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    if (!canvas || !img || !img.naturalWidth) return;
    
    const rect = canvas.getBoundingClientRect();
    
    // Calculate mouse position relative to canvas
    const x = (e.clientX - rect.left) * (canvas.width / rect.width);
    const y = (e.clientY - rect.top) * (canvas.height / rect.height);
    
    const displaySize = {
      width: img.naturalWidth,
      height: img.naturalHeight
    };
    
    // Find hovered box
    let hoveredIndex = null;
    for (let i = 0; i < detections.length; i++) {
      const detection = detections[i];
      if (!detection.bbox || detection.bbox.length !== 4) continue;
      
      const mappedBbox = mapBboxToDisplay(detection.bbox, MODEL_SIZE, displaySize);
      
      if (isPointInBox(x, y, mappedBbox)) {
        hoveredIndex = i;
        break;
      }
    }
    
    setHoveredDetection(hoveredIndex);
    canvas.style.cursor = hoveredIndex !== null ? 'pointer' : 'default';
    
    // Show tooltip after delay
    if (hoveredIndex !== null) {
      clearTimeout(tooltipTimeoutRef.current);
      tooltipTimeoutRef.current = setTimeout(() => {
        const detection = detections[hoveredIndex];
        setTooltip({
          show: true,
          x: e.clientX,
          y: e.clientY,
          content: {
            disease: detection.disease_name,
            confidence: (detection.confidence * 100).toFixed(1),
            bbox: detection.bbox
          }
        });
      }, 500); // 500ms delay
    } else {
      clearTimeout(tooltipTimeoutRef.current);
      setTooltip({ show: false, x: 0, y: 0, content: null });
    }
  };

  /**
   * Handle canvas click for selection
   */
  const handleCanvasClick = (e) => {
    if (hoveredDetection !== null) {
      setSelectedDetection(hoveredDetection);
      
      // Scroll to finding in list
      const findingElement = document.getElementById(`finding-${hoveredDetection}`);
      if (findingElement) {
        findingElement.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
      
      if (onDetectionClick) {
        onDetectionClick(detections[hoveredDetection]);
      }
      
      console.log('[XrayViewer] Selected detection:', hoveredDetection);
    }
  };

  /**
   * Handle keyboard navigation
   */
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (detections.length === 0) return;
      
      switch (e.key) {
        case 'ArrowRight':
        case 'ArrowDown':
          e.preventDefault();
          setSelectedDetection(prev => {
            const next = prev === null ? 0 : (prev + 1) % detections.length;
            // Scroll to finding
            const findingElement = document.getElementById(`finding-${next}`);
            if (findingElement) {
              findingElement.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return next;
          });
          break;
          
        case 'ArrowLeft':
        case 'ArrowUp':
          e.preventDefault();
          setSelectedDetection(prev => {
            const next = prev === null ? detections.length - 1 : (prev - 1 + detections.length) % detections.length;
            // Scroll to finding
            const findingElement = document.getElementById(`finding-${next}`);
            if (findingElement) {
              findingElement.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
            return next;
          });
          break;
          
        case 'Escape':
          e.preventDefault();
          setSelectedDetection(null);
          setHoveredDetection(null);
          setTooltip({ show: false, x: 0, y: 0, content: null });
          console.log('[XrayViewer] Cleared selection');
          break;
          
        case 'Enter':
          if (selectedDetection !== null) {
            e.preventDefault();
            // Zoom to selected detection
            console.log('[XrayViewer] Zoom to detection:', selectedDetection);
            // TODO: Implement zoom to bbox
          }
          break;
          
        default:
          break;
      }
    };
    
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [detections, selectedDetection]);

  /**
   * Cleanup tooltip timeout on unmount
   */
  useEffect(() => {
    return () => {
      if (tooltipTimeoutRef.current) {
        clearTimeout(tooltipTimeoutRef.current);
      }
    };
  }, []);

  /**
   * Load heatmap settings from localStorage
   */
  useEffect(() => {
    const saved = localStorage.getItem('xrayHeatmapSettings');
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        setHeatmapSettings(parsed);
        console.log('[XrayViewer] Loaded heatmap settings from localStorage:', parsed);
      } catch (err) {
        console.error('[XrayViewer] Failed to parse saved settings:', err);
      }
    }
  }, []);

  /**
   * Save heatmap settings to localStorage
   */
  useEffect(() => {
    localStorage.setItem('xrayHeatmapSettings', JSON.stringify(heatmapSettings));
    console.log('[XrayViewer] Saved heatmap settings to localStorage:', heatmapSettings);
  }, [heatmapSettings]);

  /**
   * Reset heatmap settings to default
   */
  const handleResetHeatmapSettings = () => {
    const defaultSettings = {
      opacity: 0.4,
      colormap: 'jet',
      blurRadius: 8,
      showLegend: true
    };
    setHeatmapSettings(defaultSettings);
    console.log('[XrayViewer] Reset heatmap settings to default');
  };

  // Handle mouse wheel for zoom
  const handleWheel = (e) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 0.9 : 1.1;
    setZoom(prev => Math.max(0.5, Math.min(3, prev * delta)));
  };

  // Handle mouse down for panning
  const handleMouseDown = (e) => {
    setIsPanning(true);
    setPanStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  // Handle mouse move for panning
  const handleMouseMove = (e) => {
    if (!isPanning) return;
    setPan({
      x: e.clientX - panStart.x,
      y: e.clientY - panStart.y
    });
  };

  // Handle mouse up
  const handleMouseUp = () => {
    setIsPanning(false);
  };

  // Handle detection click
  const handleDetectionClick = (index) => {
    setSelectedDetection(index);
    if (onDetectionClick) {
      onDetectionClick(detections[index]);
    }
  };

  // Reset view
  const handleReset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSelectedDetection(null);
  };

  return (
    <div className="xray-viewer">
      {error && (
        <div className="error-banner" style={{
          padding: '10px',
          background: '#fff3cd',
          border: '1px solid #ffc107',
          borderRadius: '4px',
          marginBottom: '15px',
          color: '#856404'
        }}>
          ⚠️ {error}
        </div>
      )}
      
      <div className="viewer-controls">
        <div className="control-group">
          <label>
            <input
              type="checkbox"
              checked={showHeatmap}
              onChange={(e) => setShowHeatmap(e.target.checked)}
            />
            Show Heatmap
          </label>
        </div>

        <div className="control-group">
          <label>Zoom: {(zoom * 100).toFixed(0)}%</label>
          <button onClick={() => setZoom(prev => Math.min(3, prev + 0.1))}>+</button>
          <button onClick={() => setZoom(prev => Math.max(0.5, prev - 0.1))}>-</button>
          <button onClick={handleReset}>Reset View</button>
        </div>
      </div>

      {/* Heatmap Controls */}
      {showHeatmap && Object.keys(heatmaps).length > 0 && (
        <div className="heatmap-controls-panel">
          <h4>🔥 Heatmap Controls</h4>
          
          <div className="heatmap-controls-grid">
            {/* Opacity Control */}
            <div className="control-item">
              <label className="control-label">
                Opacity: {(heatmapSettings.opacity * 100).toFixed(0)}%
              </label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={heatmapSettings.opacity}
                onChange={(e) => setHeatmapSettings({
                  ...heatmapSettings,
                  opacity: parseFloat(e.target.value)
                })}
                className="slider"
              />
              <div className="slider-labels">
                <span>0%</span>
                <span>100%</span>
              </div>
            </div>

            {/* Colormap Selector */}
            <div className="control-item">
              <label className="control-label">Colormap:</label>
              <select
                value={heatmapSettings.colormap}
                onChange={(e) => setHeatmapSettings({
                  ...heatmapSettings,
                  colormap: e.target.value
                })}
                className="colormap-select"
              >
                {getAvailableColormaps().map(name => (
                  <option key={name} value={name}>
                    {getColormapLabel(name)}
                  </option>
                ))}
              </select>
            </div>

            {/* Blur Radius Control */}
            <div className="control-item">
              <label className="control-label">
                Blur: {heatmapSettings.blurRadius}px
              </label>
              <input
                type="range"
                min="0"
                max="20"
                step="1"
                value={heatmapSettings.blurRadius}
                onChange={(e) => setHeatmapSettings({
                  ...heatmapSettings,
                  blurRadius: parseInt(e.target.value)
                })}
                className="slider"
              />
              <div className="slider-labels">
                <span>0px</span>
                <span>20px</span>
              </div>
            </div>

            {/* Legend Toggle */}
            <div className="control-item">
              <label className="control-label checkbox-label">
                <input
                  type="checkbox"
                  checked={heatmapSettings.showLegend}
                  onChange={(e) => setHeatmapSettings({
                    ...heatmapSettings,
                    showLegend: e.target.checked
                  })}
                />
                Show Color Legend
              </label>
            </div>

            {/* Reset Button */}
            <div className="control-item">
              <button 
                className="btn-reset-heatmap"
                onClick={handleResetHeatmapSettings}
              >
                🔄 Reset to Default
              </button>
            </div>
          </div>

          {/* Settings Info */}
          <div className="settings-info">
            <small>
              💾 Settings are saved automatically
            </small>
          </div>
        </div>
      )}

      <div className={`viewer-container ${showHeatmap ? 'three-panel' : ''}`}>
        {/* Original Image */}
        <div className="image-panel">
          <h3>Original X-Ray</h3>
          <div 
            className="image-wrapper"
            onWheel={handleWheel}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            style={{ cursor: isPanning ? 'grabbing' : 'grab' }}
          >
            <img
              ref={imageRef}
              src={originalImage}
              alt="Original X-ray"
              style={{
                transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
                transformOrigin: 'center center'
              }}
            />
          </div>
        </div>

        {/* Annotated Image with Bounding Boxes */}
        <div className="image-panel">
          <h3>Detected Findings</h3>
          <div 
            className="image-wrapper"
            onWheel={handleWheel}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            style={{ cursor: isPanning ? 'grabbing' : 'grab' }}
          >
            <div className="image-with-overlay">
              <img
                src={annotatedImage || originalImage}
                alt="Annotated X-ray"
                style={{
                  transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
                  transformOrigin: 'center center'
                }}
                onLoad={() => console.log('[XrayViewer] Annotated image loaded:', annotatedImage)}
                onError={(e) => {
                  console.error('[XrayViewer] Failed to load annotated image:', annotatedImage);
                  console.error('[XrayViewer] Error event:', e);
                  setError(`Failed to load annotated image: ${annotatedImage}`);
                }}
              />
              <canvas
                ref={canvasRef}
                className="bbox-overlay"
                onMouseMove={handleCanvasMouseMove}
                onClick={handleCanvasClick}
                style={{
                  transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
                  transformOrigin: 'center center',
                  opacity: showHeatmap ? heatmapSettings.opacity : 1,
                  pointerEvents: 'auto'
                }}
              />
            </div>
          </div>
        </div>

        {/* Heatmap Panel */}
        {showHeatmap && Object.keys(heatmaps).length > 0 && (
          <div className="image-panel heatmap-panel">
            <h3>🔥 Heatmap Overlay</h3>
            <div className="image-wrapper">
              {Object.entries(heatmaps).map(([diseaseName, heatmapUrl], index) => (
                <div key={diseaseName} style={{ display: index === 0 ? 'block' : 'none' }}>
                  <HeatmapRenderer
                    baseImage={originalImage}
                    heatmapUrl={heatmapUrl.startsWith('http') ? heatmapUrl : `http://localhost:5000${heatmapUrl}`}
                    opacity={heatmapSettings.opacity}
                    colormap={heatmapSettings.colormap}
                    blurRadius={heatmapSettings.blurRadius}
                    showLegend={heatmapSettings.showLegend}
                    onError={(err) => console.error('[XrayViewer] Heatmap error:', err)}
                  />
                  <div className="heatmap-label">
                    <strong>{diseaseName}</strong>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Detection List */}
      {detections.length > 0 && (
        <div className="detection-list">
          <h4>Detected Findings ({detections.length})</h4>
          <ul>
            {detections.map((detection, index) => (
              <li
                key={index}
                id={`finding-${index}`}
                className={selectedDetection === index ? 'selected' : ''}
                onClick={() => handleDetectionClick(index)}
              >
                <span className="disease-name">{detection.disease_name}</span>
                <span className="confidence">{(detection.confidence * 100).toFixed(1)}%</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Tooltip */}
      {tooltip.show && tooltip.content && (
        <div 
          className="bbox-tooltip"
          style={{
            position: 'fixed',
            left: tooltip.x + 15,
            top: tooltip.y + 15,
            background: 'rgba(0, 0, 0, 0.9)',
            color: 'white',
            padding: '10px 15px',
            borderRadius: '6px',
            fontSize: '13px',
            zIndex: 10000,
            pointerEvents: 'none',
            boxShadow: '0 4px 12px rgba(0, 0, 0, 0.3)',
            maxWidth: '250px'
          }}
        >
          <div style={{ fontWeight: 'bold', marginBottom: '5px' }}>
            {tooltip.content.disease}
          </div>
          <div style={{ fontSize: '12px', opacity: 0.9 }}>
            Confidence: {tooltip.content.confidence}%
          </div>
          <div style={{ fontSize: '11px', opacity: 0.7, marginTop: '5px' }}>
            BBox: [{tooltip.content.bbox.map(v => v.toFixed(0)).join(', ')}]
          </div>
        </div>
      )}

      {/* Keyboard shortcuts hint */}
      {detections.length > 0 && (
        <div className="keyboard-hints" style={{
          marginTop: '15px',
          padding: '10px',
          background: '#f8f9fa',
          borderRadius: '4px',
          fontSize: '12px',
          color: '#6c757d'
        }}>
          <strong>Keyboard shortcuts:</strong> ← → to navigate | Esc to clear | Enter to zoom
        </div>
      )}
    </div>
  );
};

export default XrayViewer;
