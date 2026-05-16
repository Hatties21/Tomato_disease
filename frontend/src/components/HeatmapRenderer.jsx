/**
 * HeatmapRenderer Component
 * 
 * Renders tomato disease heatmaps with smooth color gradients
 * Features:
 * - Smooth color gradients (256+ color levels)
 * - Gaussian blur for smooth transitions
 * - Multiple colormap options (Jet, Hot, Viridis, Turbo)
 * - Adjustable opacity
 * - Color scale legend
 * 
 * Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 12.9, 12.11, 12.12
 */

import React, { useRef, useEffect, useState } from 'react';
import { getColormap, generateColorScaleLegend } from '../utils/colormaps';
import './HeatmapRenderer.css';

const canDebugLog = process.env.NODE_ENV === 'development';
const debugLog = (...args) => {
  if (canDebugLog) console.log(...args);
};
const debugWarn = (...args) => {
  if (canDebugLog) console.warn(...args);
};
const debugError = (...args) => {
  if (canDebugLog) console.error(...args);
};

const HeatmapRenderer = ({ 
  baseImage,
  heatmapUrl,
  opacity = 0.5,
  colormap = 'jet',
  blurRadius = 2,
  showLegend = true,
  onError
}) => {
  const canvasRef = useRef(null);
  const [legendUrl, setLegendUrl] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  /**
   * Generate color scale legend
   */
  useEffect(() => {
    try {
      const colormapFunc = getColormap(colormap);
      const legendDataUrl = generateColorScaleLegend(colormapFunc, 300, 30);
      setLegendUrl(legendDataUrl);
      debugLog('[HeatmapRenderer] Generated legend for colormap:', colormap);
    } catch (err) {
      debugError('[HeatmapRenderer] Error generating legend:', err);
    }
  }, [colormap]);

  /**
   * Load and render heatmap
   */
  useEffect(() => {
    if (!canvasRef.current || !baseImage || !heatmapUrl) {
      debugWarn('[HeatmapRenderer] Missing required props:', {
        canvas: !!canvasRef.current,
        baseImage: !!baseImage,
        heatmapUrl: !!heatmapUrl
      });
      return;
    }

    setLoading(true);
    setError(null);

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    debugLog('[HeatmapRenderer] Loading heatmap:', {
      baseImage,
      heatmapUrl,
      opacity,
      colormap,
      blurRadius
    });

    // Load base image
    const baseImg = new Image();
    baseImg.crossOrigin = 'anonymous';
    
    baseImg.onload = () => {
      debugLog('[HeatmapRenderer] Base image loaded:', baseImg.width, 'x', baseImg.height);
      
      // Set canvas size
      canvas.width = baseImg.width;
      canvas.height = baseImg.height;

      // Draw base image
      ctx.drawImage(baseImg, 0, 0);

      // Load heatmap image
      const heatmapImg = new Image();
      heatmapImg.crossOrigin = 'anonymous';
      
      heatmapImg.onload = () => {
        debugLog('[HeatmapRenderer] Heatmap image loaded:', heatmapImg.width, 'x', heatmapImg.height);
        
        try {
          // Apply heatmap with blur and opacity
          applyHeatmapOverlay(ctx, heatmapImg, canvas.width, canvas.height);
          setLoading(false);
          debugLog('[HeatmapRenderer] Heatmap rendered successfully');
        } catch (err) {
          debugError('[HeatmapRenderer] Error applying heatmap:', err);
          setError('Failed to apply heatmap overlay');
          setLoading(false);
          if (onError) onError(err);
        }
      };

      heatmapImg.onerror = (err) => {
        debugError('[HeatmapRenderer] Failed to load heatmap image:', err);
        setError('Failed to load heatmap image');
        setLoading(false);
        if (onError) onError(err);
      };

      heatmapImg.src = heatmapUrl;
    };

    baseImg.onerror = (err) => {
      debugError('[HeatmapRenderer] Failed to load base image:', err);
      setError('Failed to load base image');
      setLoading(false);
      if (onError) onError(err);
    };

    baseImg.src = baseImage;

  }, [baseImage, heatmapUrl, opacity, colormap, blurRadius, onError]);

  /**
   * Apply heatmap overlay with blur and opacity
   */
  const applyHeatmapOverlay = (ctx, heatmapImg, width, height) => {
    // Create temporary canvas for heatmap processing
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = width;
    tempCanvas.height = height;
    const tempCtx = tempCanvas.getContext('2d');

    // Draw heatmap to temp canvas
    tempCtx.drawImage(heatmapImg, 0, 0, width, height);

    // Apply Gaussian blur for smooth transitions
    if (blurRadius > 0) {
      tempCtx.filter = `blur(${blurRadius}px)`;
      tempCtx.drawImage(tempCanvas, 0, 0);
      tempCtx.filter = 'none'; // Reset filter
      debugLog('[HeatmapRenderer] Applied Gaussian blur:', blurRadius, 'px');
    }

    // Apply colormap if not using default
    if (colormap !== 'default') {
      applyColormapToCanvas(tempCtx, width, height);
    }

    // Composite heatmap onto main canvas with opacity
    ctx.globalAlpha = opacity;
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(tempCanvas, 0, 0);
    ctx.globalAlpha = 1.0; // Reset alpha

    debugLog('[HeatmapRenderer] Applied heatmap overlay:', {
      opacity,
      colormap,
      blurRadius
    });
  };

  /**
   * Apply colormap to canvas
   */
  const applyColormapToCanvas = (ctx, width, height) => {
    const colormapFunc = getColormap(colormap);
    const imageData = ctx.getImageData(0, 0, width, height);
    const data = imageData.data;

    // Apply colormap to each pixel
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const a = data[i + 3];

      // Convert to grayscale (intensity)
      const intensity = (r + g + b) / (3 * 255);

      // Apply colormap
      const color = colormapFunc(intensity);
      data[i] = color.r;
      data[i + 1] = color.g;
      data[i + 2] = color.b;
      // Keep original alpha
    }

    ctx.putImageData(imageData, 0, 0);
    debugLog('[HeatmapRenderer] Applied colormap:', colormap);
  };

  return (
    <div className="heatmap-renderer">
      {loading && (
        <div className="heatmap-loading">
          <div className="spinner"></div>
          <span>Loading heatmap...</span>
        </div>
      )}
      
      {error && (
        <div className="heatmap-error">
          ⚠️ {error}
        </div>
      )}

      <canvas 
        ref={canvasRef} 
        className="heatmap-canvas"
        style={{ display: loading ? 'none' : 'block' }}
      />

      {showLegend && legendUrl && !loading && (
        <div className="color-scale-legend">
          <div className="legend-title">Intensity Scale</div>
          <img src={legendUrl} alt="Color scale" className="legend-gradient" />
          <div className="legend-labels">
            <span className="legend-label-low">Low (0%)</span>
            <span className="legend-label-high">High (100%)</span>
          </div>
        </div>
      )}
    </div>
  );
};

export default HeatmapRenderer;
