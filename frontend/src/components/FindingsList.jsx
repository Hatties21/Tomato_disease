/**
 * Findings List Component
 * 
 * Displays detected findings with:
 * - Disease names
 * - Confidence scores
 * - Triage levels
 * - Click-to-highlight functionality
 * 
 * Requirements: 18.4
 */

import React, { useState } from 'react';
import './FindingsList.css';

const FindingsList = ({ 
  detections = [], 
  triageLevel = 'normal',
  triagePriorityScore = 0,
  onFindingClick,
  onFindingHover 
}) => {
  const [selectedIndex, setSelectedIndex] = useState(null);
  const [hoveredIndex, setHoveredIndex] = useState(null);

  // Triage level colors and icons
  const triageConfig = {
    critical: { color: '#dc3545', icon: '🔴', label: 'CRITICAL' },
    urgent: { color: '#ffc107', icon: '🟡', label: 'URGENT' },
    routine: { color: '#28a745', icon: '🟢', label: 'ROUTINE' },
    normal: { color: '#6c757d', icon: '⚪', label: 'NORMAL' }
  };

  const currentTriage = triageConfig[triageLevel] || triageConfig.normal;

  // Handle finding click
  const handleClick = (index) => {
    setSelectedIndex(index);
    if (onFindingClick) {
      onFindingClick(detections[index], index);
    }
  };

  // Handle finding hover
  const handleHover = (index) => {
    setHoveredIndex(index);
    if (onFindingHover) {
      onFindingHover(detections[index], index);
    }
  };

  // Get confidence level class
  const getConfidenceClass = (confidence) => {
    if (confidence >= 0.8) return 'high';
    if (confidence >= 0.5) return 'medium';
    return 'low';
  };

  // Sort detections by confidence (highest first)
  const sortedDetections = [...detections].sort((a, b) => b.confidence - a.confidence);

  return (
    <div className="findings-list">
      {/* Triage Header */}
      <div className="triage-header" style={{ borderLeftColor: currentTriage.color }}>
        <div className="triage-info">
          <span className="triage-icon">{currentTriage.icon}</span>
          <div>
            <h3>Triage Level: {currentTriage.label}</h3>
            <p className="priority-score">Priority Score: {triagePriorityScore}</p>
          </div>
        </div>
      </div>

      {/* Findings Summary */}
      <div className="findings-summary">
        <h4>Detected Findings ({detections.length})</h4>
        {detections.length === 0 && (
          <p className="no-findings">No abnormalities detected</p>
        )}
      </div>

      {/* Findings List */}
      {sortedDetections.length > 0 && (
        <ul className="findings-items">
          {sortedDetections.map((detection, index) => {
            const originalIndex = detections.indexOf(detection);
            const isSelected = selectedIndex === originalIndex;
            const isHovered = hoveredIndex === originalIndex;
            const confidenceClass = getConfidenceClass(detection.confidence);

            return (
              <li
                key={originalIndex}
                className={`finding-item ${isSelected ? 'selected' : ''} ${isHovered ? 'hovered' : ''}`}
                onClick={() => handleClick(originalIndex)}
                onMouseEnter={() => handleHover(originalIndex)}
                onMouseLeave={() => setHoveredIndex(null)}
              >
                <div className="finding-header">
                  <span className="finding-number">#{index + 1}</span>
                  <span className="disease-name">{detection.disease_name}</span>
                </div>

                <div className="finding-details">
                  <div className="confidence-bar-container">
                    <div className="confidence-label">
                      <span>Confidence</span>
                      <span className={`confidence-value ${confidenceClass}`}>
                        {(detection.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="confidence-bar">
                      <div
                        className={`confidence-fill ${confidenceClass}`}
                        style={{ width: `${detection.confidence * 100}%` }}
                      />
                    </div>
                  </div>

                  {detection.bbox && (
                    <div className="bbox-info">
                      <span className="bbox-label">Location:</span>
                      <span className="bbox-coords">
                        ({detection.bbox[0]}, {detection.bbox[1]}) - 
                        ({detection.bbox[2]}, {detection.bbox[3]})
                      </span>
                    </div>
                  )}
                </div>

                {isSelected && (
                  <div className="finding-actions">
                    <button className="btn-highlight">Highlight on Image</button>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}

      {/* Statistics */}
      {detections.length > 0 && (
        <div className="findings-stats">
          <div className="stat-item">
            <span className="stat-label">Total Findings:</span>
            <span className="stat-value">{detections.length}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Avg Confidence:</span>
            <span className="stat-value">
              {(detections.reduce((sum, d) => sum + d.confidence, 0) / detections.length * 100).toFixed(1)}%
            </span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Highest Confidence:</span>
            <span className="stat-value">
              {(Math.max(...detections.map(d => d.confidence)) * 100).toFixed(1)}%
            </span>
          </div>
        </div>
      )}
    </div>
  );
};

export default FindingsList;
