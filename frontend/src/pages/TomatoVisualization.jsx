// frontend/src/pages/TomatoVisualization.jsx
import React from 'react';
import { useDiagnosis } from '../contexts/DiagnosisContext';
import './TomatoVisualization.css';

const TomatoVisualization = () => {
  const {
    preview,
    results,
  } = useDiagnosis();

  return (
    <div className="visualization-container">
      <div className="visualization-header">
        <h1>🔬 Visualization Demo</h1>
      </div>

      <div className="viz-content">
        {/* Visualization Results */}
        {results ? (
          <div className="viz-results-section">
            {/* Detection Result Card */}
            <div className="viz-detection-card">
              <h3>🎯 Detection Result</h3>
              <div className="viz-disease-badge" style={{
                backgroundColor: results.diagnosis.confidence > 80 ? '#28a745' : 
                                results.diagnosis.confidence > 60 ? '#ffc107' : '#dc3545'
              }}>
                <div className="viz-disease-name">{results.diagnosis.diseaseNameVi}</div>
                <div className="viz-disease-name-en">{results.diagnosis.diseaseNameEn}</div>
                <div className="viz-confidence-score">{results.diagnosis.confidence.toFixed(1)}%</div>
                <div className="viz-confidence-label">Confidence Score</div>
              </div>
            </div>

            {/* Image Comparison */}
            <div className="viz-comparison-card">
              <h3>🖼️ Image Comparison</h3>
              <div className="viz-comparison-grid">
                <div className="viz-image-box">
                  <h4>Original Image</h4>
                  <div className="viz-image-container">
                    <img src={preview} alt="Original" />
                    <div className="viz-image-label">Input</div>
                  </div>
                </div>
                
                {(results.overlay || results.heatmap) && (
                  <div className="viz-image-box">
                    <h4>Grad-CAM Overlay</h4>
                    <div className="viz-image-container">
                      <img 
                        src={`http://localhost:5000${results.overlay || results.heatmap}`} 
                        alt="Grad-CAM Overlay" 
                      />
                      <div className="viz-image-label">Attention Map</div>
                    </div>
                  </div>
                )}
              </div>
              <p className="viz-heatmap-explanation">
                💡 Vùng màu đỏ/vàng trên heatmap là nơi model tập trung khi đưa ra quyết định - 
                chính là vùng bị bệnh trên lá cà chua.
              </p>
            </div>

            {/* Top Predictions */}
            <div className="viz-predictions-card">
              <h3>📊 Top 3 Predictions</h3>
              <div className="viz-predictions-list">
                {results.diagnosis.top3Predictions.map((pred, index) => (
                  <div key={index} className="viz-prediction-row">
                    <div className="viz-pred-rank">#{index + 1}</div>
                    <div className="viz-pred-info">
                      <div className="viz-pred-name">{pred.name_vi}</div>
                      <div className="viz-pred-name-en">{pred.name_en}</div>
                    </div>
                    <div className="viz-pred-confidence">
                      <div className="viz-confidence-bar-bg">
                        <div 
                          className="viz-confidence-bar-fill"
                          style={{ width: `${pred.confidence}%` }}
                        ></div>
                      </div>
                      <span className="viz-confidence-text">{pred.confidence.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Performance Metrics */}
            {results.performance && (
              <div className="viz-metrics-card">
                <h3>⚡ Performance Metrics</h3>
                <div className="viz-metrics-grid">
                  <div className="viz-metric-item">
                    <div className="viz-metric-label">ML Processing</div>
                    <div className="viz-metric-value">
                      {results.performance.processing_time_s?.toFixed(2)}s
                    </div>
                  </div>
                  <div className="viz-metric-item">
                    <div className="viz-metric-label">Total Time</div>
                    <div className="viz-metric-value">
                      {results.performance.total_time_ms}ms
                    </div>
                  </div>
                  {results.oodDetection && (results.oodDetection.oodScore !== undefined || results.oodDetection.ood_score !== undefined) && (
                    <div className="viz-metric-item">
                      <div className="viz-metric-label">OOD Score</div>
                      <div className="viz-metric-value">
                        {((results.oodDetection.oodScore || results.oodDetection.ood_score || 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                  )}
                  {results.qualityCheck && (results.qualityCheck.overallQuality || results.qualityCheck.overall_quality) && (
                    <div className="viz-metric-item">
                      <div className="viz-metric-label">Image Quality</div>
                      <div className="viz-metric-value">
                        {results.qualityCheck.overallQuality || results.qualityCheck.overall_quality}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Technical Details */}
            <div className="viz-technical-card">
              <h3>🔧 Technical Details</h3>
              <div className="viz-tech-grid">
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Diagnosis ID:</span>
                  <span className="viz-tech-value">{results.diagnosisId || 'N/A'}</span>
                </div>
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Timestamp:</span>
                  <span className="viz-tech-value">
                    {new Date(results.timestamp).toLocaleString('vi-VN')}
                  </span>
                </div>
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Raw Confidence:</span>
                  <span className="viz-tech-value">
                    {results.diagnosis.rawConfidence?.toFixed(1) || results.diagnosis.confidence.toFixed(1)}%
                  </span>
                </div>
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Calibrated Confidence:</span>
                  <span className="viz-tech-value">
                    {results.diagnosis.confidence.toFixed(1)}%
                  </span>
                </div>
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Reliable:</span>
                  <span className="viz-tech-value">
                    {results.diagnosis.isReliable !== false ? '✅ Yes' : '⚠️ No'}
                  </span>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="viz-placeholder">
            <div className="viz-placeholder-icon">📊</div>
            <h3>Chưa có kết quả chẩn đoán</h3>
            <p>Vui lòng vào trang <strong>Chẩn đoán</strong> để upload ảnh và phân tích trước</p>
            <button 
              className="btn-go-diagnose"
              onClick={() => window.location.href = '/tomato-diagnose'}
            >
              🍅 Đi đến trang Chẩn đoán
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

export default TomatoVisualization;
