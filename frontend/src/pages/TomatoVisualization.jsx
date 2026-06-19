import React from 'react';
import { useNavigate } from 'react-router-dom';
import { useDiagnosis } from '../contexts/DiagnosisContext';
import { resolveBaseURL } from '../services/api';
import './TomatoVisualization.css';

const TomatoVisualization = () => {
  const navigate = useNavigate();
  const { preview, results } = useDiagnosis();

  return (
    <div className="visualization-container">
      <div className="visualization-header">
        <h1>Phân Tích Trực Quan</h1>
        <p>Tổng hợp kết quả, vùng chú ý Grad-CAM và các chỉ số hiệu suất.</p>
      </div>

      <div className="viz-content">
        {results ? (
          <div className="viz-results-section">
            <div className="viz-detection-card">
              <h3>Kết Quả Nhận Dạng</h3>
              <div
                className="viz-disease-badge"
                style={{
                  backgroundColor:
                    results.diagnosis.confidence > 80
                      ? '#1f7a4d'
                      : results.diagnosis.confidence > 60
                        ? '#9a6b11'
                        : '#9b2c2c',
                }}
              >
                <div className="viz-disease-name">{results.diagnosis.diseaseNameVi}</div>
                <div className="viz-disease-name-en">{results.diagnosis.diseaseNameEn}</div>
                {/* Ẩn độ tin cậy
                <div className="viz-confidence-score">{results.diagnosis.confidence.toFixed(1)}%</div>
                <div className="viz-confidence-label">Độ tin cậy</div>
                */}
              </div>
            </div>

            <div className="viz-comparison-card">
              <h3>So Sánh Hình Ảnh</h3>
              <div className="viz-comparison-grid">
                <div className="viz-image-box">
                  <h4>Ảnh gốc</h4>
                  <div className="viz-image-container">
                    <img src={preview} alt="Original" />
                    <div className="viz-image-label">Input</div>
                  </div>
                </div>

                {(results.overlay || results.heatmap) && (
                  <div className="viz-image-box">
                    <h4>Grad-CAM overlay</h4>
                    <div className="viz-image-container">
                      <img src={`${resolveBaseURL()}${results.overlay || results.heatmap}`} alt="Grad-CAM Overlay" />
                      <div className="viz-image-label">Attention map</div>
                    </div>
                  </div>
                )}
              </div>
              <p className="viz-heatmap-explanation">
                Vùng màu nóng thể hiện khu vực mô hình tập trung khi đưa ra kết quả.
              </p>
            </div>

            <div className="viz-predictions-card">
              <h3>Top 3 Dự Đoán</h3>
              <div className="viz-predictions-list">
                {results.diagnosis.top3Predictions.map((pred, index) => (
                  <div key={index} className="viz-prediction-row">
                    <div className="viz-pred-rank">#{index + 1}</div>
                    <div className="viz-pred-info">
                      <div className="viz-pred-name">{pred.name_vi || pred.nameVi || pred.class}</div>
                      <div className="viz-pred-name-en">{pred.name_en || pred.nameEn || pred.class}</div>
                    </div>
                    {/* Ẩn độ tin cậy
                    <div className="viz-pred-confidence">
                      <div className="viz-confidence-bar-bg">
                        <div className="viz-confidence-bar-fill" style={{ width: `${pred.confidence}%` }} />
                      </div>
                      <span className="viz-confidence-text">{pred.confidence.toFixed(1)}%</span>
                    </div>
                    */}
                  </div>
                ))}
              </div>
            </div>

            {results.performance && (
              <div className="viz-metrics-card">
                <h3>Chỉ Số Hiệu Suất</h3>
                <div className="viz-metrics-grid">
                  <div className="viz-metric-item">
                    <div className="viz-metric-label">ML processing</div>
                    <div className="viz-metric-value">{results.performance.processing_time_s?.toFixed(2)}s</div>
                  </div>
                  <div className="viz-metric-item">
                    <div className="viz-metric-label">Tổng thời gian</div>
                    <div className="viz-metric-value">{results.performance.total_time_ms}ms</div>
                  </div>
                  {results.oodDetection &&
                    (results.oodDetection.oodScore !== undefined || results.oodDetection.ood_score !== undefined) && (
                      <div className="viz-metric-item">
                        <div className="viz-metric-label">OOD score</div>
                        <div className="viz-metric-value">
                          {((results.oodDetection.oodScore || results.oodDetection.ood_score || 0) * 100).toFixed(1)}%
                        </div>
                      </div>
                    )}
                  {results.qualityCheck && (results.qualityCheck.overallQuality || results.qualityCheck.overall_quality) && (
                    <div className="viz-metric-item">
                      <div className="viz-metric-label">Chất lượng ảnh</div>
                      <div className="viz-metric-value">
                        {results.qualityCheck.overallQuality || results.qualityCheck.overall_quality}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="viz-technical-card">
              <h3>Thông Tin Kỹ Thuật</h3>
              <div className="viz-tech-grid">
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Diagnosis ID:</span>
                  <span className="viz-tech-value">{results.diagnosisId || 'N/A'}</span>
                </div>
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Thời gian:</span>
                  <span className="viz-tech-value">{new Date(results.timestamp).toLocaleString('vi-VN')}</span>
                </div>
                {/* Ẩn độ tin cậy
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Độ tin cậy gốc:</span>
                  <span className="viz-tech-value">
                    {results.diagnosis.rawConfidence?.toFixed(1) || results.diagnosis.confidence.toFixed(1)}%
                  </span>
                </div>
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Độ tin cậy hiệu chỉnh:</span>
                  <span className="viz-tech-value">{results.diagnosis.confidence.toFixed(1)}%</span>
                </div>
                */}
                <div className="viz-tech-row">
                  <span className="viz-tech-label">Đáng tin cậy:</span>
                  <span className="viz-tech-value">{results.diagnosis.isReliable !== false ? 'Có' : 'Không'}</span>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="viz-placeholder">
            <div className="viz-placeholder-icon">Chưa có dữ liệu</div>
            <h3>Chưa có kết quả chẩn đoán</h3>
            <p>Vui lòng vào trang Chẩn đoán để tải ảnh và phân tích trước.</p>
            <button className="btn-go-diagnose" onClick={() => navigate('/tomato-diagnose')}>
              Đến trang Chẩn đoán
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

export default TomatoVisualization;
