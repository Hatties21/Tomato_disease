// frontend/src/pages/TomatoDiagnose.jsx
import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import axios from 'axios';
import { useDiagnosis } from '../contexts/DiagnosisContext';
import './TomatoDiagnose.css';

const TomatoDiagnose = () => {
  const navigate = useNavigate();
  const {
    selectedFile,
    setSelectedFile,
    preview,
    setPreview,
    results,
    setResults,
    loading,
    setLoading,
    error,
    setError,
    clearDiagnosis,
  } = useDiagnosis();
  
  const [userId, setUserId] = useState('anonymous');

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      // Validate file type
      const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
      if (!validTypes.includes(file.type)) {
        setError('Vui lòng chọn file ảnh JPG hoặc PNG');
        return;
      }

      // Validate file size (max 10MB)
      if (file.size > 10 * 1024 * 1024) {
        setError('Kích thước file không được vượt quá 10MB');
        return;
      }

      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setResults(null);
      setError(null);
    }
  };

  const handleDiagnose = async () => {
    if (!selectedFile) {
      setError('Vui lòng chọn ảnh lá cà chua trước');
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('userId', userId);

    try {
      console.log('→ Sending diagnosis request...');
      const response = await axios.post('http://localhost:5000/api/tomato/diagnose', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      console.log('✓ Diagnosis completed:', response.data);
      setResults(response.data);

      // Check for warnings and show appropriate notifications
      const warnings = response.data.warnings || [];
      const isReliable = response.data.diagnosis?.isReliable !== false;
      const confidence = response.data.diagnosis?.confidence || 0;
      
      if (warnings.length > 0) {
        // Show warnings
        const criticalWarnings = warnings.filter(w => w.level === 'CRITICAL');
        const highWarnings = warnings.filter(w => w.level === 'HIGH');
        
        if (criticalWarnings.length > 0) {
          setTimeout(() => {
            alert(`⛔ CẢNH BÁO NGHIÊM TRỌNG\n\n${criticalWarnings[0].message}\n\n${criticalWarnings[0].details}\n\n${criticalWarnings[0].suggestion}`);
          }, 500);
        } else if (highWarnings.length > 0) {
          setTimeout(() => {
            alert(`⚠️ CẢNH BÁO\n\n${highWarnings[0].message}\n\n${highWarnings[0].details}\n\n${highWarnings[0].suggestion}`);
          }, 500);
        }
      } else if (isReliable && confidence > 80) {
        // Show success notification only if reliable and high confidence
        setTimeout(() => {
          alert(`✅ Chẩn đoán thành công!\n\nBệnh: ${response.data.diagnosis.diseaseNameVi}\nĐộ tin cậy: ${confidence.toFixed(1)}%`);
        }, 500);
      }
    } catch (err) {
      console.error('❌ Diagnosis error:', err);
      const errorMessage = err.response?.data?.error?.message || 
                          err.response?.data?.error || 
                          'Lỗi khi chẩn đoán. Vui lòng thử lại.';
      setError(errorMessage);
      alert(`❌ Lỗi: ${errorMessage}`);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    clearDiagnosis();
  };

  const handleViewHistory = () => {
    navigate('/tomato-history');
  };

  const getSeverityColor = (confidence, isReliable) => {
    if (!isReliable) return '#6c757d'; // Gray for unreliable
    if (confidence >= 80) return '#28a745'; // Green for high confidence
    if (confidence >= 60) return '#ffc107'; // Yellow for medium confidence
    return '#dc3545'; // Red for low confidence
  };

  const getSeverityLabel = (confidence, isReliable) => {
    if (!isReliable) return '⚠️ Độ tin cậy thấp - Cần xem xét';
    if (confidence >= 80) return '✅ Độ tin cậy cao';
    if (confidence >= 60) return '⚠️ Độ tin cậy trung bình';
    return '❌ Độ tin cậy thấp';
  };

  return (
    <div className="tomato-diagnose-container">
      <div className="tomato-diagnose-header">
        <h1>🍅 Chẩn Đoán Bệnh Cà Chua</h1>
        <p>Upload ảnh lá cà chua để phát hiện bệnh với AI</p>
      </div>

      <div className="tomato-diagnose-content">
        {/* Upload Section */}
        <div className="upload-section">
          <div className="upload-card">
            <h3>📤 Upload Ảnh Lá Cà Chua</h3>
            
            <div className="user-input">
              <label htmlFor="userId">User ID (tùy chọn):</label>
              <input
                type="text"
                id="userId"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                placeholder="Nhập user ID hoặc để 'anonymous'"
                className="user-id-input"
              />
            </div>

            <div className="file-input-wrapper">
              <input
                type="file"
                id="tomato-file"
                accept="image/jpeg,image/jpg,image/png"
                onChange={handleFileSelect}
                style={{ display: 'none' }}
              />
              <label htmlFor="tomato-file" className="file-input-label">
                {selectedFile ? selectedFile.name : 'Chọn ảnh lá cà chua (JPG, PNG, max 10MB)'}
              </label>
            </div>

            {preview && (
              <div className="preview-section">
                <img src={preview} alt="Preview" className="preview-image" />
              </div>
            )}

            <div className="action-buttons">
              <button
                onClick={handleDiagnose}
                disabled={!selectedFile || loading}
                className="btn-diagnose"
              >
                {loading ? '⏳ Đang phân tích...' : '🔍 Chẩn Đoán'}
              </button>
              <button
                onClick={handleClear}
                disabled={loading}
                className="btn-clear"
              >
                🗑️ Xóa
              </button>
              <button
                onClick={handleViewHistory}
                className="btn-history"
              >
                📋 Xem Lịch Sử
              </button>
            </div>

            {error && (
              <div className="error-message">
                ❌ {error}
              </div>
            )}
          </div>
        </div>

        {/* Results Section */}
        {results && (
          <div className="results-section">
            {/* Warnings Section - Show first if present */}
            {results.warnings && results.warnings.length > 0 && (
              <div className="warnings-section">
                {results.warnings.map((warning, index) => (
                  <div 
                    key={index} 
                    className={`warning-card warning-${warning.level?.toLowerCase() || 'medium'}`}
                  >
                    <div className="warning-header">
                      <span className="warning-icon">
                        {warning.level === 'CRITICAL' ? '⛔' : 
                         warning.level === 'HIGH' ? '⚠️' : 
                         warning.level === 'MEDIUM' ? '⚠️' : 'ℹ️'}
                      </span>
                      <h3>{warning.message}</h3>
                    </div>
                    <p className="warning-details">{warning.details}</p>
                    {warning.suggestion && (
                      <div className="warning-suggestion">
                        <strong>💡 Khuyến nghị:</strong>
                        <pre>{warning.suggestion}</pre>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Diagnosis Summary */}
            <div 
              className="diagnosis-banner"
              style={{ backgroundColor: getSeverityColor(
                results.diagnosis.confidence, 
                results.diagnosis.isReliable
              ) }}
            >
              <h2>{results.diagnosis.diseaseNameVi}</h2>
              <p className="disease-name-en">{results.diagnosis.diseaseNameEn}</p>
              <p className="confidence">
                Độ tin cậy: {results.diagnosis.confidence.toFixed(1)}%
                {results.diagnosis.rawConfidence && results.diagnosis.rawConfidence !== results.diagnosis.confidence && (
                  <span className="raw-confidence"> (gốc: {results.diagnosis.rawConfidence.toFixed(1)}%)</span>
                )}
              </p>
              <p className="severity-label">
                {getSeverityLabel(results.diagnosis.confidence, results.diagnosis.isReliable)}
              </p>
              {!results.diagnosis.isReliable && (
                <p className="unreliable-warning">
                  ⚠️ Kết quả này có thể không chính xác. Vui lòng tham khảo chuyên gia.
                </p>
              )}
            </div>

            {/* Top 3 Predictions */}
            <div className="predictions-card">
              <h3>📊 Top 3 Dự Đoán</h3>
              <div className="predictions-list">
                {results.diagnosis.top3Predictions.map((pred, index) => (
                  <div key={index} className="prediction-item">
                    <div className="prediction-rank">#{index + 1}</div>
                    <div className="prediction-info">
                      <div className="prediction-name">{pred.name_vi}</div>
                      <div className="prediction-name-en">{pred.name_en}</div>
                    </div>
                    <div className="prediction-confidence">
                      <div className="confidence-bar">
                        <div 
                          className="confidence-fill"
                          style={{ width: `${pred.confidence}%` }}
                        ></div>
                      </div>
                      <span className="confidence-text">{pred.confidence.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Heatmap Visualization */}
            {(results.overlay || results.heatmap) && (
              <div className="heatmap-card">
                <h3>🔥 Grad-CAM Overlay - Vùng Quan Trọng</h3>
                <p className="heatmap-description">
                  Ảnh gốc được phủ lớp heatmap để hiển thị vùng trên lá mà AI tập trung khi đưa ra chẩn đoán
                </p>
                <div className="heatmap-image">
                  <img 
                    src={`http://localhost:5000${results.overlay || results.heatmap}`} 
                    alt="Grad-CAM Overlay" 
                  />
                </div>
              </div>
            )}

            {/* Treatment Recommendations */}
            {results.recommendation && (
              <div className="recommendation-card">
                <h3>💊 Khuyến Nghị Điều Trị</h3>
                
                <div className="recommendation-section">
                  <h4>🔍 Triệu Chứng</h4>
                  <p>{results.recommendation.symptoms}</p>
                </div>

                <div className="recommendation-section">
                  <h4>🦠 Nguyên Nhân</h4>
                  <p>{results.recommendation.cause}</p>
                </div>

                <div className="recommendation-section">
                  <h4>💉 Cách Điều Trị</h4>
                  <p>{results.recommendation.treatment}</p>
                </div>

                <div className="recommendation-section">
                  <h4>🛡️ Phòng Ngừa</h4>
                  <p>{results.recommendation.prevention}</p>
                </div>
              </div>
            )}

            {/* Performance Info */}
            {results.performance && (
              <div className="performance-card">
                <h3>⚡ Hiệu Suất & Độ Tin Cậy</h3>
                <div className="performance-stats">
                  <div className="stat-item">
                    <span className="stat-label">Thời gian ML processing:</span>
                    <span className="stat-value">{results.performance.processing_time_s?.toFixed(2)}s</span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Tổng thời gian:</span>
                    <span className="stat-value">{results.performance.total_time_ms}ms</span>
                  </div>
                  {results.oodDetection && (
                    <>
                      <div className="stat-item">
                        <span className="stat-label">OOD Detection:</span>
                        <span className="stat-value">
                          {results.oodDetection.action} 
                          ({results.oodDetection.confidenceLevel})
                        </span>
                      </div>
                      <div className="stat-item">
                        <span className="stat-label">OOD Score:</span>
                        <span className="stat-value">{((results.oodDetection.oodScore || results.oodDetection.ood_score || 0) * 100).toFixed(1)}%</span>
                      </div>
                    </>
                  )}
                  {results.qualityCheck && (
                    <>
                      <div className="stat-item">
                        <span className="stat-label">Chất lượng ảnh:</span>
                        <span className="stat-value">{results.qualityCheck.overallQuality || results.qualityCheck.overall_quality}</span>
                      </div>
                      <div className="stat-item">
                        <span className="stat-label">Quality Score:</span>
                        <span className="stat-value">{((results.qualityCheck.qualityScore || results.qualityCheck.quality_score || 0) * 100).toFixed(1)}%</span>
                      </div>
                    </>
                  )}
                  {results.calibration && (
                    <div className="stat-item">
                      <span className="stat-label">Confidence Adjustment:</span>
                      <span className="stat-value">{(results.calibration.totalAdjustment * 100).toFixed(1)}%</span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Diagnosis ID */}
            {results.diagnosisId && (
              <div className="diagnosis-id">
                <small>Diagnosis ID: {results.diagnosisId}</small>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default TomatoDiagnose;
