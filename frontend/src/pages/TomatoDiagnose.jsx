import React, { useState } from 'react';
import { useDiagnosis } from '../contexts/DiagnosisContext';
import { useAuth } from '../contexts/AuthContext';
import api from '../services/api';
import './TomatoDiagnose.css';

const TomatoDiagnose = () => {
  const { user, isAuthenticated } = useAuth();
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

  const [isDragging, setIsDragging] = useState(false);
  const userId = isAuthenticated && user?._id ? user._id : 'anonymous';

  const selectFile = (file) => {
    if (!file) return;

    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    if (!validTypes.includes(file.type)) {
      setError('Vui lòng chọn file JPG hoặc PNG.');
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError('Kích thước file tối đa 10MB.');
      return;
    }

    if (preview) URL.revokeObjectURL(preview);
    setSelectedFile(file);
    setPreview(URL.createObjectURL(file));
    setResults(null);
    setError(null);
  };

  const handleFileSelect = (e) => {
    selectFile(e.target.files[0]);
    e.target.value = '';
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (!loading) selectFile(event.dataTransfer.files[0]);
  };

  const handleDiagnose = async () => {
    if (!selectedFile) {
      setError('Vui lòng chọn ảnh trước khi chẩn đoán.');
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('userId', userId);

    try {
      const response = await api.post('/api/tomato/diagnose', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      setResults(response.data);

      const warnings = response.data?.warnings || [];
      const confidence = response.data?.diagnosis?.confidence || 0;
      const isReliable = response.data?.diagnosis?.isReliable !== false;

      if (warnings.length > 0) {
        const highOrCritical = warnings.find(
          (w) => w.level === 'CRITICAL' || w.level === 'HIGH'
        );
        if (highOrCritical) {
          const msg = [
            highOrCritical.message || 'Cảnh báo chất lượng kết quả',
            highOrCritical.details || '',
            highOrCritical.suggestion || '',
          ]
            .filter(Boolean)
            .join('\n\n');
          setTimeout(() => alert(msg), 250);
        }
      } else if (isReliable && confidence > 80) {
        const msg = `Chẩn đoán hoàn tất.\nBệnh: ${response.data.diagnosis.diseaseNameVi}`;
        setTimeout(() => alert(msg), 250);
      }
    } catch (err) {
      const errorMessage =
        err.data?.error?.message ||
        err.data?.details ||
        err.data?.error ||
        err.response?.data?.error?.message ||
        err.response?.data?.error ||
        'Không thể chẩn đoán, vui lòng thử lại.';
      setError(errorMessage);
      alert(errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    if (preview) URL.revokeObjectURL(preview);
    clearDiagnosis();
  };
  const formatFileSize = (bytes) => {
    if (!bytes) return '0 KB';
    return bytes >= 1024 * 1024
      ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
      : `${Math.ceil(bytes / 1024)} KB`;
  };

  const getSeverityColor = (confidence, isReliable) => {
    if (!isReliable) return '#525f6b';
    if (confidence >= 80) return '#1f7a4d';
    if (confidence >= 60) return '#9a6b11';
    return '#9b2c2c';
  };

  const normalizeSeverity = (value) => {
    if (!value || value.severity === 'unknown') return null;

    const affectedPercentage =
      typeof value.affectedPercentage === 'number'
        ? value.affectedPercentage
        : (typeof value.affected_percentage === 'number' ? value.affected_percentage : 0);

    return {
      label: value.severityVi || value.severity_vi || value.severityEn || value.severity_en || value.severity,
      level: value.severityLevel ?? value.severity_level ?? -1,
      color: value.severityColor || value.severity_color || '#6b7280',
      affectedPercentage: Math.max(0, Math.min(100, affectedPercentage)),
    };
  };

  const severity = normalizeSeverity(results?.severity || results?.diagnosis?.severity);

  return (
    <div className="tomato-diagnose-container">
      <div className="tomato-diagnose-header">
        <h1>Chẩn Đoán Bệnh Cà Chua</h1>
        <p>Phát hiện bệnh và xác định vùng biểu hiện trên lá bằng mô hình YOLOv8.</p>
      </div>

      <div className={`tomato-diagnose-content ${results ? 'has-results' : 'is-empty'}`}>
        <div className="upload-section">
          <div className="upload-card">
            <div className="upload-card-heading">
              <span className="upload-step">01</span>
              <div>
                <h3>Chọn ảnh lá cà chua</h3>
                <p>Ảnh cận cảnh, đủ sáng sẽ cho kết quả tốt hơn.</p>
              </div>
            </div>

            <div
              className={`file-input-wrapper ${isDragging ? 'is-dragging' : ''} ${preview ? 'has-preview' : ''}`}
              onDragEnter={(event) => {
                event.preventDefault();
                if (!loading) setIsDragging(true);
              }}
              onDragOver={(event) => event.preventDefault()}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
            >
              <input
                type="file"
                id="tomato-file"
                accept="image/jpeg,image/jpg,image/png"
                onChange={handleFileSelect}
                disabled={loading}
                style={{ display: 'none' }}
              />
              <label
                htmlFor="tomato-file"
                className="file-input-label"
                title={selectedFile ? selectedFile.name : 'Chọn ảnh lá cà chua'}
              >
                {preview ? (
                  <img src={preview} alt="Ảnh lá cà chua đã chọn" className="preview-image" />
                ) : (
                  <span className="upload-placeholder">
                    <span className="upload-placeholder-icon" aria-hidden="true">+</span>
                    <strong>Kéo thả ảnh vào đây</strong>
                    <span>hoặc nhấn để chọn từ thiết bị</span>
                    <small>JPG, JPEG hoặc PNG · Tối đa 10 MB</small>
                  </span>
                )}
              </label>
            </div>

            {selectedFile && (
              <div className="selected-file-info">
                <div>
                  <strong>{selectedFile.name}</strong>
                  <span>{formatFileSize(selectedFile.size)} · Sẵn sàng phân tích</span>
                </div>
                <label htmlFor="tomato-file" className="btn-replace">Thay ảnh</label>
              </div>
            )}

            <div className="action-buttons">
              <button onClick={handleDiagnose} disabled={!selectedFile || loading} className="btn-diagnose">
                {loading && <span className="button-spinner" aria-hidden="true" />}
                {loading ? 'Đang phân tích...' : 'Chẩn đoán bệnh'}
              </button>
              <button onClick={handleClear} disabled={loading || !selectedFile} className="btn-clear">
                Xóa ảnh
              </button>
            </div>

            {error && <div className="error-message">{error}</div>}
          </div>
        </div>

        {!results && (
          <section className="diagnose-guide" aria-label="Hướng dẫn chẩn đoán">
            <div className="guide-badge">YOLOv8 · 10 lớp</div>
            <h2>Ba bước để có kết quả rõ ràng</h2>
            <div className="guide-steps">
              <div className="guide-step">
                <span>1</span>
                <div><strong>Chụp cận cảnh</strong><p>Đặt lá ở trung tâm và hạn chế nền phức tạp.</p></div>
              </div>
              <div className="guide-step">
                <span>2</span>
                <div><strong>Kiểm tra ánh sáng</strong><p>Tránh ảnh quá tối, bị rung hoặc mất nét.</p></div>
              </div>
              <div className="guide-step">
                <span>3</span>
                <div><strong>Nhận kết quả</strong><p>Xem loại bệnh, vùng phát hiện và khuyến nghị tham khảo.</p></div>
              </div>
            </div>
            <p className="screening-note">Kết quả dùng để hỗ trợ sàng lọc, không thay thế kết luận của chuyên gia.</p>
          </section>
        )}

        {results && (
          <div className="results-section fade-in">
            {results.warnings && results.warnings.length > 0 && (
              <div className="warnings-section">
                {results.warnings.map((warning, index) => (
                  <div
                    key={index}
                    className={`warning-card warning-${(warning.level || 'medium').toLowerCase()}`}
                  >
                    <div className="warning-header">
                      <span className="warning-icon">!</span>
                      <h3>{warning.message}</h3>
                    </div>
                    <p className="warning-details">{warning.details}</p>
                    {warning.suggestion && (
                      <div className="warning-suggestion">
                        <strong>Khuyến nghị:</strong>
                        <pre>{warning.suggestion}</pre>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div
              className="diagnosis-banner"
              style={{ backgroundColor: getSeverityColor(results.diagnosis.confidence, results.diagnosis.isReliable) }}
            >
              <h2>{results.diagnosis.diseaseNameVi}</h2>
              <p className="disease-name-en">{results.diagnosis.diseaseNameEn}</p>
              {/* Ẩn độ tin cậy
              <p className="confidence">
                Độ tin cậy: {results.diagnosis.confidence.toFixed(1)}%
                {results.diagnosis.rawConfidence &&
                  results.diagnosis.rawConfidence !== results.diagnosis.confidence && (
                    <span className="raw-confidence">
                      {' '}
                      (gốc: {results.diagnosis.rawConfidence.toFixed(1)}%)
                    </span>
                  )}
              </p>
              <p className="severity-label">
                {getSeverityLabel(results.diagnosis.confidence, results.diagnosis.isReliable)}
              </p>
              */}
              {!results.diagnosis.isReliable && (
                <p className="unreliable-warning">
                  Kết quả này có thể không chính xác. Nên kiểm tra bổ sung trước khi quyết định.
                </p>
              )}
            </div>

            {severity && (
              <div className="severity-card">
                <div className="severity-card-header">
                  <div>
                    <h3>Mức Độ Bệnh</h3>
                    <p>Ước tính từ diện tích các vùng bệnh được phát hiện.</p>
                  </div>
                  <span className="severity-pill" style={{ backgroundColor: severity.color }}>
                    {severity.label}
                  </span>
                </div>
                <div className="severity-meter progress-modern">
                  <div
                    className="severity-meter-fill progress-modern-bar"
                    style={{ width: `${severity.affectedPercentage}%`, backgroundColor: severity.color }}
                  />
                </div>
                <div className="severity-card-footer">
                  <span>Vùng ảnh hưởng</span>
                  <strong>{severity.affectedPercentage.toFixed(1)}%</strong>
                </div>
              </div>
            )}

            <div className="predictions-card">
              <h3>Top 3 Dự Đoán</h3>
              <div className="predictions-list">
                {results.diagnosis.top3Predictions.map((pred, index) => (
                  <div key={index} className="prediction-item">
                    <div className="prediction-rank">#{index + 1}</div>
                    <div className="prediction-info">
                      <div className="prediction-name">{pred.name_vi || pred.nameVi || pred.class}</div>
                      <div className="prediction-name-en">{pred.name_en || pred.nameEn || pred.class}</div>
                    </div>
                    <div className="prediction-confidence">
                      <div className="confidence-bar">
                        <div className="confidence-fill" style={{ width: `${pred.confidence}%` }} />
                      </div>
                      <span className="confidence-text">{pred.confidence.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {(results.overlay || results.heatmap) && (
              <div className="heatmap-card">
                <h3>Vùng Bệnh Được Phát Hiện</h3>
                <p className="heatmap-description">
                  Vùng màu đánh dấu các pixel bất thường mà mô hình tập trung trên lá.
                </p>
                <div className="heatmap-image">
                  <img src={`${api.defaults.baseURL}${results.overlay || results.heatmap}`} alt="Vùng bệnh được phát hiện" />
                </div>
              </div>
            )}

            {results.recommendation && (
              <div className="recommendation-card">
                <h3>Khuyến Nghị Điều Trị</h3>

                <div className="recommendation-section">
                  <h4>Triệu Chứng</h4>
                  <p>{results.recommendation.symptoms}</p>
                </div>

                <div className="recommendation-section">
                  <h4>Nguyên Nhân</h4>
                  <p>{results.recommendation.cause}</p>
                </div>

                <div className="recommendation-section">
                  <h4>Cách Điều Trị</h4>
                  <p>{results.recommendation.treatment}</p>
                </div>

                <div className="recommendation-section">
                  <h4>Phòng Ngừa</h4>
                  <p>{results.recommendation.prevention}</p>
                </div>
              </div>
            )}

            {results.performance && (
              <div className="performance-card">
                <h3>Hiệu Suất và Độ Tin Cậy</h3>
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
                        <span className="stat-label">OOD detection:</span>
                        <span className="stat-value">
                          {results.oodDetection.action} ({results.oodDetection.confidenceLevel})
                        </span>
                      </div>
                      <div className="stat-item">
                        <span className="stat-label">OOD score:</span>
                        <span className="stat-value">
                          {((results.oodDetection.oodScore || results.oodDetection.ood_score || 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                  {results.qualityCheck && (
                    <>
                      <div className="stat-item">
                        <span className="stat-label">Chất lượng ảnh:</span>
                        <span className="stat-value">
                          {results.qualityCheck.overallQuality || results.qualityCheck.overall_quality}
                        </span>
                      </div>
                      <div className="stat-item">
                        <span className="stat-label">Quality score:</span>
                        <span className="stat-value">
                          {((results.qualityCheck.qualityScore || results.qualityCheck.quality_score || 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                  {results.calibration && (
                    <div className="stat-item">
                      <span className="stat-label">Confidence adjustment:</span>
                      <span className="stat-value">{(results.calibration.totalAdjustment * 100).toFixed(1)}%</span>
                    </div>
                  )}
                </div>
              </div>
            )}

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
