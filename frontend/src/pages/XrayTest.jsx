import React, { useState } from 'react';
import axios from 'axios';
import XrayViewer from '../components/XrayViewer';
import FindingsList from '../components/FindingsList';
import './XrayTest.css';

const XrayTest = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setResults(null);
      setError(null);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError('Vui lòng chọn ảnh X-quang trước');
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('enable_heatmaps', 'true');
    formData.append('enable_triage', 'true');

    try {
      const response = await axios.post('http://localhost:5000/api/xray/detect', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      console.log('=== API Response ===');
      console.log('Full response:', response.data);
      console.log('Annotated image path:', response.data.annotated_image_path);
      console.log('Heatmaps:', response.data.heatmaps);
      console.log('Detections count:', response.data.detections?.length);
      console.log('===================');

      setResults(response.data);
    } catch (err) {
      console.error('Error analyzing X-ray:', err);
      setError(err.response?.data?.error || 'Lỗi khi phân tích ảnh X-quang');
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreview(null);
    setResults(null);
    setError(null);
  };

  const getTriageColor = (level) => {
    const colors = {
      critical: '#dc3545',
      urgent: '#ffc107',
      routine: '#28a745',
      normal: '#6c757d',
    };
    return colors[level] || '#6c757d';
  };

  const getTriageLabel = (level) => {
    const labels = {
      critical: '🔴 NGUY CẤP',
      urgent: '🟡 CẦN XỬ LÝ NHANH',
      routine: '🟢 THƯỜNG QUY',
      normal: '⚪ BÌNH THƯỜNG',
    };
    return labels[level] || level;
  };

  return (
    <div className="xray-test-container">
      <div className="xray-test-header">
        <h1>🔬 Test X-quang Phổi - Lung Detection</h1>
        <p>Upload ảnh X-quang để phát hiện bệnh phổi với bounding boxes và heatmap</p>
      </div>

      <div className="xray-test-content">
        {/* Upload Section */}
        <div className="upload-section">
          <div className="upload-card">
            <h3>📤 Upload Ảnh X-quang</h3>
            
            <div className="file-input-wrapper">
              <input
                type="file"
                id="xray-file"
                accept="image/*,.dcm"
                onChange={handleFileSelect}
                style={{ display: 'none' }}
              />
              <label htmlFor="xray-file" className="file-input-label">
                {selectedFile ? selectedFile.name : 'Chọn ảnh X-quang (PNG, JPG, DICOM)'}
              </label>
            </div>

            {preview && (
              <div className="preview-section">
                <img src={preview} alt="Preview" className="preview-image" />
              </div>
            )}

            <div className="action-buttons">
              <button
                onClick={handleAnalyze}
                disabled={!selectedFile || loading}
                className="btn-analyze"
              >
                {loading ? '⏳ Đang phân tích...' : '🔍 Phân Tích'}
              </button>
              <button
                onClick={handleClear}
                disabled={loading}
                className="btn-clear"
              >
                🗑️ Xóa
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
            {/* Triage Level */}
            <div 
              className="triage-banner"
              style={{ backgroundColor: getTriageColor(results.triage_level) }}
            >
              <h2>{getTriageLabel(results.triage_level)}</h2>
              <p>Mức độ ưu tiên: {results.triage_priority_score}/100</p>
            </div>

            {/* Findings Summary */}
            <div className="findings-summary">
              <h3>📊 Tóm Tắt Kết Quả</h3>
              <div className="summary-stats">
                <div className="stat-card">
                  <div className="stat-value">{results.detections?.length || 0}</div>
                  <div className="stat-label">Phát hiện</div>
                </div>
                <div className="stat-card">
                  <div className="stat-value">
                    {Object.keys(results.findings_summary || {}).length}
                  </div>
                  <div className="stat-label">Loại bệnh</div>
                </div>
                <div className="stat-card">
                  <div className="stat-value">
                    {results.performance?.inference_time_ms 
                      ? `${(results.performance.inference_time_ms / 1000).toFixed(1)}s`
                      : 'N/A'}
                  </div>
                  <div className="stat-label">Thời gian</div>
                </div>
              </div>
            </div>

            {/* Detections List */}
            {results.detections && results.detections.length > 0 ? (
              <FindingsList findings={results.detections} />
            ) : (
              <div className="no-findings">
                ✅ Không phát hiện bất thường
              </div>
            )}

            {/* X-ray Viewer with Annotations */}
            {results.detections && results.detections.length > 0 && (
              <div className="viewer-section">
                <h3>🖼️ Ảnh Có Chú Thích</h3>
                <XrayViewer
                  originalImage={preview}
                  annotatedImage={results.annotated_image_path ? `http://localhost:5000${results.annotated_image_path}` : null}
                  heatmaps={results.heatmaps}
                  detections={results.detections}
                />
              </div>
            )}

            {/* Detailed Results */}
            <div className="detailed-results">
              <h3>📋 Chi Tiết Kết Quả</h3>
              <div className="results-table">
                <table>
                  <thead>
                    <tr>
                      <th>Bệnh</th>
                      <th>Độ tin cậy</th>
                      <th>Vị trí (x, y, w, h)</th>
                      <th>Heatmap</th>
                    </tr>
                  </thead>
                  <tbody>
                    {results.detections?.map((detection, index) => (
                      <tr key={index}>
                        <td><strong>{detection.disease_name}</strong></td>
                        <td>
                          <span className="confidence-badge">
                            {(detection.confidence * 100).toFixed(1)}%
                          </span>
                        </td>
                        <td className="bbox-coords">
                          [{detection.bbox.join(', ')}]
                        </td>
                        <td>
                          {results.heatmaps?.[detection.disease_name] ? (
                            <a 
                              href={`http://localhost:5000${results.heatmaps[detection.disease_name]}`}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="heatmap-link"
                            >
                              🔥 Xem
                            </a>
                          ) : (
                            <span className="no-heatmap">-</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Performance Info */}
            {results.performance && (
              <div className="performance-info">
                <h4>⚡ Hiệu Suất</h4>
                <ul>
                  <li>Preprocessing: {results.performance.preprocessing_time_ms}ms</li>
                  <li>Inference: {results.performance.inference_time_ms}ms</li>
                  <li>Postprocessing: {results.performance.postprocessing_time_ms}ms</li>
                  <li>Total: {results.performance.total_time_ms}ms</li>
                </ul>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default XrayTest;
