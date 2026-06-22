import React, { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import api from '../services/api';
import './TomatoBatchDiagnose.css';

const MAX_FILES = 10;
const MAX_FILE_SIZE = 10 * 1024 * 1024;
const VALID_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];

const TomatoBatchDiagnose = () => {
  const navigate = useNavigate();
  const { user, isAuthenticated } = useAuth();
  const [files, setFiles] = useState([]);
  const [previews, setPreviews] = useState([]);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [selectedResult, setSelectedResult] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  const userId = isAuthenticated && user?._id ? user._id : 'anonymous';

  useEffect(() => {
    return () => {
      previews.forEach((preview) => URL.revokeObjectURL(preview.url));
    };
  }, [previews]);

  const summaryText = useMemo(() => {
    if (!results?.summary) return null;
    const { total, successful, failed } = results.summary;
    return `${successful}/${total} ảnh thành công${failed ? `, ${failed} lỗi` : ''}`;
  }, [results]);

  const addFiles = (fileList) => {
    const incoming = Array.from(fileList || []);
    if (!incoming.length) return;

    setError(null);

    const availableSlots = MAX_FILES - files.length;
    if (availableSlots <= 0) {
      setError(`Tối đa ${MAX_FILES} ảnh mỗi lần chẩn đoán.`);
      return;
    }

    const accepted = [];
    const rejected = [];

    incoming.slice(0, availableSlots).forEach((file) => {
      if (!VALID_TYPES.includes(file.type)) {
        rejected.push(`${file.name}: định dạng không hợp lệ`);
        return;
      }

      if (file.size > MAX_FILE_SIZE) {
        rejected.push(`${file.name}: vượt quá 10MB`);
        return;
      }

      accepted.push(file);
    });

    if (incoming.length > availableSlots) {
      rejected.push(`Chỉ thêm được ${availableSlots} ảnh nữa.`);
    }

    if (rejected.length) {
      setError(rejected.join('\n'));
    }

    if (!accepted.length) return;

    setFiles((current) => [...current, ...accepted]);
    setPreviews((current) => [
      ...current,
      ...accepted.map((file) => ({
        name: file.name,
        url: URL.createObjectURL(file),
      })),
    ]);
    setResults(null);
  };

  const removeFile = (index) => {
    URL.revokeObjectURL(previews[index].url);
    setFiles((current) => current.filter((_, itemIndex) => itemIndex !== index));
    setPreviews((current) => current.filter((_, itemIndex) => itemIndex !== index));
    setResults(null);
  };

  const clearAll = () => {
    previews.forEach((preview) => URL.revokeObjectURL(preview.url));
    setFiles([]);
    setPreviews([]);
    setResults(null);
    setSelectedResult(null);
    setError(null);
  };

  const diagnoseBatch = async () => {
    if (!files.length) {
      setError('Vui lòng chọn ít nhất 1 ảnh.');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);

    const formData = new FormData();
    files.forEach((file) => formData.append('images', file));
    formData.append('userId', userId);

    try {
      const response = await api.post('/api/tomato/diagnose-batch', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 180000,
      });
      setResults(response.data);
    } catch (err) {
      const message =
        err.data?.error?.message ||
        err.data?.error ||
        err.response?.data?.error?.message ||
        err.message ||
        'Không thể chẩn đoán hàng loạt, vui lòng thử lại.';
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const getPreviewForResult = (result) => {
    const preview = previews[result.index];
    return preview?.url || null;
  };

  const getDiseaseLabel = (result) => {
    const diagnosis = result?.data?.diagnosis;
    return diagnosis?.diseaseNameVi || diagnosis?.diseaseClass || 'Không xác định';
  };

  return (
    <div className="batch-diagnose-container">
      <div className="batch-diagnose-header">
        <div>
          <h1>Chẩn Đoán Hàng Loạt</h1>
          <p>Phân tích đồng thời tối đa 10 ảnh lá cà chua bằng mô hình YOLOv8.</p>
        </div>
        <div className="batch-tabs">
          <button type="button" onClick={() => navigate('/tomato-diagnose')}>
            Đơn lẻ
          </button>
          <button type="button" className="active">
            Nhiều ảnh
          </button>
        </div>
      </div>

      <div className="batch-diagnose-layout">
        <aside className="batch-sidebar-panel">
          <label
            className={`batch-dropzone ${loading ? 'disabled' : ''} ${isDragging ? 'is-dragging' : ''}`}
            onDragEnter={(event) => {
              event.preventDefault();
              if (!loading) setIsDragging(true);
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setIsDragging(false);
              if (!loading) addFiles(event.dataTransfer.files);
            }}
          >
            <input
              type="file"
              accept="image/jpeg,image/jpg,image/png"
              multiple
              disabled={loading}
              onChange={(event) => {
                addFiles(event.target.files);
                event.target.value = '';
              }}
            />
            <span className="batch-dropzone-icon" aria-hidden="true">+</span>
            <strong>Kéo thả nhiều ảnh vào đây</strong>
            <span>hoặc nhấn để chọn từ thiết bị</span>
            <small>JPG, JPEG hoặc PNG · Tối đa 10 MB mỗi ảnh</small>
          </label>

          <div className="batch-selection-heading">
            <div>
              <strong>Ảnh đã chọn</strong>
              <span>{files.length}/{MAX_FILES}</span>
            </div>
            <div className="batch-capacity" aria-hidden="true">
              <span style={{ width: `${(files.length / MAX_FILES) * 100}%` }} />
            </div>
          </div>

          <div className="batch-thumb-grid">
            {previews.map((preview, index) => (
              <div key={`${preview.name}-${index}`} className="batch-thumb">
                <img src={preview.url} alt={preview.name} />
                <button type="button" disabled={loading} onClick={() => removeFile(index)}>
                  Xóa
                </button>
              </div>
            ))}
          </div>

          <div className="batch-actions">
            <button type="button" className="batch-primary" disabled={!files.length || loading} onClick={diagnoseBatch}>
              {loading && <span className="button-spinner" aria-hidden="true" />}
              {loading ? 'Đang chẩn đoán...' : `Chẩn đoán ${files.length || ''} ảnh`}
            </button>
            <button type="button" disabled={loading || !files.length} onClick={clearAll}>
              Xóa hết
            </button>
          </div>

          {loading && (
            <div className="batch-progress">
              <div className="batch-progress-bar" />
              <span>Đang gửi và xử lý batch...</span>
            </div>
          )}

          {error && <pre className="batch-error">{error}</pre>}
        </aside>

        <main className="batch-results-panel">
          {!results && !loading && (
            <div className="batch-empty-state">
              <div className="batch-empty-visual" aria-hidden="true">
                <span>01</span><span>02</span><span>03</span>
              </div>
              <span className="batch-empty-kicker">Xử lý hàng loạt</span>
              <h2>So sánh nhiều lá trong một lần chạy</h2>
              <p>Chọn từ 1 đến 10 ảnh. Hệ thống xử lý song song và vẫn trả kết quả cho các ảnh hợp lệ nếu một ảnh trong nhóm gặp lỗi.</p>
              <div className="batch-benefits">
                <span>Giới hạn 10 ảnh</span>
                <span>Kết quả từng ảnh</span>
                <span>Cho phép thành công một phần</span>
              </div>
            </div>
          )}

          {results && (
            <>
              <section className="batch-summary">
                <div>
                  <h2>{summaryText}</h2>
                  <p>Batch ID: {results.batchId}</p>
                </div>
                <div className="batch-summary-stats">
                  <span>{results.summary.processingTimeMs}ms</span>
                  <strong>{results.success ? 'Hoàn tất' : 'Không có ảnh thành công'}</strong>
                </div>
              </section>

              <section className="batch-result-grid">
                {results.results.map((result) => (
                  <button
                    key={`${result.filename}-${result.index}`}
                    type="button"
                    className={`batch-result-card ${result.status}`}
                    onClick={() => result.status === 'success' && setSelectedResult(result)}
                    disabled={result.status !== 'success'}
                  >
                    {getPreviewForResult(result) && (
                      <img src={getPreviewForResult(result)} alt={result.filename} />
                    )}
                    <div>
                      <span className="batch-result-status">
                        {result.status === 'success' ? 'Thành công' : 'Lỗi'}
                      </span>
                      <h3>{result.status === 'success' ? getDiseaseLabel(result) : result.error?.code}</h3>
                      <p>
                        {result.status === 'success'
                          ? `${Number(result.data?.diagnosis?.confidence || 0).toFixed(1)}%`
                          : result.error?.message}
                      </p>
                    </div>
                  </button>
                ))}
              </section>
            </>
          )}
        </main>
      </div>

      {selectedResult && (
        <div className="batch-modal" role="dialog" aria-modal="true">
          <div className="batch-modal-content">
            <button type="button" className="batch-modal-close" onClick={() => setSelectedResult(null)}>
              Đóng
            </button>
            <h2>{getDiseaseLabel(selectedResult)}</h2>
            <p className="batch-modal-subtitle">{selectedResult.filename}</p>

            <div className="batch-modal-images">
              {getPreviewForResult(selectedResult) && (
                <img src={getPreviewForResult(selectedResult)} alt={selectedResult.filename} />
              )}
              {(selectedResult.data?.overlay || selectedResult.data?.heatmap) && (
                <img
                  src={`${api.defaults.baseURL}${selectedResult.data.overlay || selectedResult.data.heatmap}`}
                  alt="Vùng bệnh được phát hiện"
                />
              )}
            </div>

            {selectedResult.data?.severity && (
              <div className="batch-detail-section">
                <h3>Mức độ bệnh</h3>
                <p>
                  {selectedResult.data.severity.severityVi || selectedResult.data.severity.severityEn}
                  {' '}
                  ({Number(selectedResult.data.severity.affectedPercentage || 0).toFixed(1)}%)
                </p>
              </div>
            )}

            {selectedResult.data?.recommendation && (
              <div className="batch-detail-section">
                <h3>Khuyến nghị</h3>
                <p>{selectedResult.data.recommendation.treatment}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default TomatoBatchDiagnose;
