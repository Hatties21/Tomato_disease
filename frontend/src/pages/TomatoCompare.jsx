import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import api from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import './TomatoCompare.css';

const diseaseLabelsVi = {
  Bacterial_Spot: 'Đốm Vi Khuẩn',
  Early_Blight: 'Bệnh Héo Sớm',
  Late_Blight: 'Bệnh Héo Muộn',
  Leaf_Mold: 'Nấm Lá',
  Septoria_Leaf_Spot: 'Đốm Lá Septoria',
  Spider_Mites: 'Nhện Đỏ',
  Target_Spot: 'Đốm Mục Tiêu',
  Yellow_Leaf_Curl_Virus: 'Virus Xoăn Lá Vàng',
  Mosaic_Virus: 'Virus Khảm',
  Healthy: 'Khỏe Mạnh',
};

const placeholderImage =
  'data:image/svg+xml;utf8,' +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="220" viewBox="0 0 320 220"><rect fill="#f3f4f6" width="320" height="220"/><text x="50%" y="50%" text-anchor="middle" fill="#6b7280" font-family="Arial, sans-serif" font-size="16" dy=".3em">Không có ảnh</text></svg>'
  );

const getErrorMessage = (err, fallback) => (
  err?.data?.error?.message ||
  err?.data?.message ||
  err?.response?.data?.error?.message ||
  err?.message ||
  fallback
);

const buildImageUrl = (path) => {
  if (!path) return null;
  if (/^https?:\/\//i.test(path) || path.startsWith('data:')) return path;
  return `${api.defaults.baseURL}${path}`;
};

const formatDate = (dateString) => {
  if (!dateString) return 'Không rõ thời gian';

  return new Date(dateString).toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
};

const TomatoCompare = () => {
  const { user, isAuthenticated, loading: authLoading } = useAuth();
  const userId = useMemo(
    () => (isAuthenticated && user?._id ? user._id : ''),
    [isAuthenticated, user]
  );

  const [history, setHistory] = useState([]);
  const [selected, setSelected] = useState([]);
  const [compareData, setCompareData] = useState([]);
  const [loading, setLoading] = useState(false);
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const [detailError, setDetailError] = useState('');
  const [showPicker, setShowPicker] = useState(true);

  useEffect(() => {
    if (authLoading) return;

    if (!isAuthenticated || !userId) {
      setHistory([]);
      setSelected([]);
      setCompareData([]);
      setLoading(false);
      return;
    }

    fetchHistory(userId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [authLoading, isAuthenticated, userId]);

  const fetchHistory = async (activeUserId = userId) => {
    if (!activeUserId) return;

    setLoading(true);
    setHistoryError('');
    try {
      const res = await api.get(`/api/tomato/history/${activeUserId}`, {
        params: { page: 1, limit: 50 },
      });
      setHistory(res.data.data || []);
    } catch (err) {
      console.error('Error fetching history:', err);
      setHistoryError(getErrorMessage(err, 'Không thể tải lịch sử chẩn đoán.'));
    } finally {
      setLoading(false);
    }
  };

  const toggleSelect = (item) => {
    setDetailError('');
    setSelected((prev) => {
      const exists = prev.find((s) => s._id === item._id);
      if (exists) return prev.filter((s) => s._id !== item._id);
      if (prev.length >= 3) return prev;
      return [...prev, item];
    });
  };

  const isSelected = (id) => selected.some((s) => s._id === id);

  const handleCompare = async () => {
    if (selected.length < 2 || !userId) return;

    setLoadingDetails(true);
    setDetailError('');
    try {
      const details = await Promise.all(
        selected.map((item) =>
          api
            .get(`/api/tomato/diagnosis/${item._id}`, {
              params: { userId },
            })
            .then((res) => {
              const diagnosis = res.data.data || res.data.diagnosis;
              if (!diagnosis) throw new Error('Không tìm thấy dữ liệu chẩn đoán.');
              return diagnosis;
            })
        )
      );

      setCompareData(details);
      setShowPicker(false);
    } catch (err) {
      console.error('Error fetching details:', err);
      setCompareData([]);
      setShowPicker(true);
      setDetailError(getErrorMessage(
        err,
        'Không thể tải chi tiết chẩn đoán. Vui lòng thử lại.'
      ));
    } finally {
      setLoadingDetails(false);
    }
  };

  const handleReset = () => {
    setSelected([]);
    setCompareData([]);
    setDetailError('');
    setShowPicker(true);
  };

  if (authLoading) {
    return (
      <div className="compare-container">
        <div className="loading-state">
          <div className="spinner" />
          <p>Đang kiểm tra đăng nhập...</p>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return (
      <div className="compare-container">
        <div className="compare-header">
          <h1>So Sánh Chẩn Đoán</h1>
          <p>Chọn 2-3 kết quả để so sánh cạnh nhau trước/sau điều trị hoặc giữa nhiều mẫu.</p>
        </div>
        <div className="auth-prompt">
          <p>Vui lòng đăng nhập để sử dụng tính năng so sánh.</p>
          <p>Khi chưa đăng nhập, kết quả chẩn đoán không được lưu nên không có dữ liệu để so sánh.</p>
          <Link to="/login" className="btn-prompt-login">Đăng nhập</Link>
          <Link to="/register" className="btn-prompt-register">Đăng ký tài khoản</Link>
        </div>
      </div>
    );
  }

  return (
    <div className="compare-container">
      <div className="compare-header">
        <h1>So Sánh Chẩn Đoán</h1>
        <p>Chọn 2-3 kết quả để so sánh cạnh nhau trước/sau điều trị hoặc giữa nhiều mẫu.</p>
      </div>

      {showPicker && (
        <div className="picker-section">
          <div className="picker-controls">
            <div className="selected-count">
              Đã chọn: <strong>{selected.length}/3</strong>
            </div>
            <button
              onClick={handleCompare}
              disabled={selected.length < 2 || loadingDetails}
              className="btn-compare"
            >
              {loadingDetails ? 'Đang tải...' : `So sánh (${selected.length})`}
            </button>
          </div>

          {historyError && (
            <div className="compare-error">
              <p>{historyError}</p>
              <button onClick={() => fetchHistory()} className="btn-back">
                Thử lại
              </button>
            </div>
          )}

          {detailError && (
            <div className="compare-error">
              <p>{detailError}</p>
            </div>
          )}

          {loading ? (
            <div className="loading-state">
              <div className="spinner" />
              <p>Đang tải...</p>
            </div>
          ) : !historyError && history.length === 0 ? (
            <div className="empty-state">
              <p>Không có dữ liệu lịch sử để so sánh.</p>
            </div>
          ) : !historyError ? (
            <div className="picker-grid">
              {history.map((item) => (
                <div
                  key={item._id}
                  className={`picker-item ${isSelected(item._id) ? 'selected' : ''}`}
                  onClick={() => toggleSelect(item)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      toggleSelect(item);
                    }
                  }}
                >
                  <div className="picker-item-check">
                    {isSelected(item._id) ? '✓' : ''}
                  </div>
                  <div className="picker-item-info">
                    <div className="picker-disease">
                      {diseaseLabelsVi[item.diseaseClass] || item.diseaseClass}
                    </div>
                    <div className="picker-meta">
                      <span className="picker-date">{formatDate(item.timestamp)}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      )}

      {loadingDetails && !showPicker && (
        <div className="loading-state">
          <div className="spinner" />
          <p>Đang tải chi tiết...</p>
        </div>
      )}

      {!showPicker && compareData.length > 0 && (
        <div className="compare-view">
          <div className="compare-toolbar">
            <button onClick={handleReset} className="btn-back">
              ← Chọn lại
            </button>
          </div>

          <div className={`compare-grid cols-${compareData.length}`}>
            {compareData.map((diag, idx) => {
              const originalImageUrl = buildImageUrl(diag.originalImagePath) || placeholderImage;
              const heatmapImageUrl = buildImageUrl(diag.overlayImagePath || diag.heatmapImagePath);

              return (
                <div key={diag._id || idx} className="compare-card">
                  <div className="compare-card-header">
                    <span className="compare-index">#{idx + 1}</span>
                    <span className="compare-date">{formatDate(diag.timestamp)}</span>
                  </div>

                  <div className="compare-image-section">
                    <h4>Ảnh gốc</h4>
                    <div className="compare-image-wrapper">
                      <img
                        src={originalImageUrl}
                        alt="Ảnh gốc"
                        onError={(event) => {
                          event.currentTarget.src = placeholderImage;
                        }}
                      />
                    </div>
                  </div>

                  {heatmapImageUrl && (
                    <div className="compare-image-section">
                      <h4>Grad-CAM</h4>
                      <div className="compare-image-wrapper">
                        <img
                          src={heatmapImageUrl}
                          alt="Grad-CAM"
                          onError={(event) => {
                            event.currentTarget.src = placeholderImage;
                          }}
                        />
                      </div>
                    </div>
                  )}

                  <div className="compare-results">
                    <div className="compare-disease-name">
                      {diseaseLabelsVi[diag.diseaseClass] || diag.diseaseClass}
                    </div>
                    <div className="compare-disease-en">{diag.diseaseClass}</div>

                    {diag.isReliable !== undefined && (
                      <div className="compare-meta-row">
                        <span>Đáng tin:</span>
                        <span className={diag.isReliable ? 'reliable-yes' : 'reliable-no'}>
                          {diag.isReliable ? 'Có' : 'Không'}
                        </span>
                      </div>
                    )}

                    {diag.processingTime && (
                      <div className="compare-meta-row">
                        <span>Xử lý:</span>
                        <span>{diag.processingTime}ms</span>
                      </div>
                    )}

                    {diag.top3Predictions && diag.top3Predictions.length > 0 && (
                      <div className="compare-top3">
                        <h5>Top 3 dự đoán</h5>
                        {diag.top3Predictions.map((pred, i) => (
                          <div key={`${pred.class || pred.nameVi || 'prediction'}-${i}`} className="top3-row">
                            <span>{pred.nameVi || diseaseLabelsVi[pred.class] || pred.class}</span>
                            <span className="top3-conf">{pred.confidence?.toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    )}

                    {diag.severity && diag.severity.severity !== 'unknown' && (
                      <div className="compare-severity">
                        <span
                          className="severity-badge"
                          style={{ backgroundColor: diag.severity.severityColor || '#6b7280' }}
                        >
                          {diag.severity.severityVi || diag.severity.severity}
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

export default TomatoCompare;
