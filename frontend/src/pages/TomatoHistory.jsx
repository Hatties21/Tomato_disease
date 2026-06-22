import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import api from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import './TomatoHistory.css';

const TomatoHistory = () => {
  const navigate = useNavigate();
  const { user, isAuthenticated, loading: authLoading } = useAuth();
  const userId = isAuthenticated && user?._id ? user._id : '';
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState('all');
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [totalItems, setTotalItems] = useState(0);

  const diseaseClasses = [
    'all',
    'Bacterial_Spot',
    'Early_Blight',
    'Late_Blight',
    'Leaf_Mold',
    'Septoria_Leaf_Spot',
    'Spider_Mites',
    'Target_Spot',
    'Yellow_Leaf_Curl_Virus',
    'Mosaic_Virus',
    'Healthy',
  ];

  const diseaseLabelsVi = {
    Bacterial_Spot: 'Đốm Vi Khuẩn',
    Early_Blight: 'Sương Mai Sớm',
    Late_Blight: 'Sương Mai Muộn',
    Leaf_Mold: 'Nấm Lá',
    Septoria_Leaf_Spot: 'Đốm Lá Septoria',
    Spider_Mites: 'Nhện Đỏ',
    Target_Spot: 'Đốm Mục Tiêu',
    Yellow_Leaf_Curl_Virus: 'Virus Xoăn Lá Vàng',
    Mosaic_Virus: 'Virus Khảm',
    Healthy: 'Khỏe Mạnh',
  };

  useEffect(() => {
    if (authLoading) return;

    if (!isAuthenticated || !userId) {
      setHistory([]);
      setError(null);
      setLoading(false);
      return;
    }

    fetchHistory(userId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [authLoading, isAuthenticated, userId, filter, page]);

  const fetchHistory = async (activeUserId = userId) => {
    if (!activeUserId) return;

    setLoading(true);
    setError(null);

    try {
      const params = { page, limit: 10 };
      if (filter !== 'all') params.diseaseClass = filter;

      const response = await api.get(`/api/tomato/history/${activeUserId}`, { params });

      setHistory(response.data.data || []);
      setTotalPages(response.data.pagination?.pages || 1);
      setTotalItems(response.data.pagination?.total || 0);
    } catch (err) {
      setError(
        err.data?.error?.message ||
        err.response?.data?.error?.message ||
        err.message ||
        'Không thể tải lịch sử.'
      );
    } finally {
      setLoading(false);
    }
  };

  const handleViewDetail = (diagnosisId) => navigate(`/tomato-result/${diagnosisId}`);
  const handleNewDiagnosis = () => navigate('/tomato-diagnose');

  const getConfidenceColor = (confidence) => {
    if (confidence >= 90) return '#1f7a4d';
    if (confidence >= 70) return '#9a6b11';
    return '#9b2c2c';
  };

  const formatDate = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleString('vi-VN', {
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  };

  const getDiseaseName = (item) => (
    item.diseaseNameVi || diseaseLabelsVi[item.diseaseClass] || item.diseaseClass
  );

  const getSeverity = (item) => {
    const severity = item?.severity;
    if (!severity || severity.severity === 'unknown') return null;
    return {
      label: severity.severityVi || severity.severity_vi || severity.severityEn || severity.severity,
      color: severity.severityColor || severity.severity_color || '#6b7280',
      affected: severity.affectedPercentage ?? severity.affected_percentage ?? 0,
    };
  };

  if (authLoading) {
    return (
      <div className="tomato-history-container">
        <div className="loading-state">
          <div className="spinner" />
          <p>Đang kiểm tra đăng nhập...</p>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return (
      <div className="tomato-history-container">
        <div className="tomato-history-header">
          <h1>Lịch Sử Chẩn Đoán</h1>
          <p>Theo dõi các lần phân tích trước đây và xem lại kết quả chi tiết.</p>
        </div>
        <div className="auth-prompt">
          <p>Vui lòng đăng nhập để xem lịch sử chẩn đoán của bạn.</p>
          <p>Khi chưa đăng nhập, kết quả chẩn đoán sẽ không được lưu lại.</p>
          <a href="/login" className="btn-prompt-login">Đăng nhập</a>
          <a href="/register" className="btn-prompt-register">Đăng ký tài khoản</a>
        </div>
      </div>
    );
  }

  return (
    <div className="tomato-history-container">
      <div className="tomato-history-header">
        <div>
          <span className="history-kicker">Hồ sơ phân tích</span>
          <h1>Lịch Sử Chẩn Đoán</h1>
          <p>Theo dõi các lần phân tích trước đây và xem lại kết quả chi tiết.</p>
        </div>
        <button onClick={handleNewDiagnosis} className="btn-new-diagnosis">
          <span aria-hidden="true">+</span> Chẩn đoán mới
        </button>
      </div>

      <div className="history-controls">
        <div className="filter-group">
          <label htmlFor="filter">Lọc theo bệnh</label>
          <select
            id="filter"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
              setPage(1);
            }}
            className="filter-select"
          >
            <option value="all">Tất cả</option>
            {diseaseClasses.slice(1).map((disease) => (
              <option key={disease} value={disease}>
                {diseaseLabelsVi[disease] || disease}
              </option>
            ))}
          </select>
        </div>
        <div className="history-result-count" aria-live="polite">
          <strong>{totalItems}</strong>
          <span>{filter === 'all' ? 'kết quả đã lưu' : 'kết quả phù hợp'}</span>
        </div>
      </div>

      {loading && (
        <div className="loading-state">
          <div className="spinner" />
          <p>Đang tải lịch sử...</p>
        </div>
      )}

      {error && (
        <div className="error-state">
          <p>{error}</p>
          <button onClick={fetchHistory} className="btn-retry">
            Thử lại
          </button>
        </div>
      )}

      {!loading && !error && history.length === 0 && (
        <div className="empty-state">
          <div className="empty-icon">0</div>
          <h3>Chưa có lịch sử chẩn đoán</h3>
          <p>{filter === 'all' ? 'Bắt đầu một lượt chẩn đoán mới để tạo dữ liệu.' : 'Không có kết quả nào thuộc nhóm bệnh đang chọn.'}</p>
          <button onClick={handleNewDiagnosis} className="btn-start">
            Chẩn đoán ảnh đầu tiên
          </button>
        </div>
      )}

      {!loading && !error && history.length > 0 && (
        <>
          <div className="history-list">
            {history.map((item) => {
              const severity = getSeverity(item);
              const confidence = Number(item.confidence || 0);
              return (
                <article key={item._id} className="history-item slide-up">
                  <div className="history-thumbnail">
                    {item.originalImagePath && (
                      <img
                        src={`${api.defaults.baseURL}${item.originalImagePath}`}
                        alt={`Ảnh chẩn đoán ${getDiseaseName(item)}`}
                        onError={(event) => { event.currentTarget.style.display = 'none'; }}
                      />
                    )}
                    <span>Ảnh đầu vào</span>
                  </div>

                  <div className="history-card-content">
                    <div className="history-item-header">
                      <div className="disease-info">
                        <div className="history-card-meta">
                          <time>{formatDate(item.timestamp)}</time>
                          {item.isReliable === false && <span className="reliability-warning">Cần xem xét</span>}
                        </div>
                        <h3>{getDiseaseName(item)}</h3>
                        <p className="disease-class-en">{item.diseaseNameEn || item.diseaseClass}</p>
                      </div>
                      <div className="confidence-badge" style={{ '--confidence-color': getConfidenceColor(confidence) }}>
                        <strong>{confidence.toFixed(1)}%</strong>
                        <span>Độ tin cậy</span>
                      </div>
                    </div>

                    {severity && (
                      <div className="history-severity">
                        <span className="severity-dot" style={{ backgroundColor: severity.color }} />
                        <span>Mức độ: <strong>{severity.label}</strong></span>
                        <span className="severity-affected">{Number(severity.affected).toFixed(1)}% vùng ảnh hưởng</span>
                      </div>
                    )}

                    {item.top3Predictions && item.top3Predictions.length > 0 && (
                      <div className="top3-preview">
                        <span className="info-label">Các dự đoán hàng đầu</span>
                        <div className="top3-list">
                          {item.top3Predictions.slice(0, 3).map((pred, idx) => {
                            const cls = pred.class || pred.diseaseClass;
                            const conf = typeof pred.confidence === 'number' ? pred.confidence : 0;
                            return (
                              <span key={idx} className={`top3-item ${idx === 0 ? 'primary' : ''}`}>
                                <b>#{idx + 1}</b> {(pred.nameVi || pred.name_vi || diseaseLabelsVi[cls] || cls)}
                                <em>{conf.toFixed(1)}%</em>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    <div className="history-item-footer">
                      <span>{item.processingTime ? `Xử lý trong ${(item.processingTime / 1000).toFixed(1)} giây` : 'Kết quả đã lưu'}</span>
                      <button onClick={() => handleViewDetail(item._id)} className="btn-view-detail">
                        Xem chi tiết <span aria-hidden="true">→</span>
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>

          {totalPages > 1 && (
            <div className="pagination">
              <button onClick={() => setPage((p) => Math.max(1, p - 1))} disabled={page === 1} className="btn-page">
                Trước
              </button>
              <span className="page-info">
                Trang {page} / {totalPages}
              </span>
              <button
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                disabled={page === totalPages}
                className="btn-page"
              >
                Sau
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export default TomatoHistory;
