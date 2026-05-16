import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import api from '../services/api';
import './TomatoHistory.css';

const TomatoHistory = () => {
  const navigate = useNavigate();
  const [userId, setUserId] = useState('anonymous');
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState('all');
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);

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
    fetchHistory();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId, filter, page]);

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);

    try {
      const params = { page, limit: 10 };
      if (filter !== 'all') params.diseaseClass = filter;

      const response = await api.get(`/api/tomato/history/${userId}`, { params });

      setHistory(response.data.data || []);
      setTotalPages(response.data.pagination?.pages || 1);
    } catch (err) {
      setError(err.response?.data?.error?.message || 'Không thể tải lịch sử.');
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

  return (
    <div className="tomato-history-container">
      <div className="tomato-history-header">
        <h1>Lịch Sử Chẩn Đoán</h1>
        <p>Theo dõi các lần phân tích trước đây và xem lại kết quả chi tiết.</p>
      </div>

      <div className="history-controls">
        <div className="user-input-group">
          <label htmlFor="userId">User ID</label>
          <input
            type="text"
            id="userId"
            value={userId}
            onChange={(e) => {
              setUserId(e.target.value);
              setPage(1);
            }}
            placeholder="Nhập user ID"
            className="user-id-input"
          />
        </div>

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

        <button onClick={handleNewDiagnosis} className="btn-new-diagnosis">
          Chẩn đoán mới
        </button>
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
          <div className="empty-icon">No data</div>
          <h3>Chưa có lịch sử chẩn đoán</h3>
          <p>Bắt đầu một lượt chẩn đoán mới để tạo dữ liệu.</p>
          <button onClick={handleNewDiagnosis} className="btn-start">
            Đi đến trang chẩn đoán
          </button>
        </div>
      )}

      {!loading && !error && history.length > 0 && (
        <>
          <div className="history-list">
            {history.map((item) => (
              <div key={item._id} className="history-item">
                <div className="history-item-header">
                  <div className="disease-info">
                    <h3>{diseaseLabelsVi[item.diseaseClass] || item.diseaseClass}</h3>
                    <p className="disease-class-en">{item.diseaseClass}</p>
                  </div>
                  <div className="confidence-badge" style={{ backgroundColor: getConfidenceColor(item.confidence) }}>
                    {item.confidence.toFixed(1)}%
                  </div>
                </div>

                <div className="history-item-body">
                  <div className="info-row">
                    <span className="info-label">Thời gian:</span>
                    <span className="info-value">{formatDate(item.timestamp)}</span>
                  </div>

                  <div className="info-row">
                    <span className="info-label">Diagnosis ID:</span>
                    <span className="info-value">{item._id}</span>
                  </div>

                  {item.processingTime && (
                    <div className="info-row">
                      <span className="info-label">Xử lý:</span>
                      <span className="info-value">{item.processingTime}ms</span>
                    </div>
                  )}

                  {item.top3Predictions && item.top3Predictions.length > 0 && (
                    <div className="top3-preview">
                      <span className="info-label">Top 3:</span>
                      <div className="top3-list">
                        {item.top3Predictions.map((pred, idx) => {
                          const cls = pred.class || pred.diseaseClass;
                          const conf = typeof pred.confidence === 'number' ? pred.confidence : 0;
                          return (
                            <span key={idx} className="top3-item">
                              {(pred.nameVi || pred.name_vi || diseaseLabelsVi[cls] || cls)} ({conf.toFixed(1)}%)
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>

                <div className="history-item-footer">
                  <button onClick={() => handleViewDetail(item._id)} className="btn-view-detail">
                    Xem chi tiết
                  </button>
                </div>
              </div>
            ))}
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
