// frontend/src/pages/TomatoHistory.jsx
import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import axios from 'axios';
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
    'Healthy'
  ];

  const diseaseLabelsVi = {
    'Bacterial_Spot': 'Đốm Vi Khuẩn',
    'Early_Blight': 'Sương Mai Sớm',
    'Late_Blight': 'Sương Mai Muộn',
    'Leaf_Mold': 'Nấm Lá',
    'Septoria_Leaf_Spot': 'Đốm Lá Septoria',
    'Spider_Mites': 'Nhện Đỏ',
    'Target_Spot': 'Đốm Mục Tiêu',
    'Yellow_Leaf_Curl_Virus': 'Virus Xoăn Lá Vàng',
    'Mosaic_Virus': 'Virus Khảm',
    'Healthy': 'Khỏe Mạnh'
  };

  useEffect(() => {
    fetchHistory();
  }, [userId, filter, page]);

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);

    try {
      const params = {
        page,
        limit: 10
      };

      if (filter !== 'all') {
        params.diseaseClass = filter;
      }

      const response = await axios.get(
        `http://localhost:5000/api/tomato/history/${userId}`,
        { params }
      );

      setHistory(response.data.data || []); // Backend returns { success: true, data: [...] }
      setTotalPages(response.data.pagination?.pages || 1);
    } catch (err) {
      console.error('Error fetching history:', err);
      setError(err.response?.data?.error?.message || 'Không thể tải lịch sử');
    } finally {
      setLoading(false);
    }
  };

  const handleViewDetail = (diagnosisId) => {
    navigate(`/tomato-result/${diagnosisId}`);
  };

  const handleNewDiagnosis = () => {
    navigate('/tomato-diagnose');
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 90) return '#48bb78';
    if (confidence >= 70) return '#ecc94b';
    return '#f56565';
  };

  const formatDate = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleString('vi-VN', {
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  return (
    <div className="tomato-history-container">
      <div className="tomato-history-header">
        <h1>📋 Lịch Sử Chẩn Đoán</h1>
        <p>Xem lại các lần chẩn đoán trước đây</p>
      </div>

      {/* Controls */}
      <div className="history-controls">
        <div className="user-input-group">
          <label htmlFor="userId">User ID:</label>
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
          <label htmlFor="filter">Lọc theo bệnh:</label>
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
          ➕ Chẩn Đoán Mới
        </button>
      </div>

      {/* Loading State */}
      {loading && (
        <div className="loading-state">
          <div className="spinner"></div>
          <p>Đang tải lịch sử...</p>
        </div>
      )}

      {/* Error State */}
      {error && (
        <div className="error-state">
          <p>❌ {error}</p>
          <button onClick={fetchHistory} className="btn-retry">
            🔄 Thử Lại
          </button>
        </div>
      )}

      {/* Empty State */}
      {!loading && !error && history.length === 0 && (
        <div className="empty-state">
          <div className="empty-icon">📭</div>
          <h3>Chưa có lịch sử chẩn đoán</h3>
          <p>Bắt đầu chẩn đoán bệnh cà chua ngay!</p>
          <button onClick={handleNewDiagnosis} className="btn-start">
            🍅 Bắt Đầu Chẩn Đoán
          </button>
        </div>
      )}

      {/* History List */}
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
                  <div 
                    className="confidence-badge"
                    style={{ backgroundColor: getConfidenceColor(item.confidence) }}
                  >
                    {item.confidence.toFixed(1)}%
                  </div>
                </div>

                <div className="history-item-body">
                  <div className="info-row">
                    <span className="info-label">🕐 Thời gian:</span>
                    <span className="info-value">{formatDate(item.timestamp)}</span>
                  </div>

                  {item.performance && (
                    <div className="info-row">
                      <span className="info-label">⚡ Thời gian xử lý:</span>
                      <span className="info-value">{item.performance.total_time_ms}ms</span>
                    </div>
                  )}

                  {item.top3Predictions && item.top3Predictions.length > 0 && (
                    <div className="top3-preview">
                      <span className="info-label">Top 3:</span>
                      <div className="top3-list">
                        {item.top3Predictions.map((pred, idx) => (
                          <span key={idx} className="top3-item">
                            {diseaseLabelsVi[pred.diseaseClass] || pred.diseaseClass} ({pred.confidence.toFixed(1)}%)
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                <div className="history-item-footer">
                  <button 
                    onClick={() => handleViewDetail(item._id)}
                    className="btn-view-detail"
                  >
                    👁️ Xem Chi Tiết
                  </button>
                </div>
              </div>
            ))}
          </div>

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="pagination">
              <button
                onClick={() => setPage(p => Math.max(1, p - 1))}
                disabled={page === 1}
                className="btn-page"
              >
                ← Trước
              </button>
              <span className="page-info">
                Trang {page} / {totalPages}
              </span>
              <button
                onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                disabled={page === totalPages}
                className="btn-page"
              >
                Sau →
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export default TomatoHistory;
