// frontend/src/pages/DoctorReviewPrediction.js
import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import api from '../services/api';

export default function DoctorReviewPrediction() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(true);
  const [reviewForm, setReviewForm] = useState({
    status: 'confirmed',
    doctorNotes: '',
    prescription: '',
    followUpDate: '',
    recommendedTests: ''
  });

  useEffect(() => {
    loadPrediction();
  }, [id]);

  const loadPrediction = async () => {
    try {
      const res = await api.get(`/api/doctor/prediction/${id}`);
      setPrediction(res.data.prediction);
      setLoading(false);
    } catch (err) {
      console.error('Error loading prediction:', err);
      alert('Không thể tải dữ liệu chẩn đoán');
      setLoading(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    try {
      const data = {
        ...reviewForm,
        recommendedTests: reviewForm.recommendedTests 
          ? reviewForm.recommendedTests.split(',').map(t => t.trim()) 
          : []
      };

      await api.post(`/api/doctor/review-prediction/${id}`, data);
      alert('Đã duyệt chẩn đoán thành công!');
      navigate('/doctor/dashboard');
    } catch (err) {
      console.error('Error reviewing prediction:', err);
      alert('Lỗi khi duyệt chẩn đoán');
    }
  };

  if (loading) {
    return (
      <div className="container-modern" style={{ paddingTop: '3rem', textAlign: 'center' }}>
        <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
        <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải dữ liệu chẩn đoán...</p>
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="container-modern" style={{ paddingTop: '3rem' }}>
        <div className="modern-card text-center" style={{ padding: '4rem 2rem' }}>
          <div style={{ fontSize: '4rem', marginBottom: '1rem', color: 'var(--gray-400)' }}>🔍</div>
          <h5 style={{ color: 'var(--gray-600)', marginBottom: '0.5rem' }}>Không tìm thấy chẩn đoán</h5>
          <p style={{ color: 'var(--gray-500)' }}>Dữ liệu chẩn đoán không tồn tại hoặc đã bị xóa</p>
        </div>
      </div>
    );
  }

  const results = prediction.results?.probabilities || {};

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <h1 className="page-header-modern-title">👨‍⚕️ Duyệt Chẩn Đoán</h1>
        <p className="page-header-modern-subtitle">Xác nhận và điều chỉnh kết quả AI cho bệnh nhân</p>
      </div>

      {/* Patient Info */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>👤</span>
            <span>Thông tin Bệnh nhân</span>
          </h5>
        </div>
        <div className="modern-card-body">
          <div className="grid-modern grid-modern-2">
            <div>
              <div style={{ marginBottom: 'var(--spacing-md)' }}>
                <span style={{ color: 'var(--gray-600)', fontSize: '0.875rem' }}>Tên:</span>
                <div style={{ fontWeight: 600, marginTop: '0.25rem' }}>{prediction.user?.name || 'N/A'}</div>
              </div>
              <div style={{ marginBottom: 'var(--spacing-md)' }}>
                <span style={{ color: 'var(--gray-600)', fontSize: '0.875rem' }}>Email:</span>
                <div style={{ fontWeight: 600, marginTop: '0.25rem' }}>{prediction.user?.email || 'N/A'}</div>
              </div>
              <div>
                <span style={{ color: 'var(--gray-600)', fontSize: '0.875rem' }}>Điện thoại:</span>
                <div style={{ fontWeight: 600, marginTop: '0.25rem' }}>{prediction.user?.phone || 'N/A'}</div>
              </div>
            </div>
            <div>
              <div style={{ marginBottom: 'var(--spacing-md)' }}>
                <span style={{ color: 'var(--gray-600)', fontSize: '0.875rem' }}>Ngày chẩn đoán:</span>
                <div style={{ fontWeight: 600, marginTop: '0.25rem' }}>
                  {new Date(prediction.timestamp).toLocaleString('vi-VN')}
                </div>
              </div>
              <div>
                <span style={{ color: 'var(--gray-600)', fontSize: '0.875rem' }}>Trạng thái:</span>
                <div style={{ marginTop: '0.5rem' }}>
                  <span className="badge-modern badge-modern-warning" style={{ textTransform: 'uppercase' }}>
                    {prediction.status}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* AI Predictions */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.1s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>🤖</span>
            <span>Kết quả AI Prediction</span>
          </h5>
        </div>
        <div className="modern-card-body">
          <div className="grid-modern grid-modern-4" style={{ gap: 'var(--spacing-md)' }}>
            {Object.entries(results).map(([disease, prob]) => {
              // Extract probability value (handle both number and object format)
              const probValue = typeof prob === 'number' ? prob : (prob?.probability || 0);
              
              let badgeClass = 'badge-modern-success';
              if (probValue > 70) badgeClass = 'badge-modern-danger';
              else if (probValue > 40) badgeClass = 'badge-modern-warning';

              const diseaseLabels = {
                diabetes: 'Tiểu đường',
                heart: 'Tim mạch',
                liver: 'Bệnh gan',
                lung: 'Phổi',
                ckd: 'Suy thận',
                hypertension: 'Huyết áp cao',
                stroke: 'Đột quỵ',
                anemia: 'Thiếu máu',
                thyroid: 'Tuyến giáp',
                gout: 'Gút',
                depression: 'Trầm cảm',
                anxiety: 'Lo âu',
                bipolar: 'Lưỡng cực',
                adhd: 'ADHD'
              };

              return (
                <div key={disease} className="stat-card-modern text-center">
                  <div className="stat-card-modern-label">{diseaseLabels[disease] || disease}</div>
                  <div className="stat-card-modern-value" style={{ 
                    color: probValue > 70 ? 'var(--danger-700)' : probValue > 40 ? 'var(--warning-700)' : 'var(--success-700)'
                  }}>
                    {probValue.toFixed(1)}%
                  </div>
                  <div className="progress-modern" style={{ marginTop: 'var(--spacing-sm)' }}>
                    <div 
                      className={`progress-modern-bar ${
                        probValue > 70 ? 'progress-modern-bar-danger' : 
                        probValue > 40 ? 'progress-modern-bar-warning' : 
                        'progress-modern-bar-success'
                      }`}
                      style={{ width: `${probValue}%` }}
                    ></div>
                  </div>
                </div>
              );
            })}
          </div>

          {prediction.aiSuggestion && (
            <div className="alert-modern alert-modern-info" style={{ marginTop: 'var(--spacing-lg)' }}>
              <div style={{ display: 'flex', alignItems: 'start', gap: '0.5rem' }}>
                <span style={{ fontSize: '1.25rem' }}>💡</span>
                <div>
                  <strong>AI Suggestion:</strong>
                  <div style={{ marginTop: '0.25rem' }}>{prediction.aiSuggestion}</div>
                </div>
              </div>
            </div>
          )}

          {/* Mental Health Details */}
          {prediction.results?.explanations && Object.keys(prediction.results.explanations).length > 0 && (
            <div style={{ marginTop: 'var(--spacing-xl)' }}>
              <h6 style={{ 
                color: 'var(--primary-700)', 
                marginBottom: 'var(--spacing-lg)',
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
                fontSize: '1rem',
                fontWeight: 600
              }}>
                <span>💙</span>
                <span>Chi tiết Sức khỏe Tâm lý:</span>
              </h6>
              <div className="grid-modern grid-modern-2" style={{ gap: 'var(--spacing-md)' }}>
                {Object.entries(prediction.results.explanations).map(([disease, details]) => {
                  const diseaseNames = {
                    depression: 'Trầm cảm (PHQ-9)',
                    anxiety: 'Lo âu (GAD-7)',
                    bipolar: 'Lưỡng cực (MDQ)',
                    adhd: 'ADHD (ASRS)'
                  };
                  
                  return (
                    <div key={disease} className="modern-card" style={{ background: 'var(--gray-50)' }}>
                      <div className="modern-card-body">
                        <h6 style={{ marginBottom: 'var(--spacing-md)', fontWeight: 600 }}>
                          {diseaseNames[disease] || disease}
                        </h6>
                        {details.phq9_score !== undefined && (
                          <div style={{ marginBottom: 'var(--spacing-sm)' }}>
                            <strong>Điểm PHQ-9:</strong> {String(details.phq9_score)}/{String(details.max_score)}
                            <span className="badge-modern badge-modern-warning" style={{ marginLeft: '0.5rem' }}>
                              {String(details.severity_vi || details.severity)}
                            </span>
                          </div>
                        )}
                        {details.gad7_score !== undefined && (
                          <div style={{ marginBottom: 'var(--spacing-sm)' }}>
                            <strong>Điểm GAD-7:</strong> {String(details.gad7_score)}/{String(details.max_score)}
                            <span className="badge-modern badge-modern-warning" style={{ marginLeft: '0.5rem' }}>
                              {String(details.severity_vi || details.severity)}
                            </span>
                          </div>
                        )}
                        {details.mdq_score !== undefined && (
                          <div style={{ marginBottom: 'var(--spacing-sm)' }}>
                            <strong>Điểm MDQ:</strong> {String(details.mdq_score)}/{String(details.max_score)}
                            <span className={`badge-modern ${details.screening === 'Positive' ? 'badge-modern-danger' : 'badge-modern-success'}`} style={{ marginLeft: '0.5rem' }}>
                              {String(details.screening_vi || details.screening)}
                            </span>
                          </div>
                        )}
                        {details.asrs_total !== undefined && (
                          <div>
                            <strong>Điểm ASRS:</strong> {String(details.asrs_total)}/{String(details.max_score)}
                            <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)', marginTop: '0.25rem' }}>
                              Part A: {String(details.asrs_part_a)}/24
                            </div>
                            <span className="badge-modern badge-modern-warning" style={{ marginTop: '0.5rem', display: 'inline-block' }}>
                              {String(details.severity_vi || details.severity)}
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
      </div>

      {/* Input Data */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.2s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>📊</span>
            <span>Dữ liệu đầu vào</span>
          </h5>
        </div>
        <div className="modern-card-body">
          <div className="grid-modern grid-modern-4" style={{ gap: 'var(--spacing-md)' }}>
            {Object.entries(prediction.inputData || {}).map(([key, value]) => {
              if (key === 'xray_path') return null;
              return (
                <div key={key}>
                  <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)', marginBottom: '0.25rem' }}>
                    {key}:
                  </div>
                  <div style={{ fontWeight: 600 }}>{value || 'N/A'}</div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Review Form */}
      <div className="modern-card slide-up" style={{ animationDelay: '0.3s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>✍️</span>
            <span>Đánh giá của Bác sĩ</span>
          </h5>
        </div>
        <div className="modern-card-body">
          <form onSubmit={handleSubmit}>
            <div style={{ marginBottom: 'var(--spacing-lg)' }}>
              <label className="input-label">Quyết định</label>
              <select 
                className="input-modern"
                value={reviewForm.status}
                onChange={e => setReviewForm({...reviewForm, status: e.target.value})}
              >
                <option value="confirmed">✅ Xác nhận (Đồng ý với AI)</option>
                <option value="adjusted">✏️ Điều chỉnh (Cần thay đổi)</option>
                <option value="rejected">❌ Từ chối (Không đồng ý)</option>
              </select>
            </div>

            <div style={{ marginBottom: 'var(--spacing-lg)' }}>
              <label className="input-label">Ghi chú lâm sàng *</label>
              <textarea 
                className="input-modern"
                rows="4"
                value={reviewForm.doctorNotes}
                onChange={e => setReviewForm({...reviewForm, doctorNotes: e.target.value})}
                placeholder="Nhập đánh giá, chẩn đoán cuối cùng, giải thích..."
                required
              />
            </div>

            <div style={{ marginBottom: 'var(--spacing-lg)' }}>
              <label className="input-label">Đơn thuốc</label>
              <textarea 
                className="input-modern"
                rows="3"
                value={reviewForm.prescription}
                onChange={e => setReviewForm({...reviewForm, prescription: e.target.value})}
                placeholder="VD: Allopurinol 300mg uống 1 viên/ngày sau ăn x 30 ngày"
              />
            </div>

            <div className="grid-modern grid-modern-2" style={{ marginBottom: 'var(--spacing-lg)' }}>
              <div>
                <label className="input-label">Ngày tái khám</label>
                <input 
                  type="date"
                  className="input-modern"
                  value={reviewForm.followUpDate}
                  onChange={e => setReviewForm({...reviewForm, followUpDate: e.target.value})}
                />
              </div>
              <div>
                <label className="input-label">Xét nghiệm đề xuất</label>
                <input 
                  type="text"
                  className="input-modern"
                  value={reviewForm.recommendedTests}
                  onChange={e => setReviewForm({...reviewForm, recommendedTests: e.target.value})}
                  placeholder="Ngăn cách bởi dấu phẩy: Uric acid, Creatinine"
                />
              </div>
            </div>

            <div className="flex gap-sm">
              <button type="submit" className="btn-modern btn-modern-primary">
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span>✅</span>
                  <span>Xác nhận & Lưu</span>
                </span>
              </button>
              <button 
                type="button" 
                className="btn-modern btn-modern-outline"
                onClick={() => navigate('/doctor/dashboard')}
              >
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span>❌</span>
                  <span>Hủy</span>
                </span>
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
