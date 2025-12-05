// frontend/src/pages/PatientMyPredictions.js
import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import api from '../services/api';

export default function PatientMyPredictions() {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState('all');

  useEffect(() => { loadPredictions(); }, []);

  async function loadPredictions() {
    try {
      setLoading(true);
      setError(null);
      const res = await api.get('/api/patient/my-predictions');
      setPredictions(res.data.predictions || []);
    } catch (e) {
      console.error(e);
      setError(e?.message || 'Không thể tải lịch sử chẩn đoán.');
    } finally {
      setLoading(false);
    }
  }

  async function handleRequestConsultation(predictionId) {
    const message = prompt('Mô tả triệu chứng hoặc câu hỏi của bạn:');
    if (!message || !message.trim()) return alert('Vui lòng nhập mô tả.');
    const urgency = window.confirm('Đây có phải trường hợp khẩn cấp?') ? 'high' : 'medium';
    try {
      await api.post('/api/patient/request-consultation', { predictionId, urgency, message: message.trim(), symptoms: [] });
      if (window.confirm('Đã gửi yêu cầu. Xem danh sách tư vấn?')) window.location.href = '/patient/consultations';
      else loadPredictions();
    } catch (e) {
      console.error(e);
      alert('Không thể gửi yêu cầu. Vui lòng thử lại.');
    }
  }

  const filtered = predictions.filter(p => {
    if (filter === 'all') return true;
    if (filter === 'pending') return p.status === 'pending_review';
    if (filter === 'confirmed') return p.status === 'confirmed' || p.status === 'adjusted';
    return true;
  });

  if (loading) return (
    <div className="container-modern" style={{ paddingTop: '3rem', textAlign: 'center' }}>
      <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
      <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải lịch sử chẩn đoán...</p>
    </div>
  );

  if (error) return (
    <div className="container-modern" style={{ paddingTop: '2rem' }}>
      <div className="alert-modern alert-modern-danger">
        <div className="alert-modern-icon">❌</div>
        <div className="alert-modern-content">
          <div className="alert-modern-title">Lỗi</div>
          <p style={{ marginTop: '0.5rem', marginBottom: '0.5rem' }}>{error}</p>
          <button className="btn-modern btn-modern-danger" onClick={loadPredictions}>Thử lại</button>
        </div>
      </div>
    </div>
  );

  const diseaseLabels = {
    diabetes: 'Tiểu đường', heart: 'Tim mạch', liver: 'Bệnh gan', lung: 'Phổi', ckd: 'Suy thận',
    hypertension: 'Huyết áp cao', stroke: 'Đột quỵ', anemia: 'Thiếu máu', thyroid: 'Tuyến giáp',
    gout: 'Gút', depression: 'Trầm cảm', anxiety: 'Lo âu', bipolar: 'Lưỡng cực', adhd: 'ADHD'
  };

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <h1 className="page-header-modern-title">📊 Lịch sử Chẩn đoán</h1>
        <p className="page-header-modern-subtitle">Xem lại các kết quả chẩn đoán của bạn</p>
      </div>

      {/* Filter Buttons */}
      <div className="modern-card mb-xl slide-up">
        <div className="modern-card-body">
          <div className="flex gap-md" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
            <button 
              className={`btn-modern ${filter === 'all' ? 'btn-modern-primary' : 'btn-modern-ghost'}`}
              onClick={() => setFilter('all')}
            >
              Tất cả ({predictions.length})
            </button>
            <button 
              className={`btn-modern ${filter === 'pending' ? 'btn-modern-warning' : 'btn-modern-ghost'}`}
              onClick={() => setFilter('pending')}
            >
              Chờ duyệt ({predictions.filter(p => p.status === 'pending_review').length})
            </button>
            <button 
              className={`btn-modern ${filter === 'confirmed' ? 'btn-modern-success' : 'btn-modern-ghost'}`}
              onClick={() => setFilter('confirmed')}
            >
              Đã duyệt ({predictions.filter(p => p.status !== 'pending_review').length})
            </button>
            <button 
              className="btn-modern btn-modern-outline"
              style={{ marginLeft: 'auto' }}
              onClick={loadPredictions}
            >
              🔄 Làm mới
            </button>
          </div>
        </div>
      </div>

      {/* Predictions Grid */}
      {filtered.length === 0 ? (
        <div className="modern-card">
          <div className="modern-card-body" style={{ textAlign: 'center', padding: '3rem' }}>
            <div style={{ fontSize: '3rem', marginBottom: '1rem' }}>📭</div>
            <h5 style={{ color: 'var(--gray-700)', marginBottom: '0.5rem' }}>Không có chẩn đoán nào</h5>
            <p style={{ color: 'var(--gray-600)' }}>Hãy thực hiện chẩn đoán đầu tiên của bạn</p>
            <Link to="/dashboard" className="btn-modern btn-modern-primary" style={{ marginTop: '1rem' }}>
              Chẩn đoán ngay
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid-modern grid-modern-2">
          {filtered.map((pred, index) => {
            const results = pred.results?.probabilities || {};
            const treatmentRecs = pred.results?.treatment_recommendations || {};
            const highRisk = Object.entries(results).filter(([k, v]) => {
              const val = typeof v === 'number' ? v : v?.probability || 0;
              return val > 70;
            }).slice(0, 3);

            return (
              <div key={pred._id} className="modern-card slide-up" style={{ animationDelay: `${index * 0.1}s` }}>
                <div className="modern-card-header" style={{ 
                  background: pred.status === 'pending_review' 
                    ? 'linear-gradient(135deg, #ff9800 0%, #f57c00 100%)'
                    : 'linear-gradient(135deg, #4caf50 0%, #388e3c 100%)'
                }}>
                  <div>
                    <div style={{ fontSize: '0.875rem', opacity: 0.9 }}>
                      {new Date(pred.timestamp).toLocaleString('vi-VN')}
                    </div>
                  </div>
                  <span className="badge-modern" style={{ background: 'rgba(255,255,255,0.2)', color: 'white' }}>
                    {pred.status === 'pending_review' ? 'Chờ duyệt' : 
                     pred.status === 'confirmed' ? 'Đã xác nhận' :
                     pred.status === 'adjusted' ? 'Đã điều chỉnh' : 'Đã từ chối'}
                  </span>
                </div>
                
                <div className="modern-card-body">
                  <h6 style={{ marginBottom: 'var(--spacing-md)', fontWeight: 600 }}>Kết quả AI</h6>
                  {highRisk.length > 0 ? (
                    <div style={{ marginBottom: 'var(--spacing-lg)' }}>
                      {highRisk.map(([disease, value]) => {
                        const val = typeof value === 'number' ? value : value?.probability || 0;
                        return (
                          <div key={disease} style={{ marginBottom: 'var(--spacing-md)' }}>
                            <div className="flex justify-between" style={{ marginBottom: '0.25rem' }}>
                              <span style={{ fontSize: '0.875rem', fontWeight: 500 }}>
                                {diseaseLabels[disease] || disease}
                              </span>
                              <strong style={{ color: 'var(--danger-700)' }}>{val}%</strong>
                            </div>
                            <div className="progress-modern">
                              <div className="progress-modern-bar progress-modern-bar-danger" style={{ width: `${val}%` }}></div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="alert-modern alert-modern-success" style={{ marginBottom: 'var(--spacing-lg)' }}>
                      <div className="alert-modern-icon">✅</div>
                      <div className="alert-modern-content">
                        Không phát hiện nguy cơ cao
                      </div>
                    </div>
                  )}

                  {/* Treatment Recommendations Preview */}
                  {Object.keys(treatmentRecs).length > 0 && (
                    <div style={{ marginBottom: 'var(--spacing-lg)', paddingTop: 'var(--spacing-md)', borderTop: '1px solid var(--gray-200)' }}>
                      <h6 style={{ fontSize: '0.875rem', fontWeight: 600, marginBottom: 'var(--spacing-sm)' }}>
                        💊 Khuyến nghị điều trị
                      </h6>
                      <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>
                        {Object.keys(treatmentRecs).length} khuyến nghị có sẵn
                      </div>
                    </div>
                  )}

                  {/* Doctor Notes */}
                  {pred.reviewedBy && pred.doctorNotes && (
                    <div style={{ paddingTop: 'var(--spacing-md)', borderTop: '1px solid var(--gray-200)' }}>
                      <h6 style={{ fontSize: '0.875rem', fontWeight: 600, marginBottom: 'var(--spacing-sm)' }}>
                        👨‍⚕️ Nhận định của bác sĩ
                      </h6>
                      <p style={{ fontSize: '0.875rem', color: 'var(--gray-700)', whiteSpace: 'pre-line' }}>
                        {pred.doctorNotes}
                      </p>
                    </div>
                  )}
                </div>

                <div className="modern-card-footer">
                  <div className="flex justify-between items-center">
                    {pred.status === 'pending_review' && !pred.consultationRequested ? (
                      <button 
                        className="btn-modern btn-modern-warning"
                        style={{ padding: '0.375rem 0.75rem', fontSize: '0.875rem' }}
                        onClick={() => handleRequestConsultation(pred._id)}
                      >
                        Yêu cầu tư vấn
                      </button>
                    ) : pred.consultationRequested ? (
                      <span className="badge-modern badge-modern-primary">Đã yêu cầu tư vấn</span>
                    ) : (
                      <div></div>
                    )}
                    <span style={{ fontSize: '0.75rem', color: 'var(--gray-500)' }}>
                      ID: {String(pred._id).slice(-6)}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
