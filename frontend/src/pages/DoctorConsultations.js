// frontend/src/pages/DoctorConsultations.js
import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import api from '../services/api';

const statusTokens = {
  pending: { label: 'Chờ xử lý', tone: 'warning' },
  in_progress: { label: 'Đang xử lý', tone: 'info' },
  completed: { label: 'Đã hoàn thành', tone: 'success' },
  cancelled: { label: 'Đã hủy', tone: 'danger' }
};

const urgencyTokens = {
  high: { label: 'Khẩn cấp', className: 'chip chip-danger', icon: '🚨' },
  medium: { label: 'Trung bình', className: 'chip chip-warning', icon: '⚠️' },
  low: { label: 'Thông thường', className: 'chip chip-info', icon: '📝' }
};

export default function DoctorConsultations() {
  const [consultations, setConsultations] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadConsultations();
  }, []);

  const loadConsultations = async () => {
    try {
      const res = await api.get('/api/doctor/consultations');
      setConsultations(res.data.consultations || []);
      setLoading(false);
    } catch (err) {
      console.error('Error loading consultations:', err);
      setLoading(false);
    }
  };

  const handleRespond = async (consultationId) => {
    const response = prompt('Nhập phản hồi của bạn:');
    if (!response) return;

    try {
      await api.post(`/api/doctor/respond-consultation/${consultationId}`, {
        message: response,
        actions: ['response_provided']
      });
      alert('Đã gửi phản hồi thành công!');
      loadConsultations();
    } catch (err) {
      console.error('Error responding:', err);
      alert('Lỗi khi gửi phản hồi');
    }
  };

  if (loading) {
    return (
      <div className="container-modern" style={{ paddingTop: '3rem', textAlign: 'center' }}>
        <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
        <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải yêu cầu tư vấn...</p>
      </div>
    );
  }

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <div>
          <h1 className="page-header-modern-title">💬 Yêu cầu Tư vấn</h1>
          <p className="page-header-modern-subtitle">Theo dõi và phản hồi các yêu cầu từ bệnh nhân</p>
        </div>
        <Link to="/doctor/dashboard" className="btn-modern btn-modern-outline">
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>←</span>
            <span>Dashboard</span>
          </span>
        </Link>
      </div>

      {consultations.length === 0 ? (
        <div className="modern-card text-center" style={{ padding: '4rem 2rem' }}>
          <div style={{ fontSize: '4rem', marginBottom: '1rem', color: 'var(--gray-400)' }}>💬</div>
          <h5 style={{ color: 'var(--gray-600)', marginBottom: '0.5rem' }}>Không có yêu cầu tư vấn</h5>
          <p style={{ color: 'var(--gray-500)' }}>Chưa có yêu cầu tư vấn nào đang chờ xử lý</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--spacing-xl)' }}>
          {consultations.map((consult, index) => (
            <div key={consult._id} className="modern-card slide-up" style={{ animationDelay: `${index * 0.1}s` }}>
              <div className="modern-card-body">
                <div className="flex justify-between items-start" style={{ marginBottom: 'var(--spacing-lg)' }}>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: '1.125rem', marginBottom: '0.25rem' }}>
                      👤 {consult.patient?.name || 'Unknown'}
                    </div>
                    <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>
                      {new Date(consult.createdAt).toLocaleString('vi-VN')}
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--spacing-sm)', alignItems: 'flex-end' }}>
                    <span className={`badge-modern ${
                      consult.urgency === 'high' ? 'badge-modern-danger' :
                      consult.urgency === 'medium' ? 'badge-modern-warning' :
                      'badge-modern-primary'
                    }`}>
                      {urgencyTokens[consult.urgency]?.icon} {urgencyTokens[consult.urgency]?.label}
                    </span>
                    <span className={`badge-modern ${
                      consult.status === 'completed' ? 'badge-modern-success' :
                      consult.status === 'in_progress' ? 'badge-modern-primary' :
                      consult.status === 'cancelled' ? 'badge-modern-danger' :
                      'badge-modern-warning'
                    }`}>
                      {statusTokens[consult.status]?.label || consult.status}
                    </span>
                  </div>
                </div>

                <div className="grid-modern grid-modern-2" style={{ marginBottom: 'var(--spacing-lg)' }}>
                  <div>
                    <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>Email:</div>
                    <div style={{ fontWeight: 600 }}>{consult.patient?.email || 'N/A'}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>Điện thoại:</div>
                    <div style={{ fontWeight: 600 }}>{consult.patient?.phone || 'N/A'}</div>
                  </div>
                </div>

                <div className="alert-modern alert-modern-info" style={{ marginBottom: 'var(--spacing-lg)' }}>
                  <div>
                    <strong style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: 'var(--spacing-sm)' }}>
                      <span>💬</span>
                      <span>Lời nhắn từ bệnh nhân:</span>
                    </strong>
                    <p style={{ margin: 0 }}>{consult.message}</p>
                  </div>
                </div>

                {consult.prediction && (
                  <div style={{ 
                    background: 'var(--gray-50)', 
                    padding: 'var(--spacing-md)', 
                    borderRadius: 'var(--radius-md)',
                    marginBottom: 'var(--spacing-lg)'
                  }}>
                    <h6 style={{ 
                      fontWeight: 600, 
                      marginBottom: 'var(--spacing-md)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>📊</span>
                      <span>Kết quả chẩn đoán liên quan</span>
                    </h6>
                    <div className="grid-modern grid-modern-4" style={{ gap: 'var(--spacing-md)' }}>
                      {Object.entries(consult.prediction.results?.probabilities || {})
                        .filter(([_, prob]) => prob > 40)
                        .map(([disease, prob]) => (
                          <div key={disease}>
                            <div className="flex justify-between items-center" style={{ marginBottom: 'var(--spacing-sm)' }}>
                              <span style={{ textTransform: 'capitalize', fontSize: '0.875rem' }}>{disease}</span>
                              <strong style={{ 
                                color: prob > 70 ? 'var(--danger-700)' : 'var(--warning-700)',
                                fontSize: '0.875rem'
                              }}>
                                {prob}%
                              </strong>
                            </div>
                            <div className="progress-modern">
                              <div 
                                className={`progress-modern-bar ${prob > 70 ? 'progress-modern-bar-danger' : 'progress-modern-bar-warning'}`}
                                style={{ width: `${prob}%` }}
                              ></div>
                            </div>
                          </div>
                        ))}
                    </div>
                  </div>
                )}

                {consult.response && consult.response.message ? (
                  <div className="alert-modern alert-modern-success">
                    <div>
                      <strong style={{ 
                        display: 'flex', 
                        alignItems: 'center', 
                        gap: '0.5rem',
                        marginBottom: 'var(--spacing-sm)'
                      }}>
                        <span>👨‍⚕️</span>
                        <span>Phản hồi của bác sĩ:</span>
                      </strong>
                      <p style={{ margin: 0, marginBottom: 'var(--spacing-sm)' }}>{consult.response.message}</p>
                      <div style={{ fontSize: '0.875rem', color: 'var(--success-700)' }}>
                        {new Date(consult.response.responseDate).toLocaleString('vi-VN')}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="flex gap-sm" style={{ flexWrap: 'wrap' }}>
                    <button 
                      className="btn-modern btn-modern-primary"
                      onClick={() => handleRespond(consult._id)}
                    >
                      <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span>✍️</span>
                        <span>Trả lời tư vấn</span>
                      </span>
                    </button>
                    {consult.prediction && (
                      <Link 
                        to={`/doctor/review/${consult.prediction._id}`}
                        className="btn-modern btn-modern-outline"
                      >
                        <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <span>📋</span>
                          <span>Xem & Duyệt chẩn đoán</span>
                        </span>
                      </Link>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
