// frontend/src/pages/PatientConsultations.js
import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import api from '../services/api';

const statusTokens = {
  pending: { label: 'Chờ xử lý', tone: 'warning', icon: '⏳' },
  in_progress: { label: 'Đang xử lý', tone: 'info', icon: '🔄' },
  completed: { label: 'Đã hoàn thành', tone: 'success', icon: '✅' },
  cancelled: { label: 'Đã hủy', tone: 'danger', icon: '❌' }
};

const urgencyTokens = {
  high: { label: 'Khẩn cấp', className: 'chip chip-danger', icon: '🚨' },
  medium: { label: 'Trung bình', className: 'chip chip-warning', icon: '⚠️' },
  low: { label: 'Thấp', className: 'chip chip-info', icon: 'ℹ️' }
};

export default function PatientConsultations() {
  const [consultations, setConsultations] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState('all'); // all, pending, completed

  useEffect(() => {
    loadConsultations();
  }, []);

  const loadConsultations = async () => {
    try {
      const res = await api.get('/api/patient/my-consultations');
      setConsultations(res.data.consultations || []);
      setLoading(false);
    } catch (err) {
      console.error('Error loading consultations:', err);
      setLoading(false);
    }
  };

  const filteredConsultations = consultations.filter(consult => {
    if (filter === 'all') return true;
    if (filter === 'pending') return consult.status === 'pending' || consult.status === 'in_progress';
    if (filter === 'completed') return consult.status === 'completed';
    return true;
  });

  const getStatusBadge = (status) => {
    const token = statusTokens[status] || statusTokens.pending;
    return (
      <span className={`status-pill ${token.tone}`}>
        {token.icon} {token.label}
      </span>
    );
  };

  const getUrgencyBadge = (urgency) => {
    const token = urgencyTokens[urgency] || urgencyTokens.medium;
    return (
      <span className={token.className}>
        {token.icon} {token.label}
      </span>
    );
  };

  if (loading) {
    return (
      <div className="container-modern" style={{ paddingTop: '3rem', textAlign: 'center' }}>
        <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
        <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải danh sách tư vấn...</p>
      </div>
    );
  }

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <div>
          <h1 className="page-header-modern-title">💬 Yêu cầu Tư vấn của Tôi</h1>
          <p className="page-header-modern-subtitle">Theo dõi trạng thái yêu cầu và phản hồi từ bác sĩ</p>
        </div>
        <Link to="/patient/my-predictions" className="btn-modern btn-modern-primary">
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>←</span>
            <span>Quay lại Chẩn đoán</span>
          </span>
        </Link>
      </div>

      {/* Filter Tabs */}
      <div className="flex gap-sm mb-xl" style={{ flexWrap: 'wrap' }}>
        <button
          className={`btn-modern ${filter === 'all' ? 'btn-modern-primary' : 'btn-modern-outline'}`}
          onClick={() => setFilter('all')}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>Tất cả</span>
            <span className="badge-modern badge-modern-primary">{consultations.length}</span>
          </span>
        </button>
        <button
          className={`btn-modern ${filter === 'pending' ? 'btn-modern-primary' : 'btn-modern-outline'}`}
          onClick={() => setFilter('pending')}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>Đang chờ</span>
            <span className="badge-modern badge-modern-warning">
              {consultations.filter(c => c.status === 'pending' || c.status === 'in_progress').length}
            </span>
          </span>
        </button>
        <button
          className={`btn-modern ${filter === 'completed' ? 'btn-modern-primary' : 'btn-modern-outline'}`}
          onClick={() => setFilter('completed')}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>Đã hoàn thành</span>
            <span className="badge-modern badge-modern-success">
              {consultations.filter(c => c.status === 'completed').length}
            </span>
          </span>
        </button>
      </div>

      {filteredConsultations.length === 0 ? (
        <div className="modern-card text-center" style={{ padding: '4rem 2rem' }}>
          <div style={{ fontSize: '4rem', marginBottom: '1rem', color: 'var(--gray-400)' }}>💬</div>
          <h5 style={{ color: 'var(--gray-600)', marginBottom: '0.5rem' }}>
            {filter === 'all' ? 'Chưa có yêu cầu tư vấn' : 'Không có kết quả'}
          </h5>
          <p style={{ color: 'var(--gray-500)' }}>
            {filter === 'all'
              ? 'Bạn chưa có yêu cầu tư vấn nào. Hãy tạo yêu cầu từ trang Chẩn đoán!'
              : `Không có yêu cầu tư vấn nào ở trạng thái ${filter === 'pending' ? 'Đang chờ' : 'Đã hoàn thành'}.`}
          </p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--spacing-xl)' }}>
          {filteredConsultations.map((consult, index) => (
            <div key={consult._id} className="modern-card slide-up" style={{ animationDelay: `${index * 0.1}s` }}>
              <div className="modern-card-body">
                <div className="flex justify-between items-start" style={{ marginBottom: 'var(--spacing-lg)' }}>
                  <div>
                    <div style={{ 
                      fontSize: '0.75rem', 
                      fontWeight: 600, 
                      textTransform: 'uppercase', 
                      color: 'var(--gray-600)',
                      marginBottom: '0.5rem'
                    }}>
                      Bác sĩ phụ trách
                    </div>
                    <div style={{ fontSize: '1.125rem', fontWeight: 600, marginBottom: '0.25rem' }}>
                      👨‍⚕️ {consult.assignedDoctor?.name || 'Đang chỉ định...'}
                    </div>
                    {consult.assignedDoctor?.specialization && (
                      <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>
                        Chuyên khoa: {consult.assignedDoctor.specialization}
                      </div>
                    )}
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--spacing-sm)', alignItems: 'flex-end' }}>
                    <span className={`badge-modern ${
                      consult.status === 'completed' ? 'badge-modern-success' :
                      consult.status === 'in_progress' ? 'badge-modern-primary' :
                      consult.status === 'cancelled' ? 'badge-modern-danger' :
                      'badge-modern-warning'
                    }`}>
                      {statusTokens[consult.status]?.icon} {statusTokens[consult.status]?.label}
                    </span>
                    <span className={`badge-modern ${
                      consult.urgency === 'high' ? 'badge-modern-danger' :
                      consult.urgency === 'medium' ? 'badge-modern-warning' :
                      'badge-modern-primary'
                    }`}>
                      {urgencyTokens[consult.urgency]?.icon} {urgencyTokens[consult.urgency]?.label}
                    </span>
                  </div>
                </div>

                {consult.prediction && (
                  <div style={{ 
                    background: 'var(--gray-50)', 
                    padding: 'var(--spacing-md)', 
                    borderRadius: 'var(--radius-md)',
                    marginBottom: 'var(--spacing-lg)'
                  }}>
                    <strong style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: 'var(--spacing-sm)' }}>
                      <span>📊</span>
                      <span>Liên quan đến chẩn đoán:</span>
                    </strong>
                    <div className="flex justify-between" style={{ flexWrap: 'wrap', fontSize: '0.875rem', color: 'var(--gray-600)' }}>
                      <span>Bệnh: <strong style={{ color: 'var(--gray-900)' }}>{consult.prediction.disease || 'N/A'}</strong></span>
                      <span>Ngày: {new Date(consult.prediction.createdAt).toLocaleDateString('vi-VN')}</span>
                    </div>
                  </div>
                )}

                <div style={{ marginBottom: 'var(--spacing-lg)' }}>
                  <h6 style={{ 
                    color: 'var(--primary-700)', 
                    fontWeight: 600,
                    marginBottom: 'var(--spacing-md)',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.5rem'
                  }}>
                    <span>💬</span>
                    <span>Tin nhắn của bạn</span>
                  </h6>
                  <div style={{ 
                    background: 'var(--gray-50)', 
                    padding: 'var(--spacing-md)', 
                    borderRadius: 'var(--radius-md)'
                  }}>
                    <p style={{ margin: 0 }}>{consult.message || 'Không có tin nhắn'}</p>
                    {consult.symptoms && consult.symptoms.length > 0 && (
                      <div className="flex gap-sm" style={{ marginTop: 'var(--spacing-md)', flexWrap: 'wrap' }}>
                        {consult.symptoms.map((symptom, idx) => (
                          <span key={idx} className="badge-modern badge-modern-primary">{symptom}</span>
                        ))}
                      </div>
                    )}
                  </div>
                  <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)', marginTop: 'var(--spacing-sm)' }}>
                    🕐 Gửi lúc: {new Date(consult.createdAt).toLocaleString('vi-VN')}
                  </div>
                </div>

                {consult.status === 'completed' && consult.response ? (
                  <div style={{ 
                    marginTop: 'var(--spacing-lg)', 
                    paddingTop: 'var(--spacing-lg)',
                    borderTop: '1px solid var(--gray-200)'
                  }}>
                    <h6 style={{ 
                      color: 'var(--success-700)', 
                      fontWeight: 600,
                      marginBottom: 'var(--spacing-md)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>👨‍⚕️</span>
                      <span>Phản hồi từ bác sĩ</span>
                    </h6>
                    <div className="alert-modern alert-modern-success">
                      <div>
                        <p style={{ margin: 0 }}>{consult.response.message}</p>
                        {consult.response.actions && consult.response.actions.length > 0 && (
                          <div style={{ marginTop: 'var(--spacing-md)' }}>
                            <strong>📋 Hướng dẫn:</strong>
                            <ul style={{ margin: 0, marginTop: 'var(--spacing-sm)', paddingLeft: '1.5rem' }}>
                              {consult.response.actions.map((action, idx) => (
                                <li key={idx}>{action}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div style={{ 
                    marginTop: 'var(--spacing-lg)', 
                    paddingTop: 'var(--spacing-lg)',
                    borderTop: '1px solid var(--gray-200)'
                  }}>
                    <h6 style={{ 
                      color: 'var(--gray-600)', 
                      fontWeight: 600,
                      marginBottom: 'var(--spacing-sm)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>⏳</span>
                      <span>Bác sĩ đang xử lý</span>
                    </h6>
                    <p style={{ color: 'var(--gray-600)', margin: 0 }}>
                      Bạn sẽ nhận được thông báo khi có phản hồi.
                    </p>
                  </div>
                )}

                <div className="flex justify-between" style={{ 
                  flexWrap: 'wrap', 
                  fontSize: '0.875rem', 
                  color: 'var(--gray-600)',
                  marginTop: 'var(--spacing-lg)',
                  paddingTop: 'var(--spacing-md)',
                  borderTop: '1px solid var(--gray-200)'
                }}>
                  <span>
                    🕐 Tạo lúc: {new Date(consult.createdAt).toLocaleString('vi-VN')}
                  </span>
                  {consult.response?.responseDate && (
                    <span style={{ color: 'var(--success-700)' }}>
                      ✅ Hoàn thành: {new Date(consult.response.responseDate).toLocaleString('vi-VN')}
                    </span>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
