// frontend/src/pages/DoctorDashboard.js
import React, { useState, useEffect, useContext } from 'react';
import { Link } from 'react-router-dom';
import api from '../services/api';
import UserContext from '../UserContext';

export default function DoctorDashboard() {
  const { user } = useContext(UserContext);
  const [stats, setStats] = useState({
    totalPatients: 0,
    pendingReviews: 0,
    pendingConsultations: 0,
    processedToday: 0
  });
  const [pendingReviews, setPendingReviews] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadDashboardData();
  }, []);

  const loadDashboardData = async () => {
    try {
      const statsRes = await api.get('/api/doctor/dashboard');
      setStats(statsRes.data);

      const reviewsRes = await api.get('/api/doctor/pending-reviews');
      setPendingReviews(reviewsRes.data.predictions || []);
      
      setLoading(false);
    } catch (err) {
      console.error('Error loading dashboard:', err);
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="container-modern" style={{ paddingTop: '3rem', textAlign: 'center' }}>
        <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
        <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải dữ liệu dashboard...</p>
      </div>
    );
  }

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <h1 className="page-header-modern-title">👨‍⚕️ Dashboard Bác sĩ</h1>
        <p className="page-header-modern-subtitle">Xin chào {user?.name}, đây là công việc hôm nay của bạn</p>
      </div>

      {/* Statistics Cards */}
      <div className="grid-modern grid-modern-4 mb-xl">
        <div className="stats-card slide-up" style={{ animationDelay: '0s' }}>
          <div className="stats-card-icon stats-card-icon-primary">
            👥
          </div>
          <div className="stats-card-label">Tổng bệnh nhân</div>
          <div className="stats-card-value">{stats.totalPatients}</div>
        </div>
        <div className="stats-card slide-up" style={{ animationDelay: '0.1s' }}>
          <div className="stats-card-icon stats-card-icon-warning">
            ⏳
          </div>
          <div className="stats-card-label">Chờ duyệt</div>
          <div className="stats-card-value" style={{ color: 'var(--warning-700)' }}>{stats.pendingReviews}</div>
        </div>
        <div className="stats-card slide-up" style={{ animationDelay: '0.2s' }}>
          <div className="stats-card-icon stats-card-icon-danger">
            💬
          </div>
          <div className="stats-card-label">Yêu cầu tư vấn</div>
          <div className="stats-card-value" style={{ color: 'var(--danger-700)' }}>{stats.pendingConsultations}</div>
        </div>
        <div className="stats-card slide-up" style={{ animationDelay: '0.3s' }}>
          <div className="stats-card-icon stats-card-icon-success">
            ✅
          </div>
          <div className="stats-card-label">Đã xử lý hôm nay</div>
          <div className="stats-card-value" style={{ color: 'var(--success-700)' }}>{stats.processedToday}</div>
        </div>
      </div>

      {/* Quick Actions */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.4s' }}>
        <div className="modern-card-body">
          <h5 style={{ marginBottom: 'var(--spacing-lg)', fontWeight: 600 }}>⚡ Hành động nhanh</h5>
          <div className="flex gap-md" style={{ flexWrap: 'wrap' }}>
            <Link to="/doctor/pending-reviews" className="btn-modern btn-modern-primary">
              📋 Chẩn đoán chờ duyệt ({stats.pendingReviews})
            </Link>
            <Link to="/doctor/consultations" className="btn-modern btn-modern-warning">
              💬 Yêu cầu tư vấn ({stats.pendingConsultations})
            </Link>
            <Link to="/dashboard" className="btn-modern btn-modern-outline">
              🔬 Tự chẩn đoán
            </Link>
          </div>
        </div>
      </div>

      {/* Recent Pending Reviews */}
      <div className="modern-card slide-up" style={{ animationDelay: '0.5s' }}>
        <div className="modern-card-header">
          <h5>📋 Chẩn đoán chờ duyệt gần đây</h5>
        </div>
        <div className="modern-card-body">
          {pendingReviews.length === 0 ? (
            <div style={{ textAlign: 'center', padding: '3rem', color: 'var(--gray-500)' }}>
              <div style={{ fontSize: '3rem', marginBottom: '1rem' }}>✅</div>
              <p>Không có chẩn đoán nào chờ duyệt</p>
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table className="table-modern">
                <thead>
                  <tr>
                    <th>Bệnh nhân</th>
                    <th>Ngày</th>
                    <th>Kết quả AI (High Risk)</th>
                    <th>Trạng thái</th>
                    <th>Hành động</th>
                  </tr>
                </thead>
                <tbody>
                  {pendingReviews.slice(0, 10).map(pred => {
                    const highRisk = Object.entries(pred.results?.probabilities || {})
                      .filter(([_, prob]) => prob > 70)
                      .map(([disease, prob]) => `${disease}: ${prob}%`)
                      .join(', ') || 'Không có';
                    
                    return (
                      <tr key={pred._id}>
                        <td style={{ fontWeight: 500 }}>{pred.user?.name || 'Unknown'}</td>
                        <td style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>
                          {new Date(pred.timestamp).toLocaleString('vi-VN')}
                        </td>
                        <td style={{ fontSize: '0.875rem' }}>{highRisk}</td>
                        <td>
                          <span className="badge-modern badge-modern-warning">
                            {pred.status === 'pending_review' ? 'Chờ duyệt' : pred.status}
                          </span>
                        </td>
                        <td>
                          <Link 
                            to={`/doctor/review/${pred._id}`} 
                            className="btn-modern btn-modern-primary"
                            style={{ padding: '0.375rem 0.75rem', fontSize: '0.875rem' }}
                          >
                            Xem & Duyệt
                          </Link>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
