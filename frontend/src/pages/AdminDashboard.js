// frontend/src/pages/AdminDashboard.js
import React, { useState, useEffect, useContext } from 'react';
import api from '../services/api';
import UserContext from '../UserContext';

export default function AdminDashboard() {
  const { user } = useContext(UserContext);
  const [stats, setStats] = useState({});
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const [statsRes, usersRes] = await Promise.all([
        api.get('/api/admin/statistics'),
        api.get('/api/admin/users')
      ]);
      
      setStats(statsRes.data);
      setUsers(usersRes.data.users || []);
      setLoading(false);
    } catch (err) {
      console.error('Error loading admin data:', err);
      setLoading(false);
    }
  };

  const handleToggleActive = async (userId, currentStatus) => {
    if (!window.confirm('Bạn có chắc muốn thay đổi trạng thái?')) return;
    
    try {
      await api.put(`/api/admin/users/${userId}/status`, {
        isActive: !currentStatus
      });
      alert('Đã cập nhật trạng thái');
      loadData();
    } catch (err) {
      console.error('Error updating status:', err);
      alert('Lỗi khi cập nhật');
    }
  };

  const handleVerifyDoctor = async (userId) => {
    if (!window.confirm('Xác thực tài khoản bác sĩ này?')) return;
    
    try {
      await api.put(`/api/admin/users/${userId}/status`, {
        isVerified: true,
        isActive: true
      });
      alert('Đã xác thực bác sĩ');
      loadData();
    } catch (err) {
      console.error('Error verifying doctor:', err);
      alert('Lỗi khi xác thực');
    }
  };

  const handleChangeRole = async (userId) => {
    const newRole = prompt('Nhập role mới (patient/doctor/admin):');
    if (!newRole || !['patient', 'doctor', 'admin'].includes(newRole)) {
      alert('Role không hợp lệ');
      return;
    }
    
    try {
      await api.put(`/api/admin/users/${userId}/role`, { role: newRole });
      alert('Đã đổi role');
      loadData();
    } catch (err) {
      console.error('Error changing role:', err);
      alert('Lỗi khi đổi role');
    }
  };

  if (loading) {
    return (
      <div className="container-modern" style={{ paddingTop: '3rem', textAlign: 'center' }}>
        <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
        <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải dữ liệu...</p>
      </div>
    );
  }

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <h1 className="page-header-modern-title">👨‍💼 Admin Dashboard</h1>
        <p className="page-header-modern-subtitle">Xin chào {user?.name}, quản lý hệ thống</p>
      </div>

      {/* Statistics Cards */}
      <div className="grid-modern grid-modern-4 mb-xl">
        <div className="stats-card slide-up" style={{ animationDelay: '0s' }}>
          <div className="stats-card-icon stats-card-icon-primary">
            👥
          </div>
          <div className="stats-card-label">Tổng Users</div>
          <div className="stats-card-value">{stats.totalUsers || 0}</div>
        </div>
        <div className="stats-card slide-up" style={{ animationDelay: '0.1s' }}>
          <div className="stats-card-icon stats-card-icon-primary">
            🏥
          </div>
          <div className="stats-card-label">Bệnh nhân</div>
          <div className="stats-card-value" style={{ color: 'var(--primary-700)' }}>{stats.totalPatients || 0}</div>
        </div>
        <div className="stats-card slide-up" style={{ animationDelay: '0.2s' }}>
          <div className="stats-card-icon stats-card-icon-success">
            👨‍⚕️
          </div>
          <div className="stats-card-label">Bác sĩ</div>
          <div className="stats-card-value" style={{ color: 'var(--success-700)' }}>{stats.totalDoctors || 0}</div>
        </div>
        <div className="stats-card slide-up" style={{ animationDelay: '0.3s' }}>
          <div className="stats-card-icon stats-card-icon-warning">
            📊
          </div>
          <div className="stats-card-label">Chẩn đoán</div>
          <div className="stats-card-value" style={{ color: 'var(--warning-700)' }}>{stats.totalPredictions || 0}</div>
        </div>
      </div>

      {/* Users Management */}
      <div className="modern-card slide-up" style={{ animationDelay: '0.4s' }}>
        <div className="modern-card-header">
          <h5>👥 Quản lý Users</h5>
        </div>
        <div className="modern-card-body">
          <div style={{ overflowX: 'auto' }}>
            <table className="table-modern">
              <thead>
                <tr>
                  <th>Username</th>
                  <th>Tên</th>
                  <th>Email</th>
                  <th>Role</th>
                  <th>Trạng thái</th>
                  <th>Verified</th>
                  <th>Hành động</th>
                </tr>
              </thead>
              <tbody>
                {users.map(u => (
                  <tr key={u._id}>
                    <td style={{ fontWeight: 500 }}>{u.username}</td>
                    <td>{u.name}</td>
                    <td style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>{u.email || 'N/A'}</td>
                    <td>
                      <span className={`badge-modern ${
                        u.role === 'admin' ? 'badge-modern-danger' :
                        u.role === 'doctor' ? 'badge-modern-success' :
                        'badge-modern-primary'
                      }`}>
                        {u.role}
                      </span>
                    </td>
                    <td>
                      <span className={`badge-modern ${u.isActive ? 'badge-modern-success' : 'badge-modern-gray'}`}>
                        {u.isActive ? 'Active' : 'Inactive'}
                      </span>
                    </td>
                    <td>
                      {u.role === 'doctor' && (
                        <span className={`badge-modern ${u.isVerified ? 'badge-modern-success' : 'badge-modern-warning'}`}>
                          {u.isVerified ? 'Verified' : 'Pending'}
                        </span>
                      )}
                    </td>
                    <td>
                      <div className="flex gap-sm">
                        {u.role === 'doctor' && !u.isVerified && (
                          <button 
                            className="btn-modern btn-modern-success"
                            style={{ padding: '0.375rem 0.75rem', fontSize: '0.875rem' }}
                            onClick={() => handleVerifyDoctor(u._id)}
                          >
                            ✅ Verify
                          </button>
                        )}
                        <button 
                          className={`btn-modern ${u.isActive ? 'btn-modern-warning' : 'btn-modern-success'}`}
                          style={{ padding: '0.375rem 0.75rem', fontSize: '0.875rem' }}
                          onClick={() => handleToggleActive(u._id, u.isActive)}
                        >
                          {u.isActive ? '⏸️' : '▶️'}
                        </button>
                        <button 
                          className="btn-modern btn-modern-outline"
                          style={{ padding: '0.375rem 0.75rem', fontSize: '0.875rem' }}
                          onClick={() => handleChangeRole(u._id)}
                        >
                          🔄 Role
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
