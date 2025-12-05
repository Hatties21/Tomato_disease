// src/pages/Profile.js
import React, { useState, useEffect, useContext } from 'react';
import { useNavigate } from 'react-router-dom';
import api from '../services/api';
import UserContext from '../UserContext';

export default function Profile() {
  const { user, setUser } = useContext(UserContext);
  const navigate = useNavigate();
  
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  
  const [formData, setFormData] = useState({
    name: '',
    email: '',
    phone: '',
    dateOfBirth: '',
    gender: '',
    address: '',
    specialization: '',
    licenseNumber: ''
  });

  useEffect(() => {
    loadProfile();
  }, []);

  const loadProfile = async () => {
    try {
      const res = await api.get('/api/me');
      setFormData({
        name: res.data.name || '',
        email: res.data.email || '',
        phone: res.data.phone || '',
        dateOfBirth: res.data.dateOfBirth ? res.data.dateOfBirth.split('T')[0] : '',
        gender: res.data.gender || '',
        address: res.data.address || '',
        specialization: res.data.specialization || '',
        licenseNumber: res.data.licenseNumber || ''
      });
      setLoading(false);
    } catch (err) {
      setError('Không thể tải thông tin. Vui lòng thử lại.');
      setLoading(false);
    }
  };

  const handleChange = (e) => {
    setFormData({
      ...formData,
      [e.target.name]: e.target.value
    });
    // Clear messages on change
    setMessage('');
    setError('');
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSaving(true);
    setError('');
    setMessage('');

    try {
      const res = await api.put('/api/profile/update', formData);
      setMessage('✅ Cập nhật thông tin thành công!');
      
      // Update user context
      if (setUser) {
        setUser(prev => ({
          ...prev,
          name: res.data.name,
          email: res.data.email
        }));
      }
      
      // Scroll to top to show message
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(err.message || 'Có lỗi xảy ra. Vui lòng thử lại.');
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="container mt-5">
        <div className="text-center">
          <div className="spinner-border text-primary" role="status">
            <span className="visually-hidden">Đang tải...</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="container mt-5 mb-5">
      <div className="row justify-content-center">
        <div className="col-lg-8">
          <div className="card shadow">
            <div className="card-header bg-primary text-white">
              <h4 className="mb-0">
                <i className="bi bi-person-circle me-2"></i>
                Thông tin cá nhân
              </h4>
            </div>
            <div className="card-body p-4">
              {/* Success Message */}
              {message && (
                <div className="alert alert-success alert-dismissible fade show" role="alert">
                  <i className="bi bi-check-circle-fill me-2"></i>
                  {message}
                  <button type="button" className="btn-close" onClick={() => setMessage('')}></button>
                </div>
              )}

              {/* Error Message */}
              {error && (
                <div className="alert alert-danger alert-dismissible fade show" role="alert">
                  <i className="bi bi-exclamation-triangle-fill me-2"></i>
                  {error}
                  <button type="button" className="btn-close" onClick={() => setError('')}></button>
                </div>
              )}

              <form onSubmit={handleSubmit}>
                {/* Account Info */}
                <div className="mb-4">
                  <h5 className="text-secondary border-bottom pb-2">
                    <i className="bi bi-person-badge me-2"></i>
                    Thông tin tài khoản
                  </h5>
                  
                  <div className="row mt-3">
                    <div className="col-md-6 mb-3">
                      <label className="form-label">
                        Tên đăng nhập <span className="text-muted">(không thể thay đổi)</span>
                      </label>
                      <input
                        type="text"
                        className="form-control"
                        value={user?.username || ''}
                        disabled
                      />
                    </div>
                    
                    <div className="col-md-6 mb-3">
                      <label className="form-label">
                        Vai trò <span className="text-muted">(không thể thay đổi)</span>
                      </label>
                      <input
                        type="text"
                        className="form-control"
                        value={
                          user?.role === 'patient' ? 'Bệnh nhân' :
                          user?.role === 'doctor' ? 'Bác sĩ' :
                          user?.role === 'admin' ? 'Quản trị viên' : ''
                        }
                        disabled
                      />
                    </div>
                  </div>
                </div>

                {/* Personal Info */}
                <div className="mb-4">
                  <h5 className="text-secondary border-bottom pb-2">
                    <i className="bi bi-person-lines-fill me-2"></i>
                    Thông tin cá nhân
                  </h5>
                  
                  <div className="row mt-3">
                    <div className="col-md-6 mb-3">
                      <label className="form-label">
                        Họ và tên <span className="text-danger">*</span>
                      </label>
                      <input
                        type="text"
                        className="form-control"
                        name="name"
                        value={formData.name}
                        onChange={handleChange}
                        required
                      />
                    </div>
                    
                    <div className="col-md-6 mb-3">
                      <label className="form-label">Email</label>
                      <input
                        type="email"
                        className="form-control"
                        name="email"
                        value={formData.email}
                        onChange={handleChange}
                      />
                    </div>
                  </div>

                  <div className="row">
                    <div className="col-md-6 mb-3">
                      <label className="form-label">Số điện thoại</label>
                      <input
                        type="tel"
                        className="form-control"
                        name="phone"
                        value={formData.phone}
                        onChange={handleChange}
                        placeholder="0123456789"
                      />
                    </div>
                    
                    <div className="col-md-6 mb-3">
                      <label className="form-label">Ngày sinh</label>
                      <input
                        type="date"
                        className="form-control"
                        name="dateOfBirth"
                        value={formData.dateOfBirth}
                        onChange={handleChange}
                      />
                    </div>
                  </div>

                  <div className="row">
                    <div className="col-md-6 mb-3">
                      <label className="form-label">Giới tính</label>
                      <select
                        className="form-select"
                        name="gender"
                        value={formData.gender}
                        onChange={handleChange}
                      >
                        <option value="">-- Chọn giới tính --</option>
                        <option value="male">Nam</option>
                        <option value="female">Nữ</option>
                        <option value="other">Khác</option>
                      </select>
                    </div>
                    
                    <div className="col-md-6 mb-3">
                      <label className="form-label">Địa chỉ</label>
                      <input
                        type="text"
                        className="form-control"
                        name="address"
                        value={formData.address}
                        onChange={handleChange}
                        placeholder="Địa chỉ của bạn"
                      />
                    </div>
                  </div>
                </div>

                {/* Doctor-specific fields */}
                {user?.role === 'doctor' && (
                  <div className="mb-4">
                    <h5 className="text-secondary border-bottom pb-2">
                      <i className="bi bi-file-medical me-2"></i>
                      Thông tin chuyên môn
                    </h5>
                    
                    <div className="row mt-3">
                      <div className="col-md-6 mb-3">
                        <label className="form-label">Chuyên khoa</label>
                        <input
                          type="text"
                          className="form-control"
                          name="specialization"
                          value={formData.specialization}
                          onChange={handleChange}
                          placeholder="VD: Tim mạch, Nội khoa..."
                        />
                      </div>
                      
                      <div className="col-md-6 mb-3">
                        <label className="form-label">Số giấy phép hành nghề</label>
                        <input
                          type="text"
                          className="form-control"
                          name="licenseNumber"
                          value={formData.licenseNumber}
                          onChange={handleChange}
                          placeholder="Số GPHHN"
                        />
                      </div>
                    </div>
                  </div>
                )}

                {/* Action Buttons */}
                <div className="d-flex justify-content-between align-items-center mt-4 pt-3 border-top">
                  <button
                    type="button"
                    className="btn btn-outline-secondary"
                    onClick={() => navigate(-1)}
                  >
                    <i className="bi bi-arrow-left me-2"></i>
                    Quay lại
                  </button>
                  
                  <div>
                    <button
                      type="button"
                      className="btn btn-outline-primary me-2"
                      onClick={() => navigate('/change-password')}
                    >
                      <i className="bi bi-key me-2"></i>
                      Đổi mật khẩu
                    </button>
                    
                    <button
                      type="submit"
                      className="btn btn-primary"
                      disabled={saving}
                    >
                      {saving ? (
                        <>
                          <span className="spinner-border spinner-border-sm me-2"></span>
                          Đang lưu...
                        </>
                      ) : (
                        <>
                          <i className="bi bi-save me-2"></i>
                          Lưu thay đổi
                        </>
                      )}
                    </button>
                  </div>
                </div>
              </form>
            </div>
          </div>

          {/* Info Notice */}
          <div className="alert alert-info mt-3">
            <i className="bi bi-info-circle me-2"></i>
            <strong>Lưu ý:</strong> Tên đăng nhập và vai trò không thể thay đổi. 
            Nếu cần thay đổi, vui lòng liên hệ quản trị viên.
          </div>
        </div>
      </div>
    </div>
  );
}
