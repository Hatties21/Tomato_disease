// src/pages/ChangePassword.js
import React, { useState, useContext } from 'react';
import { useNavigate } from 'react-router-dom';
import api from '../services/api';
import UserContext from '../UserContext';

export default function ChangePassword() {
  const { user } = useContext(UserContext);
  const navigate = useNavigate();
  
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [showPasswords, setShowPasswords] = useState({
    current: false,
    new: false,
    confirm: false
  });
  
  const [formData, setFormData] = useState({
    currentPassword: '',
    newPassword: '',
    confirmPassword: ''
  });

  const [validations, setValidations] = useState({
    minLength: false,
    hasUpperCase: false,
    hasLowerCase: false,
    hasNumber: false,
    hasSpecialChar: false
  });

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData({
      ...formData,
      [name]: value
    });
    
    // Clear messages on change
    setMessage('');
    setError('');

    // Validate new password
    if (name === 'newPassword') {
      setValidations({
        minLength: value.length >= 8,
        hasUpperCase: /[A-Z]/.test(value),
        hasLowerCase: /[a-z]/.test(value),
        hasNumber: /[0-9]/.test(value),
        hasSpecialChar: /[!@#$%^&*(),.?":{}|<>]/.test(value)
      });
    }
  };

  const togglePasswordVisibility = (field) => {
    setShowPasswords({
      ...showPasswords,
      [field]: !showPasswords[field]
    });
  };

  const validateForm = () => {
    if (!formData.currentPassword) {
      setError('Vui lòng nhập mật khẩu hiện tại');
      return false;
    }

    if (!formData.newPassword) {
      setError('Vui lòng nhập mật khẩu mới');
      return false;
    }

    if (formData.newPassword.length < 8) {
      setError('Mật khẩu mới phải có ít nhất 8 ký tự');
      return false;
    }

    if (!Object.values(validations).every(v => v)) {
      setError('Mật khẩu mới chưa đủ mạnh. Vui lòng kiểm tra các yêu cầu bên dưới.');
      return false;
    }

    if (formData.newPassword !== formData.confirmPassword) {
      setError('Mật khẩu xác nhận không khớp');
      return false;
    }

    if (formData.currentPassword === formData.newPassword) {
      setError('Mật khẩu mới không được trùng với mật khẩu hiện tại');
      return false;
    }

    return true;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (!validateForm()) {
      return;
    }

    setLoading(true);
    setError('');
    setMessage('');

    try {
      await api.post('/api/profile/change-password', {
        currentPassword: formData.currentPassword,
        newPassword: formData.newPassword
      });
      
      setMessage('✅ Đổi mật khẩu thành công! Vui lòng đăng nhập lại với mật khẩu mới.');
      
      // Reset form
      setFormData({
        currentPassword: '',
        newPassword: '',
        confirmPassword: ''
      });
      
      // Redirect to login after 3 seconds
      setTimeout(() => {
        navigate('/login');
      }, 3000);
      
    } catch (err) {
      setError(err.message || 'Có lỗi xảy ra. Vui lòng thử lại.');
    } finally {
      setLoading(false);
    }
  };

  const getPasswordStrength = () => {
    const password = formData.newPassword;
    if (!password) return { label: '', color: '', width: 0 };
    
    const validCount = Object.values(validations).filter(v => v).length;
    
    if (validCount <= 2) {
      return { label: 'Yếu', color: 'danger', width: 25 };
    } else if (validCount === 3) {
      return { label: 'Trung bình', color: 'warning', width: 50 };
    } else if (validCount === 4) {
      return { label: 'Tốt', color: 'info', width: 75 };
    } else {
      return { label: 'Rất tốt', color: 'success', width: 100 };
    }
  };

  const strength = getPasswordStrength();

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      <div style={{ maxWidth: '600px', margin: '0 auto' }}>
        <div className="modern-card fade-in">
          <div className="modern-card-header" style={{ background: 'linear-gradient(135deg, var(--warning-600), var(--warning-700))' }}>
            <h4 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'white' }}>
              <span>🔑</span>
              <span>Đổi mật khẩu</span>
            </h4>
          </div>
          <div className="modern-card-body">
            {/* Success Message */}
            {message && (
              <div className="alert-modern alert-modern-success" style={{ marginBottom: 'var(--spacing-lg)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span style={{ fontSize: '1.25rem' }}>✅</span>
                  <span>{message}</span>
                  <button 
                    onClick={() => setMessage('')}
                    style={{
                      marginLeft: 'auto',
                      background: 'none',
                      border: 'none',
                      fontSize: '1.25rem',
                      cursor: 'pointer',
                      color: 'var(--success-700)'
                    }}
                  >
                    ×
                  </button>
                </div>
              </div>
            )}

            {/* Error Message */}
            {error && (
              <div className="alert-modern alert-modern-danger" style={{ marginBottom: 'var(--spacing-lg)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span style={{ fontSize: '1.25rem' }}>⚠️</span>
                  <span>{error}</span>
                  <button 
                    onClick={() => setError('')}
                    style={{
                      marginLeft: 'auto',
                      background: 'none',
                      border: 'none',
                      fontSize: '1.25rem',
                      cursor: 'pointer',
                      color: 'var(--danger-700)'
                    }}
                  >
                    ×
                  </button>
                </div>
              </div>
            )}

            {/* User Info */}
            <div className="alert-modern alert-modern-info" style={{ marginBottom: 'var(--spacing-xl)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                <span style={{ fontSize: '2.5rem' }}>👤</span>
                <div>
                  <div style={{ fontWeight: 600, fontSize: '1rem' }}>{user?.name}</div>
                  <div style={{ color: 'var(--gray-600)', fontSize: '0.875rem' }}>@{user?.username}</div>
                </div>
              </div>
            </div>

            <form onSubmit={handleSubmit}>
              {/* Current Password */}
              <div style={{ marginBottom: 'var(--spacing-xl)' }}>
                <label className="input-label">
                  Mật khẩu hiện tại <span style={{ color: 'var(--danger-600)' }}>*</span>
                </label>
                <div style={{ position: 'relative' }}>
                  <input
                    type={showPasswords.current ? 'text' : 'password'}
                    className="input-modern"
                    name="currentPassword"
                    value={formData.currentPassword}
                    onChange={handleChange}
                    placeholder="Nhập mật khẩu hiện tại"
                    style={{ paddingLeft: '2.5rem', paddingRight: '2.5rem' }}
                    required
                  />
                  <span style={{
                    position: 'absolute',
                    left: '0.75rem',
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--gray-500)',
                    fontSize: '1rem'
                  }}>
                    🔒
                  </span>
                  <button
                    type="button"
                    onClick={() => togglePasswordVisibility('current')}
                    style={{
                      position: 'absolute',
                      right: '0.75rem',
                      top: '50%',
                      transform: 'translateY(-50%)',
                      background: 'none',
                      border: 'none',
                      cursor: 'pointer',
                      color: 'var(--gray-500)',
                      fontSize: '1rem',
                      padding: '0.25rem'
                    }}
                  >
                    {showPasswords.current ? '👁️' : '👁️‍🗨️'}
                  </button>
                </div>
              </div>

              {/* New Password */}
              <div style={{ marginBottom: 'var(--spacing-md)' }}>
                <label className="input-label">
                  Mật khẩu mới <span style={{ color: 'var(--danger-600)' }}>*</span>
                </label>
                <div style={{ position: 'relative' }}>
                  <input
                    type={showPasswords.new ? 'text' : 'password'}
                    className="input-modern"
                    name="newPassword"
                    value={formData.newPassword}
                    onChange={handleChange}
                    placeholder="Nhập mật khẩu mới"
                    style={{ paddingLeft: '2.5rem', paddingRight: '2.5rem' }}
                    required
                  />
                  <span style={{
                    position: 'absolute',
                    left: '0.75rem',
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--gray-500)',
                    fontSize: '1rem'
                  }}>
                    🛡️
                  </span>
                  <button
                    type="button"
                    onClick={() => togglePasswordVisibility('new')}
                    style={{
                      position: 'absolute',
                      right: '0.75rem',
                      top: '50%',
                      transform: 'translateY(-50%)',
                      background: 'none',
                      border: 'none',
                      cursor: 'pointer',
                      color: 'var(--gray-500)',
                      fontSize: '1rem',
                      padding: '0.25rem'
                    }}
                  >
                    {showPasswords.new ? '👁️' : '👁️‍🗨️'}
                  </button>
                </div>
                
                {/* Password Strength Meter */}
                {formData.newPassword && (
                  <div style={{ marginTop: 'var(--spacing-sm)' }}>
                    <div className="flex justify-between items-center" style={{ marginBottom: '0.25rem' }}>
                      <span style={{ fontSize: '0.875rem', color: 'var(--gray-600)' }}>Độ mạnh mật khẩu:</span>
                      <span style={{ 
                        fontSize: '0.875rem', 
                        fontWeight: 700,
                        color: strength.color === 'danger' ? 'var(--danger-700)' :
                               strength.color === 'warning' ? 'var(--warning-700)' :
                               strength.color === 'info' ? 'var(--primary-700)' :
                               'var(--success-700)'
                      }}>
                        {strength.label}
                      </span>
                    </div>
                    <div className="progress-modern" style={{ height: '6px' }}>
                      <div
                        className={`progress-modern-bar ${
                          strength.color === 'danger' ? 'progress-modern-bar-danger' :
                          strength.color === 'warning' ? 'progress-modern-bar-warning' :
                          strength.color === 'info' ? 'progress-modern-bar-primary' :
                          'progress-modern-bar-success'
                        }`}
                        style={{ width: `${strength.width}%` }}
                      ></div>
                    </div>
                  </div>
                )}
              </div>

              {/* Password Requirements */}
              {formData.newPassword && (
                <div style={{ marginBottom: 'var(--spacing-xl)' }}>
                  <div style={{ fontSize: '0.875rem', color: 'var(--gray-600)', marginBottom: 'var(--spacing-sm)' }}>
                    Yêu cầu mật khẩu:
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.375rem', fontSize: '0.875rem' }}>
                    <div style={{ 
                      color: validations.minLength ? 'var(--success-700)' : 'var(--gray-500)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>{validations.minLength ? '✅' : '⭕'}</span>
                      <span>Ít nhất 8 ký tự</span>
                    </div>
                    <div style={{ 
                      color: validations.hasUpperCase ? 'var(--success-700)' : 'var(--gray-500)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>{validations.hasUpperCase ? '✅' : '⭕'}</span>
                      <span>Có chữ hoa (A-Z)</span>
                    </div>
                    <div style={{ 
                      color: validations.hasLowerCase ? 'var(--success-700)' : 'var(--gray-500)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>{validations.hasLowerCase ? '✅' : '⭕'}</span>
                      <span>Có chữ thường (a-z)</span>
                    </div>
                    <div style={{ 
                      color: validations.hasNumber ? 'var(--success-700)' : 'var(--gray-500)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>{validations.hasNumber ? '✅' : '⭕'}</span>
                      <span>Có số (0-9)</span>
                    </div>
                    <div style={{ 
                      color: validations.hasSpecialChar ? 'var(--success-700)' : 'var(--gray-500)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem'
                    }}>
                      <span>{validations.hasSpecialChar ? '✅' : '⭕'}</span>
                      <span>Có ký tự đặc biệt (!@#$%^&*)</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Confirm Password */}
              <div style={{ marginBottom: 'var(--spacing-xl)' }}>
                <label className="input-label">
                  Xác nhận mật khẩu mới <span style={{ color: 'var(--danger-600)' }}>*</span>
                </label>
                <div style={{ position: 'relative' }}>
                  <input
                    type={showPasswords.confirm ? 'text' : 'password'}
                    className="input-modern"
                    name="confirmPassword"
                    value={formData.confirmPassword}
                    onChange={handleChange}
                    placeholder="Nhập lại mật khẩu mới"
                    style={{ paddingLeft: '2.5rem', paddingRight: '2.5rem' }}
                    required
                  />
                  <span style={{
                    position: 'absolute',
                    left: '0.75rem',
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--gray-500)',
                    fontSize: '1rem'
                  }}>
                    ✅
                  </span>
                  <button
                    type="button"
                    onClick={() => togglePasswordVisibility('confirm')}
                    style={{
                      position: 'absolute',
                      right: '0.75rem',
                      top: '50%',
                      transform: 'translateY(-50%)',
                      background: 'none',
                      border: 'none',
                      cursor: 'pointer',
                      color: 'var(--gray-500)',
                      fontSize: '1rem',
                      padding: '0.25rem'
                    }}
                  >
                    {showPasswords.confirm ? '👁️' : '👁️‍🗨️'}
                  </button>
                </div>
                {formData.confirmPassword && formData.newPassword !== formData.confirmPassword && (
                  <div style={{ 
                    fontSize: '0.875rem', 
                    color: 'var(--danger-700)', 
                    marginTop: '0.5rem',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.25rem'
                  }}>
                    <span>⚠️</span>
                    <span>Mật khẩu không khớp</span>
                  </div>
                )}
                {formData.confirmPassword && formData.newPassword === formData.confirmPassword && (
                  <div style={{ 
                    fontSize: '0.875rem', 
                    color: 'var(--success-700)', 
                    marginTop: '0.5rem',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.25rem'
                  }}>
                    <span>✅</span>
                    <span>Mật khẩu khớp</span>
                  </div>
                )}
              </div>

              {/* Action Buttons */}
              <div className="flex justify-between items-center" style={{ 
                marginTop: 'var(--spacing-xl)', 
                paddingTop: 'var(--spacing-lg)',
                borderTop: '1px solid var(--gray-200)'
              }}>
                <button
                  type="button"
                  className="btn-modern btn-modern-outline"
                  onClick={() => navigate('/profile')}
                >
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span>←</span>
                    <span>Quay lại</span>
                  </span>
                </button>
                
                <button
                  type="submit"
                  className="btn-modern btn-modern-warning"
                  disabled={loading}
                >
                  {loading ? (
                    <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <span className="spinner-modern" style={{ width: '1rem', height: '1rem' }}></span>
                      <span>Đang xử lý...</span>
                    </span>
                  ) : (
                    <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <span>🔑</span>
                      <span>Đổi mật khẩu</span>
                    </span>
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>

        {/* Security Tips */}
        <div className="alert-modern alert-modern-warning slide-up" style={{ marginTop: 'var(--spacing-lg)', animationDelay: '0.1s' }}>
          <div>
            <div style={{ 
              fontWeight: 600, 
              marginBottom: 'var(--spacing-sm)',
              display: 'flex',
              alignItems: 'center',
              gap: '0.5rem'
            }}>
              <span>🛡️</span>
              <span>Lưu ý bảo mật:</span>
            </div>
            <ul style={{ 
              margin: 0, 
              paddingLeft: '1.5rem',
              display: 'flex',
              flexDirection: 'column',
              gap: '0.375rem'
            }}>
              <li>Không sử dụng mật khẩu đã từng bị lộ</li>
              <li>Không chia sẻ mật khẩu với bất kỳ ai</li>
              <li>Thay đổi mật khẩu định kỳ (3-6 tháng/lần)</li>
              <li>Không sử dụng cùng mật khẩu cho nhiều tài khoản</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
