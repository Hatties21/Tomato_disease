// frontend/src/pages/Register.js
import React, { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import api from '../services/api';
import '../styles/glassmorphism-auth.css';

// Import images
import bgImage from '../assets/auth/bg.jpg';
import treesImage from '../assets/auth/trees.png';
import girlImage from '../assets/auth/girl.png';
import leaf1 from '../assets/auth/leaf_01.png';
import leaf2 from '../assets/auth/leaf_02.png';
import leaf3 from '../assets/auth/leaf_03.png';
import leaf4 from '../assets/auth/leaf_04.png';

export default function Register() {
  const [form, setForm] = useState({ 
    name: '', 
    username: '', 
    password: '',
    confirmPassword: '',
    email: '',
    role: 'patient'
  });
  const [errors, setErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState({ type: '', text: '' });
  const navigate = useNavigate();

  const handleChange = e => {
    const { name, value } = e.target;
    setForm(f => ({ ...f, [name]: value }));
    // Clear error when user types
    if (errors[name]) {
      setErrors(prev => ({ ...prev, [name]: '' }));
    }
  };

  const handleRoleChange = (role) => {
    setForm(f => ({ ...f, role }));
  };

  const validate = () => {
    const newErrors = {};
    
    if (!form.name.trim()) {
      newErrors.name = 'Họ và tên là bắt buộc';
    } else if (form.name.trim().length < 3) {
      newErrors.name = 'Họ và tên phải có ít nhất 3 ký tự';
    }
    
    if (!form.username.trim()) {
      newErrors.username = 'Username là bắt buộc';
    } else if (form.username.length < 4) {
      newErrors.username = 'Username phải có ít nhất 4 ký tự';
    }
    
    if (form.email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email)) {
      newErrors.email = 'Email không hợp lệ';
    }
    
    if (!form.password) {
      newErrors.password = 'Mật khẩu là bắt buộc';
    } else if (form.password.length < 6) {
      newErrors.password = 'Mật khẩu phải có ít nhất 6 ký tự';
    }
    
    if (!form.confirmPassword) {
      newErrors.confirmPassword = 'Vui lòng xác nhận mật khẩu';
    } else if (form.password !== form.confirmPassword) {
      newErrors.confirmPassword = 'Mật khẩu xác nhận không khớp';
    }
    
    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleSubmit = async e => {
    e.preventDefault();
    
    if (!validate()) {
      return;
    }

    setLoading(true);
    setMessage({ type: '', text: '' });

    try {
      // Remove confirmPassword before sending
      const { confirmPassword, ...registerData } = form;
      const res = await api.post('/register', registerData);
      
      if (form.role === 'doctor' && res.data.needsVerification) {
        setMessage({ 
          type: 'info', 
          text: 'Đăng ký thành công! Tài khoản bác sĩ cần được Admin xác thực trước khi sử dụng. Bạn sẽ được chuyển đến trang đăng nhập.' 
        });
      } else {
        setMessage({ 
          type: 'success', 
          text: 'Đăng ký thành công! Đang chuyển đến trang đăng nhập...' 
        });
      }
      
      // Redirect after delay
      setTimeout(() => {
        navigate('/login');
      }, 2500);
      
    } catch (err) {
      console.error(err);
      setMessage({ 
        type: 'error', 
        text: err.response?.data?.error || 'Đăng ký thất bại. Vui lòng thử lại.' 
      });
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="auth-section">
      {/* Background Image */}
      <img src={bgImage} alt="background" className="auth-bg" />
      
      {/* Trees Overlay */}
      <img src={treesImage} alt="trees" className="auth-trees" />
      
      {/* Animated Girl */}
      <img src={girlImage} alt="character" className="auth-girl" />
      
      {/* Falling Leaves */}
      <div className="auth-leaves">
        <div className="leaves-set">
          <div><img src={leaf1} alt="leaf" /></div>
          <div><img src={leaf2} alt="leaf" /></div>
          <div><img src={leaf3} alt="leaf" /></div>
          <div><img src={leaf4} alt="leaf" /></div>
          <div><img src={leaf1} alt="leaf" /></div>
          <div><img src={leaf2} alt="leaf" /></div>
        </div>
      </div>

      {/* Register Box */}
      <div className="auth-box">
        <h2>📝 Đăng ký</h2>
        <p className="auth-subtitle">Tạo tài khoản mới - Health Predictor</p>

        {/* Alert Messages */}
        {message.text && (
          <div className={`auth-alert auth-alert-${message.type}`}>
            {message.text}
          </div>
        )}

        <form onSubmit={handleSubmit}>
          {/* Name */}
          <div className={`auth-input-box ${errors.name ? 'error' : ''}`}>
            <label htmlFor="name">Họ và tên *</label>
            <input
              type="text"
              id="name"
              name="name"
              placeholder="Nhập họ và tên đầy đủ"
              value={form.name}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.name && (
              <span className="auth-error-message">{errors.name}</span>
            )}
          </div>

          {/* Username */}
          <div className={`auth-input-box ${errors.username ? 'error' : ''}`}>
            <label htmlFor="username">Username *</label>
            <input
              type="text"
              id="username"
              name="username"
              placeholder="Chọn username (dùng để đăng nhập)"
              value={form.username}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.username && (
              <span className="auth-error-message">{errors.username}</span>
            )}
          </div>

          {/* Email */}
          <div className={`auth-input-box ${errors.email ? 'error' : ''}`}>
            <label htmlFor="email">Email (tùy chọn)</label>
            <input
              type="email"
              id="email"
              name="email"
              placeholder="email@example.com"
              value={form.email}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.email && (
              <span className="auth-error-message">{errors.email}</span>
            )}
          </div>

          {/* Password */}
          <div className={`auth-input-box ${errors.password ? 'error' : ''}`}>
            <label htmlFor="password">Mật khẩu *</label>
            <input
              type="password"
              id="password"
              name="password"
              placeholder="Tối thiểu 6 ký tự"
              value={form.password}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.password && (
              <span className="auth-error-message">{errors.password}</span>
            )}
          </div>

          {/* Confirm Password */}
          <div className={`auth-input-box ${errors.confirmPassword ? 'error' : ''}`}>
            <label htmlFor="confirmPassword">Xác nhận mật khẩu *</label>
            <input
              type="password"
              id="confirmPassword"
              name="confirmPassword"
              placeholder="Nhập lại mật khẩu"
              value={form.confirmPassword}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.confirmPassword && (
              <span className="auth-error-message">{errors.confirmPassword}</span>
            )}
          </div>

          {/* Role Selection */}
          <div className="auth-input-box">
            <label>Đăng ký với vai trò *</label>
            <div className="role-selection">
              <div 
                className={`role-option ${form.role === 'patient' ? 'selected' : ''}`}
                onClick={() => handleRoleChange('patient')}
              >
                <input 
                  type="radio" 
                  name="role" 
                  value="patient" 
                  checked={form.role === 'patient'}
                  onChange={() => {}}
                />
                <div className="role-icon">🏥</div>
                <div className="role-label">Bệnh nhân</div>
              </div>
              
              <div 
                className={`role-option ${form.role === 'doctor' ? 'selected' : ''}`}
                onClick={() => handleRoleChange('doctor')}
              >
                <input 
                  type="radio" 
                  name="role" 
                  value="doctor" 
                  checked={form.role === 'doctor'}
                  onChange={() => {}}
                />
                <div className="role-icon">👨‍⚕️</div>
                <div className="role-label">Bác sĩ</div>
              </div>
            </div>
            {form.role === 'doctor' && (
              <div className="auth-alert auth-alert-info" style={{ marginTop: '10px', fontSize: '0.85rem' }}>
                ℹ️ Tài khoản bác sĩ cần được Admin xác thực trước khi sử dụng
              </div>
            )}
          </div>

          {/* Submit Button */}
          <button 
            type="submit" 
            className="auth-submit-btn"
            disabled={loading}
          >
            {loading ? (
              <>
                <span className="spinner-modern"></span>
                Đang đăng ký...
              </>
            ) : (
              '✨ Đăng ký ngay'
            )}
          </button>
        </form>

        {/* Links */}
        <div className="auth-links">
          <span style={{ color: '#2d3748', fontWeight: 500 }}>Đã có tài khoản?</span>
          <Link to="/login">Đăng nhập ngay</Link>
        </div>
      </div>
    </section>
  );
}
