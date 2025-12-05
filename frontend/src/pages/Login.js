// frontend/src/pages/Login.js
import React, { useState, useContext } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import api from '../services/api';
import UserContext from '../UserContext';
import '../styles/glassmorphism-auth.css';

// Import images
import bgImage from '../assets/auth/bg.jpg';
import treesImage from '../assets/auth/trees.png';
import girlImage from '../assets/auth/girl.png';
import leaf1 from '../assets/auth/leaf_01.png';
import leaf2 from '../assets/auth/leaf_02.png';
import leaf3 from '../assets/auth/leaf_03.png';
import leaf4 from '../assets/auth/leaf_04.png';

export default function Login() {
  const [form, setForm] = useState({ username: '', password: '' });
  const [errors, setErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState({ type: '', text: '' });
  const { setUser } = useContext(UserContext);
  const navigate = useNavigate();

  const handleChange = e => {
    const { name, value } = e.target;
    setForm(f => ({ ...f, [name]: value }));
    // Clear error when user types
    if (errors[name]) {
      setErrors(prev => ({ ...prev, [name]: '' }));
    }
  };

  const validate = () => {
    const newErrors = {};
    
    if (!form.username.trim()) {
      newErrors.username = 'Username hoặc email là bắt buộc';
    }
    
    if (!form.password) {
      newErrors.password = 'Mật khẩu là bắt buộc';
    } else if (form.password.length < 6) {
      newErrors.password = 'Mật khẩu phải có ít nhất 6 ký tự';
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
      const res = await api.post('/login', form);
      
      const userData = {
        name: res.data.name,
        role: res.data.role,
        userId: res.data.userId
      };
      setUser(userData);
      
      setMessage({ type: 'success', text: 'Đăng nhập thành công! Đang chuyển hướng...' });
      
      // Redirect after short delay
      setTimeout(() => {
        if (res.data.role === 'admin') {
          navigate('/admin/dashboard');
        } else if (res.data.role === 'doctor') {
          navigate('/doctor/dashboard');
        } else {
          navigate('/dashboard');
        }
      }, 1000);
      
    } catch (err) {
      console.error(err);
      setMessage({ 
        type: 'error', 
        text: err.response?.data?.error || 'Đăng nhập thất bại. Vui lòng kiểm tra lại thông tin.' 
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

      {/* Login Box */}
      <div className="auth-box">
        <h2>🏥 Đăng nhập</h2>
        <p className="auth-subtitle">Health Predictor - Chẩn đoán thông minh</p>

        {/* Alert Messages */}
        {message.text && (
          <div className={`auth-alert auth-alert-${message.type}`}>
            {message.text}
          </div>
        )}

        <form onSubmit={handleSubmit}>
          {/* Username */}
          <div className={`auth-input-box ${errors.username ? 'error' : ''}`}>
            <label htmlFor="username">Username hoặc Email</label>
            <input
              type="text"
              id="username"
              name="username"
              placeholder="Nhập username hoặc email"
              value={form.username}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.username && (
              <span className="auth-error-message">{errors.username}</span>
            )}
          </div>

          {/* Password */}
          <div className={`auth-input-box ${errors.password ? 'error' : ''}`}>
            <label htmlFor="password">Mật khẩu</label>
            <input
              type="password"
              id="password"
              name="password"
              placeholder="Nhập mật khẩu"
              value={form.password}
              onChange={handleChange}
              disabled={loading}
            />
            {errors.password && (
              <span className="auth-error-message">{errors.password}</span>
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
                Đang đăng nhập...
              </>
            ) : (
              '🔐 Đăng nhập'
            )}
          </button>
        </form>

        {/* Links */}
        <div className="auth-links">
          <Link to="/forgot-password">Quên mật khẩu?</Link>
          <Link to="/register">Đăng ký tài khoản</Link>
        </div>
      </div>
    </section>
  );
}
