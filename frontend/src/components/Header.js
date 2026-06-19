import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';

export default function Header() {
  const location = useLocation();
  const navigate = useNavigate();
  const { user, isAuthenticated, logout } = useAuth();
  const [navOpen, setNavOpen] = useState(false);

  const quickLinks = [
    { to: '/tomato-diagnose', label: 'Chẩn đoán' },
    { to: '/tomato-diagnose-batch', label: 'Đa ảnh' },
    { to: '/tomato-history', label: 'Lịch sử' },
    { to: '/compare', label: 'So sánh' },
    { to: '/report', label: 'Báo cáo' },
    { to: '/visualization', label: 'Phân tích' }
  ];

  const isActive = (path) => location.pathname === path || location.pathname.startsWith(`${path}/`);

  return (
    <header className="app-header">
      <div className="nav-container">
        <Link to="/" className="brand-mark">
          <div>
            <div>Tomato Diagnosis</div>
            <small className="text-muted-soft">Hệ thống hỗ trợ chẩn đoán lá cà chua</small>
          </div>
        </Link>

        <button
          className="nav-toggle"
          aria-label="Toggle navigation"
          aria-expanded={navOpen}
          onClick={() => setNavOpen(prev => !prev)}
        >
          Menu
        </button>

        <nav className={`app-nav ${navOpen ? 'open' : ''}`}>
          {quickLinks.map(link => (
            <Link
              key={link.to}
              to={link.to}
              className={isActive(link.to) ? 'active' : ''}
              onClick={() => setNavOpen(false)}
            >
              {link.label}
            </Link>
          ))}
        </nav>

        <div className="auth-nav">
          {isAuthenticated ? (
            <>
              <span className="user-greeting">Xin chào, <strong>{user.name}</strong></span>
              <button className="btn-logout" onClick={() => { logout(); navigate('/'); }}>Đăng xuất</button>
            </>
          ) : (
            <>
              <Link to="/login" className="btn-login">Đăng nhập</Link>
              <Link to="/register" className="btn-register">Đăng ký</Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
