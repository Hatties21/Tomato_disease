import React, { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';

const newsLinks = [
  { to: '/news/hospital-activity', label: 'Tin hoạt động Bệnh viện' },
  { to: '/news/general-medicine', label: 'Y học thường thức' },
  { to: '/news/specialist-article', label: 'Bài viết chuyên môn' },
  { to: '/news/industry', label: 'Tin trong ngành' },
  { to: '/news/notice', label: 'Thông báo & mời thầu' },
  { to: '/news/training', label: 'Đào tạo - Chỉ đạo tuyến' },
  { to: '/news/technique', label: 'Kỹ thuật mới' },
  { to: '/news/image-lib', label: 'Thư viện hình ảnh' },
  { to: '/news/video-lib', label: 'Thư viện video' }
];

export default function Header() {
  const location = useLocation();
  const [newsOpen, setNewsOpen] = useState(false);
  const [navOpen, setNavOpen] = useState(false);

  // All users see the same navigation - no authentication
  const quickLinks = [
    { to: '/dashboard', label: 'Chuẩn đoán' },
    { to: '/xray-test', label: '🔬 Test X-quang' },
    { to: '/records', label: 'Hồ sơ bệnh án' },
    { to: '/history', label: 'Lịch sử' }
  ];

  const utilityLinks = [
    { to: '/appointment', label: 'Hẹn khám' },
    { to: '/help', label: 'Trợ giúp' }
  ];

  const isActive = (path) => location.pathname.startsWith(path);

  return (
    <header className="app-header">
      <div className="nav-container">
        <Link to="/" className="brand-mark">
          <span>HP</span>
          <div>
            <div>Health Predictor</div>
            <small className="text-muted-soft">Chẩn đoán thông minh</small>
          </div>
        </Link>

        <button
          className="nav-toggle"
          aria-label="Toggle navigation"
          onClick={() => setNavOpen(prev => !prev)}
        >
          <i className="bi bi-list"></i>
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

          <div
            className={`nav-dropdown ${newsOpen ? 'open' : ''}`}
            onMouseEnter={() => setNewsOpen(true)}
            onMouseLeave={() => setNewsOpen(false)}
          >
            <button type="button" onClick={() => setNewsOpen(prev => !prev)}>
              Tin tức <i className="bi bi-chevron-down ms-1"></i>
            </button>
            <div className="nav-dropdown-panel surface-panel">
              {newsLinks.map(link => (
                <Link key={link.to} to={link.to} onClick={() => setNewsOpen(false)}>
                  {link.label}
                </Link>
              ))}
            </div>
          </div>

          {utilityLinks.map(link => (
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

        {/* No authentication UI - all features are public */}
      </div>
    </header>
  );
}
