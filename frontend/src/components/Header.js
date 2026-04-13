import React, { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';

export default function Header() {
  const location = useLocation();
  const [navOpen, setNavOpen] = useState(false);

  // All users see the same navigation - no authentication
  const quickLinks = [
    { to: '/dashboard', label: 'Chuẩn đoán' },
    { to: '/xray-test', label: '🔬 Test X-quang' },
    { to: '/cardiac-risk', label: '❤️ Rủi ro Tim mạch' },
    { to: '/records', label: 'Hồ sơ bệnh án' }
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
        </nav>

        {/* No authentication UI - all features are public */}
      </div>
    </header>
  );
}
