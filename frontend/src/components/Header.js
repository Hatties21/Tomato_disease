import React, { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';

export default function Header() {
  const location = useLocation();
  const [navOpen, setNavOpen] = useState(false);

  const quickLinks = [
    { to: '/tomato-diagnose', label: 'Chẩn đoán' },
    { to: '/tomato-history', label: 'Lịch sử' },
    { to: '/visualization', label: 'Phân tích' }
  ];

  const isActive = (path) => location.pathname.startsWith(path);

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

        {/* No authentication UI - all features are public */}
      </div>
    </header>
  );
}
