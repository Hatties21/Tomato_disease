import React, { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';

export default function Header() {
  const location = useLocation();
  const [navOpen, setNavOpen] = useState(false);

  // Tomato Disease Detection System - Public Navigation
  const quickLinks = [
    { to: '/tomato-diagnose', label: '🍅 Chẩn đoán' },
    { to: '/tomato-history', label: '📋 Lịch sử' },
    { to: '/visualization', label: '🔬 Visualization' }
  ];

  const isActive = (path) => location.pathname.startsWith(path);

  return (
    <header className="app-header">
      <div className="nav-container">
        <Link to="/" className="brand-mark">
          <span>🍅</span>
          <div>
            <div>Tomato Disease Detector</div>
            <small className="text-muted-soft">Chẩn đoán bệnh cà chua</small>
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
