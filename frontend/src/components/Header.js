import React, { useContext, useState, useEffect, useRef } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import UserContext from '../UserContext';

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

export default function Header({ onLogout }) {
  const { user, notifications, unreadCount, markAsRead, markAllAsRead } = useContext(UserContext);
  const location = useLocation();
  const navigate = useNavigate();
  const [newsOpen, setNewsOpen] = useState(false);
  const [navOpen, setNavOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const notifRef = useRef(null);
  const profileRef = useRef(null);

  // Close notification dropdown when clicking outside
  useEffect(() => {
    function handleClickOutside(event) {
      if (notifRef.current && !notifRef.current.contains(event.target)) {
        setNotifOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Close profile dropdown when clicking outside
  useEffect(() => {
    function handleClickOutside(event) {
      if (profileRef.current && !profileRef.current.contains(event.target)) {
        setProfileOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleNotificationClick = (notification) => {
    if (!notification.isRead) {
      markAsRead(notification._id);
    }
    if (notification.link) {
      navigate(notification.link);
    }
    setNotifOpen(false);
  };

  const formatTimeAgo = (date) => {
    const seconds = Math.floor((new Date() - new Date(date)) / 1000);
    if (seconds < 60) return 'Vừa xong';
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes} phút trước`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours} giờ trước`;
    const days = Math.floor(hours / 24);
    return `${days} ngày trước`;
  };

  const role = user?.role || 'guest';

  const navMap = {
    guest: [
      { to: '/dashboard', label: 'Chuẩn đoán' },
      { to: '/records', label: 'Hồ sơ bệnh án' }
    ],
    patient: [
      { to: '/dashboard', label: 'Chuẩn đoán' },
      { to: '/records', label: 'Hồ sơ bệnh án' },
      { to: '/history', label: 'Lịch sử' },
      { to: '/patient/consultations', label: 'Tư vấn của tôi' }
    ],
    doctor: [
      { to: '/doctor/dashboard', label: 'Dashboard Bác sĩ' },
      { to: '/doctor/pending-reviews', label: 'Chờ duyệt' },
      { to: '/doctor/consultations', label: 'Tư vấn' },
      { to: '/dashboard', label: 'Tự chẩn đoán' }
    ],
    admin: [
      { to: '/admin/dashboard', label: 'Admin' },
      { to: '/doctor/dashboard', label: 'Doctor View' },
      { to: '/dashboard', label: 'Patient View' }
    ]
  };

  const quickLinks = navMap[role] || navMap.guest;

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

        <div className="nav-actions">
          {user ? (
            <>
              {/* Notification Bell */}
              <div className="notification-bell" ref={notifRef}>
                <button 
                  className="btn-icon"
                  onClick={() => setNotifOpen(!notifOpen)}
                  aria-label="Notifications"
                  style={{
                    position: 'relative',
                    background: 'transparent',
                    border: 'none',
                    padding: '8px',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center'
                  }}
                >
                  <i className="bi bi-bell-fill" style={{
                    fontSize: '1.5rem',
                    color: unreadCount > 0 ? '#667eea' : '#424242',
                    transition: 'color 0.2s'
                  }}></i>
                  {unreadCount > 0 && (
                    <span style={{
                      position: 'absolute',
                      top: '2px',
                      right: '2px',
                      background: '#ff4444',
                      color: 'white',
                      borderRadius: '10px',
                      padding: '2px 6px',
                      fontSize: '0.65rem',
                      fontWeight: '700',
                      minWidth: '18px',
                      textAlign: 'center',
                      boxShadow: '0 2px 4px rgba(255, 68, 68, 0.4)',
                      border: '2px solid white'
                    }}>{unreadCount > 99 ? '99+' : unreadCount}</span>
                  )}
                </button>

                {notifOpen && (
                  <div className="notification-dropdown surface-panel">
                    <div className="notification-header">
                      <h6>Thông báo</h6>
                      {unreadCount > 0 && (
                        <button 
                          className="btn-link-sm"
                          onClick={markAllAsRead}
                        >
                          Đánh dấu tất cả đã đọc
                        </button>
                      )}
                    </div>
                    <div className="notification-list">
                      {notifications.length === 0 ? (
                        <div className="notification-empty">
                          <i className="bi bi-bell-slash"></i>
                          <p>Không có thông báo</p>
                        </div>
                      ) : (
                        notifications.slice(0, 10).map(notif => (
                          <div
                            key={notif._id}
                            className={`notification-item ${!notif.isRead ? 'unread' : ''}`}
                            onClick={() => handleNotificationClick(notif)}
                          >
                            <div className="notification-icon">
                              {notif.type === 'prediction_created' && '🔬'}
                              {notif.type === 'prediction_reviewed' && '✅'}
                              {notif.type === 'consultation_requested' && '💬'}
                              {notif.type === 'consultation_responded' && '👨‍⚕️'}
                            </div>
                            <div className="notification-content">
                              <div className="notification-title">{notif.title}</div>
                              <div className="notification-message">{notif.message}</div>
                              <div className="notification-time">{formatTimeAgo(notif.createdAt)}</div>
                            </div>
                            {!notif.isRead && <div className="unread-dot"></div>}
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                )}
              </div>

              {/* Profile Dropdown */}
              <div 
                className={`profile-chip ${profileOpen ? 'open' : ''}`} 
                ref={profileRef}
                onClick={() => setProfileOpen(!profileOpen)}
                style={{
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                  background: 'white',
                  border: '1px solid #e0e0e0',
                  borderRadius: '2rem',
                  padding: '0.375rem 1rem 0.375rem 0.375rem',
                  transition: 'all 0.2s',
                  boxShadow: '0 2px 8px rgba(0, 0, 0, 0.08)'
                }}
              >
                <div className="avatar">{user.name?.charAt(0) || 'U'}</div>
                <div>
                  <div className="fw-semibold">{user.name}</div>
                  <div className="role">{user.role}</div>
                </div>
                <i className={`bi bi-chevron-down text-muted-soft ms-1 ${profileOpen ? 'rotate' : ''}`} style={{
                  transition: 'transform 0.3s ease',
                  transform: profileOpen ? 'rotate(180deg)' : 'rotate(0deg)'
                }} />

                <div className="profile-menu surface-panel">
                  <Link to="/profile" onClick={() => setProfileOpen(false)}>👤 Thông tin cá nhân</Link>
                  <Link to="/change-password" onClick={() => setProfileOpen(false)}>🔒 Đổi mật khẩu</Link>
                  {user.role === 'patient' && (
                    <>
                      <Link to="/patient/my-predictions" onClick={() => setProfileOpen(false)}>📊 Chẩn đoán của tôi</Link>
                      <Link to="/patient/consultations" onClick={() => setProfileOpen(false)}>💬 Tư vấn của tôi</Link>
                    </>
                  )}
                  <button className="btn btn-link text-danger px-0" onClick={onLogout}>
                    🚪 Đăng xuất
                  </button>
                </div>
              </div>
            </>
          ) : (
            <>
              <Link to="/login" className="btn-pill btn-pill-ghost">Đăng nhập</Link>
              <Link to="/register" className="btn-pill btn-pill-brand">Đăng ký</Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
