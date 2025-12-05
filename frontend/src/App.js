// frontend/src/App.js
import React, { useState, useEffect, useCallback, useRef } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { io } from 'socket.io-client';
import Header from './components/Header';
import Dashboard from './pages/Dashboard';
import Register from './pages/Register';
import Login from './pages/Login';
import Result from './pages/Result';
import History from './pages/History';
import ProtectedRoute from './components/ProtectedRoute';
import UserContext from './UserContext';
import api from './services/api';
import Records from './pages/Records';
import './styles/modern-theme.css';

// Doctor pages
import DoctorDashboard from './pages/DoctorDashboard';
import DoctorReviewPrediction from './pages/DoctorReviewPrediction';
import DoctorConsultations from './pages/DoctorConsultations';

// Patient pages
import PatientMyPredictions from './pages/PatientMyPredictions';
import PatientConsultations from './pages/PatientConsultations';

// Admin pages
import AdminDashboard from './pages/AdminDashboard';

// Profile pages
import Profile from './pages/Profile';
import ChangePassword from './pages/ChangePassword';


function App() {
  const [user, setUser] = useState(null);
  const [notifications, setNotifications] = useState([]);
  const [unreadCount, setUnreadCount] = useState(0);
  const socketRef = useRef(null);

  // Fetch notifications from server
  const fetchNotifications = useCallback(async () => {
    if (!user) return;
    try {
      const res = await api.get('/api/notifications');
      setNotifications(res.data.notifications || []);
      
      const countRes = await api.get('/api/notifications/unread-count');
      setUnreadCount(countRes.data.count || 0);
    } catch (err) {
      console.error('Failed to fetch notifications:', err);
    }
  }, [user]);

  // Add notification (from socket)
  const addNotification = useCallback((notification) => {
    setNotifications(prev => [notification, ...prev]);
    setUnreadCount(prev => prev + 1);
    
    // Show browser notification if permitted
    if (Notification.permission === 'granted') {
      new Notification(notification.title, {
        body: notification.message,
        icon: '/logo192.png'
      });
    }
  }, []);

  // Mark notification as read
  const markAsRead = useCallback(async (notificationId) => {
    try {
      await api.put(`/api/notifications/${notificationId}/read`);
      setNotifications(prev => 
        prev.map(n => n._id === notificationId ? { ...n, isRead: true } : n)
      );
      setUnreadCount(prev => Math.max(0, prev - 1));
    } catch (err) {
      console.error('Failed to mark notification as read:', err);
    }
  }, []);

  // Mark all notifications as read
  const markAllAsRead = useCallback(async () => {
    try {
      await api.put('/api/notifications/read-all');
      setNotifications(prev => prev.map(n => ({ ...n, isRead: true })));
      setUnreadCount(0);
    } catch (err) {
      console.error('Failed to mark all as read:', err);
    }
  }, []);

  // Check session & fetch profile khi app khởi động
  useEffect(() => {
    api.get('/api/check-session')
      .then(() => api.get('/api/me'))
      .then(res => setUser({ 
        name: res.data.name,
        role: res.data.role,
        id: res.data.id,
        email: res.data.email
      }))
      .catch(() => setUser(null));
  }, []);

  // Setup Socket.io connection when user logs in
  useEffect(() => {
    if (!user) {
      // Disconnect socket if user logs out
      if (socketRef.current) {
        socketRef.current.disconnect();
        socketRef.current = null;
      }
      setNotifications([]);
      setUnreadCount(0);
      return;
    }

    // Connect to socket server
    const socket = io(process.env.REACT_APP_API_URL || 'http://localhost:5000', {
      withCredentials: true
    });

    socketRef.current = socket;

    socket.on('connect', () => {
      console.log('🔌 Socket connected');
      // Authenticate with user ID
      socket.emit('authenticate', user.id);
      // Fetch initial notifications
      fetchNotifications();
    });

    socket.on('notification', (notification) => {
      console.log('🔔 New notification:', notification);
      addNotification(notification);
    });

    socket.on('disconnect', () => {
      console.log('❌ Socket disconnected');
    });

    // Request notification permission
    if (Notification.permission === 'default') {
      Notification.requestPermission();
    }

    return () => {
      socket.disconnect();
    };
  }, [user, fetchNotifications, addNotification]);

  // Hàm logout
  const handleLogout = async () => {
    await api.post('/logout');
    setUser(null);
  };

  return (
    <UserContext.Provider value={{ 
      user, 
      setUser,
      notifications,
      unreadCount,
      addNotification,
      markAsRead,
      markAllAsRead
    }}>
      <div className="app-shell">
        <Router>
          <Header onLogout={handleLogout} />
          <Routes>
          {/* Public routes */}
          <Route path="/register" element={<Register />} />
          <Route path="/login"    element={<Login />} />
          
          {/* Patient routes */}
          <Route path="/" element={<Dashboard />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/result"   element={<Result />} />
          <Route
            path="/history"
            element={
              <ProtectedRoute>
                <History />
              </ProtectedRoute>
            }
          />
          <Route
            path="/records"
            element={
              <ProtectedRoute>
                <Records />
              </ProtectedRoute>
           }
          />

          {/* Doctor routes */}
          <Route
            path="/doctor/dashboard"
            element={
              <ProtectedRoute requiredRole="doctor">
                <DoctorDashboard />
              </ProtectedRoute>
            }
          />
          <Route
            path="/doctor/review/:id"
            element={
              <ProtectedRoute requiredRole="doctor">
                <DoctorReviewPrediction />
              </ProtectedRoute>
            }
          />
          <Route
            path="/doctor/pending-reviews"
            element={
              <ProtectedRoute requiredRole="doctor">
                <DoctorDashboard />
              </ProtectedRoute>
            }
          />
          <Route
            path="/doctor/consultations"
            element={
              <ProtectedRoute requiredRole="doctor">
                <DoctorConsultations />
              </ProtectedRoute>
            }
          />

          {/* Patient routes */}
          <Route
            path="/patient/my-predictions"
            element={
              <ProtectedRoute>
                <PatientMyPredictions />
              </ProtectedRoute>
            }
          />
          <Route
            path="/patient/consultations"
            element={
              <ProtectedRoute>
                <PatientConsultations />
              </ProtectedRoute>
            }
          />

          {/* Admin routes */}
          <Route
            path="/admin/dashboard"
            element={
              <ProtectedRoute requiredRole="admin">
                <AdminDashboard />
              </ProtectedRoute>
            }
          />

          {/* Profile routes (all authenticated users) */}
          <Route
            path="/profile"
            element={
              <ProtectedRoute>
                <Profile />
              </ProtectedRoute>
            }
          />
          <Route
            path="/change-password"
            element={
              <ProtectedRoute>
                <ChangePassword />
              </ProtectedRoute>
            }
          />
          </Routes>
        </Router>
      </div>
    </UserContext.Provider>
  );
}

export default App;
