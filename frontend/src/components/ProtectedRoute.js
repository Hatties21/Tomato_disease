// frontend/src/components/ProtectedRoute.js
import React, { useState, useEffect, useContext } from 'react';
import { Navigate } from 'react-router-dom';
import api from '../services/api';
import UserContext from '../UserContext';

const ProtectedRoute = ({ children, requiredRole }) => {
  const { user } = useContext(UserContext);
  const [auth, setAuth] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get('/api/check-session')
      .then(() => setAuth(true))
      .catch(() => setAuth(false))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="container py-4">
        <div className="text-center">
          <div className="spinner-border" role="status">
            <span className="visually-hidden">Loading...</span>
          </div>
        </div>
      </div>
    );
  }

  // Not authenticated
  if (!auth) {
    return <Navigate to="/login" />;
  }

  // Check role if required
  if (requiredRole) {
    // Admin can access everything
    if (user?.role === 'admin') {
      return children;
    }

    // Check specific role
    if (user?.role !== requiredRole) {
      return (
        <div className="container py-4">
          <div className="alert alert-danger">
            <h4>⛔ Truy cập bị từ chối</h4>
            <p>Bạn không có quyền truy cập trang này.</p>
            <p>Yêu cầu: <strong>{requiredRole}</strong></p>
            <p>Vai trò hiện tại: <strong>{user?.role || 'unknown'}</strong></p>
          </div>
        </div>
      );
    }
  }

  return children;
};

export default ProtectedRoute;