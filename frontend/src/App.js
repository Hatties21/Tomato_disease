// frontend/src/App.js
import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { DiagnosisProvider } from './contexts/DiagnosisContext';
import Header from './components/Header';
import TomatoDiagnose from './pages/TomatoDiagnose';
import TomatoHistory from './pages/TomatoHistory';
import TomatoResult from './pages/TomatoResult';
import TomatoVisualization from './pages/TomatoVisualization';
import './styles/modern-theme.css';

function App() {
  return (
    <DiagnosisProvider>
      <div className="app-shell">
        <Router>
          <Header />
          <Routes>
            {/* Tomato Disease Detection System - Public Routes */}
            <Route path="/" element={<TomatoDiagnose />} />
            <Route path="/tomato-diagnose" element={<TomatoDiagnose />} />
            <Route path="/tomato-history" element={<TomatoHistory />} />
            <Route path="/tomato-result/:id" element={<TomatoResult />} />
            <Route path="/visualization" element={<TomatoVisualization />} />
            
            {/* Redirect legacy routes to new tomato routes */}
            <Route path="/dashboard" element={<Navigate to="/tomato-diagnose" replace />} />
            <Route path="/result" element={<Navigate to="/tomato-history" replace />} />
            <Route path="/records" element={<Navigate to="/tomato-history" replace />} />
            <Route path="/demo" element={<Navigate to="/visualization" replace />} />
            
            {/* Catch all - redirect to home */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Router>
      </div>
    </DiagnosisProvider>
  );
}

export default App;
