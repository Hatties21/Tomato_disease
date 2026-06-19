// frontend/src/App.js
import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { DiagnosisProvider } from './contexts/DiagnosisContext';
import { AuthProvider } from './contexts/AuthContext';
import Header from './components/Header';
import TomatoDiagnose from './pages/TomatoDiagnose';
import TomatoBatchDiagnose from './pages/TomatoBatchDiagnose';
import TomatoHistory from './pages/TomatoHistory';
import TomatoResult from './pages/TomatoResult';
import TomatoVisualization from './pages/TomatoVisualization';
import TomatoReport from './pages/TomatoReport';
import TomatoCompare from './pages/TomatoCompare';
import Login from './pages/Login';
import Register from './pages/Register';

function App() {
  return (
    <AuthProvider>
    <DiagnosisProvider>
      <div className="app-shell">
        <Router>
          <Header />
          <Routes>
            <Route path="/" element={<TomatoDiagnose />} />
            <Route path="/tomato-diagnose" element={<TomatoDiagnose />} />
            <Route path="/tomato-diagnose-batch" element={<TomatoBatchDiagnose />} />
            <Route path="/tomato-history" element={<TomatoHistory />} />
            <Route path="/tomato-result/:id" element={<TomatoResult />} />
            <Route path="/visualization" element={<TomatoVisualization />} />
            <Route path="/report" element={<TomatoReport />} />
            <Route path="/compare" element={<TomatoCompare />} />
            <Route path="/login" element={<Login />} />
            <Route path="/register" element={<Register />} />
            
            <Route path="/dashboard" element={<Navigate to="/tomato-diagnose" replace />} />
            <Route path="/result" element={<Navigate to="/tomato-history" replace />} />
            <Route path="/records" element={<Navigate to="/tomato-history" replace />} />
            <Route path="/demo" element={<Navigate to="/visualization" replace />} />
            
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Router>
      </div>
    </DiagnosisProvider>
    </AuthProvider>
  );
}

export default App;
