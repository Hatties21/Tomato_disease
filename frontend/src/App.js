// frontend/src/App.js
import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { DiagnosisProvider } from './contexts/DiagnosisContext';
import Header from './components/Header';
import TomatoDiagnose from './pages/TomatoDiagnose';
import TomatoHistory from './pages/TomatoHistory';
import TomatoResult from './pages/TomatoResult';
import TomatoVisualization from './pages/TomatoVisualization';

function App() {
  return (
    <DiagnosisProvider>
      <div className="app-shell">
        <Router>
          <Header />
          <Routes>
            <Route path="/" element={<TomatoDiagnose />} />
            <Route path="/tomato-diagnose" element={<TomatoDiagnose />} />
            <Route path="/tomato-history" element={<TomatoHistory />} />
            <Route path="/tomato-result/:id" element={<TomatoResult />} />
            <Route path="/visualization" element={<TomatoVisualization />} />
            
            <Route path="/dashboard" element={<Navigate to="/tomato-diagnose" replace />} />
            <Route path="/result" element={<Navigate to="/tomato-history" replace />} />
            <Route path="/records" element={<Navigate to="/tomato-history" replace />} />
            <Route path="/demo" element={<Navigate to="/visualization" replace />} />
            
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Router>
      </div>
    </DiagnosisProvider>
  );
}

export default App;
