// frontend/src/App.js
import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Header from './components/Header';
import Dashboard from './pages/Dashboard';
import Result from './pages/Result';
import Records from './pages/Records';
import XrayTest from './pages/XrayTest';
import CardiacRiskAssessment from './pages/CardiacRiskAssessment';
import './styles/modern-theme.css';

function App() {
  return (
    <div className="app-shell">
      <Router>
        <Header />
        <Routes>
          {/* All routes are now public - no authentication */}
          <Route path="/" element={<Dashboard />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/result" element={<Result />} />
          <Route path="/records" element={<Records />} />
          <Route path="/xray-test" element={<XrayTest />} />
          <Route path="/cardiac-risk" element={<CardiacRiskAssessment />} />
        </Routes>
      </Router>
    </div>
  );
}

export default App;
