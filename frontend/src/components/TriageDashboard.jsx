/**
 * Triage Dashboard Component
 * 
 * Displays all processed X-ray cases with:
 * - Thumbnails
 * - Sorting by triage level
 * - Filters (date range, triage level, disease type)
 * - Case detail view
 * 
 * Requirements: 19.1, 19.2, 19.3, 19.4, 19.5
 */

import React, { useState, useEffect } from 'react';
import './TriageDashboard.css';

const TriageDashboard = ({ cases = [], onCaseSelect }) => {
  const [filteredCases, setFilteredCases] = useState(cases);
  const [sortBy, setSortBy] = useState('triage'); // triage, date, confidence
  const [filterTriage, setFilterTriage] = useState('all');
  const [filterDisease, setFilterDisease] = useState('all');
  const [dateRange, setDateRange] = useState({ start: '', end: '' });
  const [selectedCase, setSelectedCase] = useState(null);

  // Triage priority order
  const triagePriority = { critical: 4, urgent: 3, routine: 2, normal: 1 };
  
  // Triage colors
  const triageColors = {
    critical: '#dc3545',
    urgent: '#ffc107',
    routine: '#28a745',
    normal: '#6c757d'
  };

  // Get unique diseases from all cases
  const uniqueDiseases = [...new Set(
    cases.flatMap(c => c.detections?.map(d => d.disease_name) || [])
  )];

  // Apply filters and sorting
  useEffect(() => {
    let filtered = [...cases];

    // Filter by triage level
    if (filterTriage !== 'all') {
      filtered = filtered.filter(c => c.triage_level === filterTriage);
    }

    // Filter by disease
    if (filterDisease !== 'all') {
      filtered = filtered.filter(c => 
        c.detections?.some(d => d.disease_name === filterDisease)
      );
    }

    // Filter by date range
    if (dateRange.start) {
      filtered = filtered.filter(c => 
        new Date(c.timestamp) >= new Date(dateRange.start)
      );
    }
    if (dateRange.end) {
      filtered = filtered.filter(c => 
        new Date(c.timestamp) <= new Date(dateRange.end)
      );
    }

    // Sort
    filtered.sort((a, b) => {
      switch (sortBy) {
        case 'triage':
          return triagePriority[b.triage_level] - triagePriority[a.triage_level];
        case 'date':
          return new Date(b.timestamp) - new Date(a.timestamp);
        case 'confidence':
          return (b.max_confidence || 0) - (a.max_confidence || 0);
        default:
          return 0;
      }
    });

    setFilteredCases(filtered);
  }, [cases, sortBy, filterTriage, filterDisease, dateRange]);

  // Handle case click
  const handleCaseClick = (caseData) => {
    setSelectedCase(caseData);
    if (onCaseSelect) {
      onCaseSelect(caseData);
    }
  };

  // Format date
  const formatDate = (timestamp) => {
    return new Date(timestamp).toLocaleString('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  // Get triage stats
  const triageStats = {
    critical: cases.filter(c => c.triage_level === 'critical').length,
    urgent: cases.filter(c => c.triage_level === 'urgent').length,
    routine: cases.filter(c => c.triage_level === 'routine').length,
    normal: cases.filter(c => c.triage_level === 'normal').length
  };

  return (
    <div className="triage-dashboard">
      {/* Dashboard Header */}
      <div className="dashboard-header">
        <h2>X-Ray Triage Dashboard</h2>
        <div className="stats-summary">
          <div className="stat-card critical">
            <span className="stat-icon">🔴</span>
            <div>
              <div className="stat-value">{triageStats.critical}</div>
              <div className="stat-label">Critical</div>
            </div>
          </div>
          <div className="stat-card urgent">
            <span className="stat-icon">🟡</span>
            <div>
              <div className="stat-value">{triageStats.urgent}</div>
              <div className="stat-label">Urgent</div>
            </div>
          </div>
          <div className="stat-card routine">
            <span className="stat-icon">🟢</span>
            <div>
              <div className="stat-value">{triageStats.routine}</div>
              <div className="stat-label">Routine</div>
            </div>
          </div>
          <div className="stat-card normal">
            <span className="stat-icon">⚪</span>
            <div>
              <div className="stat-value">{triageStats.normal}</div>
              <div className="stat-label">Normal</div>
            </div>
          </div>
        </div>
      </div>

      {/* Filters and Controls */}
      <div className="dashboard-controls">
        <div className="control-group">
          <label>Sort By:</label>
          <select value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
            <option value="triage">Triage Level</option>
            <option value="date">Date (Newest First)</option>
            <option value="confidence">Confidence</option>
          </select>
        </div>

        <div className="control-group">
          <label>Triage Level:</label>
          <select value={filterTriage} onChange={(e) => setFilterTriage(e.target.value)}>
            <option value="all">All Levels</option>
            <option value="critical">Critical</option>
            <option value="urgent">Urgent</option>
            <option value="routine">Routine</option>
            <option value="normal">Normal</option>
          </select>
        </div>

        <div className="control-group">
          <label>Disease Type:</label>
          <select value={filterDisease} onChange={(e) => setFilterDisease(e.target.value)}>
            <option value="all">All Diseases</option>
            {uniqueDiseases.map(disease => (
              <option key={disease} value={disease}>{disease}</option>
            ))}
          </select>
        </div>

        <div className="control-group date-range">
          <label>Date Range:</label>
          <input
            type="date"
            value={dateRange.start}
            onChange={(e) => setDateRange({ ...dateRange, start: e.target.value })}
            placeholder="Start Date"
          />
          <span>to</span>
          <input
            type="date"
            value={dateRange.end}
            onChange={(e) => setDateRange({ ...dateRange, end: e.target.value })}
            placeholder="End Date"
          />
        </div>

        <button 
          className="btn-reset"
          onClick={() => {
            setSortBy('triage');
            setFilterTriage('all');
            setFilterDisease('all');
            setDateRange({ start: '', end: '' });
          }}
        >
          Reset Filters
        </button>
      </div>

      {/* Cases Grid */}
      <div className="cases-container">
        <div className="cases-info">
          <span>Showing {filteredCases.length} of {cases.length} cases</span>
        </div>

        {filteredCases.length === 0 ? (
          <div className="no-cases">
            <p>No cases match the selected filters</p>
          </div>
        ) : (
          <div className="cases-grid">
            {filteredCases.map((caseData, index) => (
              <div
                key={caseData.image_id || index}
                className={`case-card ${selectedCase?.image_id === caseData.image_id ? 'selected' : ''}`}
                onClick={() => handleCaseClick(caseData)}
                style={{ borderTopColor: triageColors[caseData.triage_level] }}
              >
                {/* Thumbnail */}
                <div className="case-thumbnail">
                  {caseData.thumbnail_url ? (
                    <img src={caseData.thumbnail_url} alt="X-ray thumbnail" />
                  ) : (
                    <div className="placeholder-thumbnail">
                      <span>📷</span>
                      <span>No Image</span>
                    </div>
                  )}
                  <div 
                    className="triage-badge"
                    style={{ background: triageColors[caseData.triage_level] }}
                  >
                    {caseData.triage_level.toUpperCase()}
                  </div>
                </div>

                {/* Case Info */}
                <div className="case-info">
                  <div className="case-header">
                    <span className="case-id">{caseData.image_id}</span>
                    {caseData.patient_id && (
                      <span className="patient-id">Patient: {caseData.patient_id}</span>
                    )}
                  </div>

                  <div className="case-meta">
                    <span className="case-date">{formatDate(caseData.timestamp)}</span>
                  </div>

                  {caseData.detections && caseData.detections.length > 0 && (
                    <div className="case-findings">
                      <span className="findings-count">
                        {caseData.detections.length} finding{caseData.detections.length !== 1 ? 's' : ''}
                      </span>
                      <div className="findings-preview">
                        {caseData.detections.slice(0, 2).map((d, i) => (
                          <span key={i} className="finding-tag">
                            {d.disease_name}
                          </span>
                        ))}
                        {caseData.detections.length > 2 && (
                          <span className="finding-tag more">
                            +{caseData.detections.length - 2} more
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  {caseData.max_confidence && (
                    <div className="case-confidence">
                      <span>Max Confidence:</span>
                      <span className="confidence-value">
                        {(caseData.max_confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default TriageDashboard;
