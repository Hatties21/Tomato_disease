/**
 * Temporal Analysis Component
 * Displays serial X-rays side-by-side with progression trends
 * Shows disease progression over time with charts
 */

import React, { useState, useEffect } from 'react';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import './TemporalAnalysis.css';

// Register Chart.js components
ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

const TemporalAnalysis = ({ 
  patientId, 
  studies = [],
  selectedDisease = null,
  onDiseaseSelect
}) => {
  const [comparisonMode, setComparisonMode] = useState('side-by-side'); // 'side-by-side' or 'overlay'
  const [selectedStudies, setSelectedStudies] = useState([]);
  const [trendData, setTrendData] = useState(null);

  useEffect(() => {
    // Auto-select last 2 studies for comparison
    if (studies.length >= 2) {
      setSelectedStudies([studies[studies.length - 2], studies[studies.length - 1]]);
    } else if (studies.length === 1) {
      setSelectedStudies([studies[0]]);
    }
  }, [studies]);

  useEffect(() => {
    if (selectedDisease && studies.length > 0) {
      generateTrendData(selectedDisease);
    }
  }, [selectedDisease, studies]);

  const generateTrendData = (disease) => {
    const data = {
      labels: studies.map(s => new Date(s.date).toLocaleDateString()),
      datasets: [
        {
          label: `${disease} Probability`,
          data: studies.map(s => {
            const diseaseData = s.results?.lung_prediction?.diseases?.[disease];
            return diseaseData?.probability || 0;
          }),
          borderColor: 'rgb(75, 192, 192)',
          backgroundColor: 'rgba(75, 192, 192, 0.2)',
          tension: 0.1
        }
      ]
    };

    setTrendData(data);
  };

  const handleStudySelect = (study) => {
    if (selectedStudies.find(s => s._id === study._id)) {
      setSelectedStudies(selectedStudies.filter(s => s._id !== study._id));
    } else if (selectedStudies.length < 2) {
      setSelectedStudies([...selectedStudies, study]);
    } else {
      // Replace oldest selection
      setSelectedStudies([selectedStudies[1], study]);
    }
  };

  const getProgressionIndicator = (study, previousStudy, disease) => {
    if (!previousStudy) return null;

    const currentProb = study.results?.lung_prediction?.diseases?.[disease]?.probability || 0;
    const previousProb = previousStudy.results?.lung_prediction?.diseases?.[disease]?.probability || 0;
    
    const change = currentProb - previousProb;
    
    if (Math.abs(change) < 0.05) {
      return { icon: 'bi-dash-circle', color: '#6c757d', text: 'Stable' };
    } else if (change > 0) {
      return { icon: 'bi-arrow-up-circle', color: '#dc3545', text: 'Worsening' };
    } else {
      return { icon: 'bi-arrow-down-circle', color: '#28a745', text: 'Improving' };
    }
  };

  const chartOptions = {
    responsive: true,
    plugins: {
      legend: {
        position: 'top',
      },
      title: {
        display: true,
        text: `Disease Progression: ${selectedDisease || 'Select a disease'}`
      },
      tooltip: {
        callbacks: {
          label: function(context) {
            return `Probability: ${(context.parsed.y * 100).toFixed(1)}%`;
          }
        }
      }
    },
    scales: {
      y: {
        beginAtZero: true,
        max: 1,
        ticks: {
          callback: function(value) {
            return (value * 100).toFixed(0) + '%';
          }
        }
      }
    }
  };

  return (
    <div className="temporal-analysis">
      <div className="temporal-header">
        <h3>Temporal Analysis</h3>
        <p className="text-muted">
          Compare serial studies to track disease progression over time
        </p>
      </div>

      {/* Study timeline */}
      <div className="study-timeline">
        <h5>Study Timeline ({studies.length} studies)</h5>
        <div className="timeline-items">
          {studies.map((study, index) => {
            const isSelected = selectedStudies.find(s => s._id === study._id);
            const previousStudy = index > 0 ? studies[index - 1] : null;
            const progression = selectedDisease 
              ? getProgressionIndicator(study, previousStudy, selectedDisease)
              : null;

            return (
              <div 
                key={study._id}
                className={`timeline-item ${isSelected ? 'selected' : ''}`}
                onClick={() => handleStudySelect(study)}
              >
                <div className="timeline-date">
                  {new Date(study.date).toLocaleDateString()}
                </div>
                <div className="timeline-badge">
                  {index + 1}
                </div>
                {progression && (
                  <div 
                    className="progression-indicator"
                    style={{ color: progression.color }}
                  >
                    <i className={`bi ${progression.icon}`}></i>
                    {progression.text}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Comparison view */}
      {selectedStudies.length > 0 && (
        <div className="comparison-view">
          <div className="comparison-controls">
            <h5>Comparison View</h5>
            <div className="btn-group" role="group">
              <button
                className={`btn btn-sm ${comparisonMode === 'side-by-side' ? 'btn-primary' : 'btn-outline-primary'}`}
                onClick={() => setComparisonMode('side-by-side')}
              >
                <i className="bi bi-layout-split"></i> Side-by-Side
              </button>
              <button
                className={`btn btn-sm ${comparisonMode === 'overlay' ? 'btn-primary' : 'btn-outline-primary'}`}
                onClick={() => setComparisonMode('overlay')}
              >
                <i className="bi bi-layers"></i> Overlay
              </button>
            </div>
          </div>

          <div className={`comparison-images ${comparisonMode}`}>
            {selectedStudies.map((study, index) => (
              <div key={study._id} className="study-image-container">
                <div className="study-label">
                  Study {studies.indexOf(study) + 1} - {new Date(study.date).toLocaleDateString()}
                </div>
                <div className="study-image">
                  {study.xrayPath ? (
                    <img 
                      src={study.xrayPath} 
                      alt={`Study ${index + 1}`}
                      className="xray-image"
                    />
                  ) : (
                    <div className="no-image">
                      <i className="bi bi-image"></i>
                      <p>No image available</p>
                    </div>
                  )}
                </div>
                <div className="study-findings">
                  <h6>Key Findings:</h6>
                  <ul>
                    {Object.entries(study.results?.lung_prediction?.diseases || {})
                      .filter(([_, data]) => data.probability > 0.5)
                      .map(([disease, data]) => (
                        <li key={disease}>
                          {disease.replace(/_/g, ' ')}: {(data.probability * 100).toFixed(1)}%
                        </li>
                      ))}
                  </ul>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Trend chart */}
      {selectedDisease && trendData && (
        <div className="trend-chart">
          <h5>Progression Trend</h5>
          <div className="chart-container">
            <Line data={trendData} options={chartOptions} />
          </div>
        </div>
      )}

      {/* New findings */}
      {studies.length > 1 && (
        <div className="new-findings">
          <h5>New Findings</h5>
          <div className="findings-list">
            {(() => {
              const latestStudy = studies[studies.length - 1];
              const previousStudy = studies[studies.length - 2];
              
              const latestDiseases = Object.keys(latestStudy.results?.lung_prediction?.diseases || {})
                .filter(d => latestStudy.results.lung_prediction.diseases[d].probability > 0.5);
              
              const previousDiseases = Object.keys(previousStudy.results?.lung_prediction?.diseases || {})
                .filter(d => previousStudy.results.lung_prediction.diseases[d].probability > 0.5);
              
              const newDiseases = latestDiseases.filter(d => !previousDiseases.includes(d));
              
              if (newDiseases.length === 0) {
                return <p className="text-muted">No new findings detected</p>;
              }
              
              return newDiseases.map(disease => (
                <div key={disease} className="finding-item alert alert-warning">
                  <i className="bi bi-exclamation-triangle"></i>
                  <strong>New: {disease.replace(/_/g, ' ')}</strong>
                  <span className="finding-probability">
                    {(latestStudy.results.lung_prediction.diseases[disease].probability * 100).toFixed(1)}%
                  </span>
                </div>
              ));
            })()}
          </div>
        </div>
      )}
    </div>
  );
};

export default TemporalAnalysis;
