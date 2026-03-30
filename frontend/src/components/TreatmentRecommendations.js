/**
 * Treatment Recommendations Component
 * Displays advanced treatment recommendations with medications, contraindications, and follow-up plans
 * Supports evidence-based protocols and alternative treatments
 */

import React, { useState } from 'react';
import './TreatmentRecommendations.css';

const TreatmentRecommendations = ({ 
  recommendations = {},
  patientAllergies = [],
  className = ''
}) => {
  const [expandedDiseases, setExpandedDiseases] = useState(new Set());

  const toggleDisease = (disease) => {
    const newExpanded = new Set(expandedDiseases);
    if (newExpanded.has(disease)) {
      newExpanded.delete(disease);
    } else {
      newExpanded.add(disease);
    }
    setExpandedDiseases(newExpanded);
  };

  const getUrgencyColor = (urgency) => {
    switch (urgency?.toLowerCase()) {
      case 'high':
      case 'life-threatening':
        return { bg: '#fee', border: '#dc3545', text: '#721c24', icon: 'bi-exclamation-triangle-fill' };
      case 'medium':
      case 'urgent':
        return { bg: '#fff3cd', border: '#ffc107', text: '#856404', icon: 'bi-exclamation-circle-fill' };
      case 'low':
      case 'routine':
        return { bg: '#d4edda', border: '#28a745', text: '#155724', icon: 'bi-check-circle-fill' };
      default:
        return { bg: '#e7f3ff', border: '#0d6efd', text: '#084298', icon: 'bi-info-circle-fill' };
    }
  };

  if (!recommendations || Object.keys(recommendations).length === 0) {
    return (
      <div className={`treatment-recommendations ${className}`}>
        <div className="no-recommendations">
          <i className="bi bi-clipboard-check"></i>
          <p>No treatment recommendations available</p>
        </div>
      </div>
    );
  }

  return (
    <div className={`treatment-recommendations ${className}`}>
      <div className="treatment-header">
        <h3>
          <i className="bi bi-capsule"></i> Treatment Recommendations
        </h3>
        <p className="text-muted">
          Evidence-based treatment protocols and medication recommendations
        </p>
      </div>

      {/* Patient Allergies Warning */}
      {patientAllergies && patientAllergies.length > 0 && (
        <div className="alert alert-danger mb-4">
          <i className="bi bi-exclamation-triangle-fill"></i>
          <strong>Patient Allergies:</strong> {patientAllergies.join(', ')}
        </div>
      )}

      {/* Treatment Cards */}
      <div className="treatment-cards">
        {Object.entries(recommendations).map(([disease, rec]) => {
          const isExpanded = expandedDiseases.has(disease);
          const urgencyColors = getUrgencyColor(rec.urgency);

          return (
            <div 
              key={disease} 
              className="treatment-card"
              style={{ borderLeft: `4px solid ${urgencyColors.border}` }}
            >
              {/* Card Header */}
              <div 
                className="treatment-card-header"
                onClick={() => toggleDisease(disease)}
                style={{ cursor: 'pointer' }}
              >
                <div className="disease-info">
                  <h4 className="disease-name">
                    {disease.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
                  </h4>
                  <div className="disease-meta">
                    <span className="probability-badge">
                      Probability: {rec.probability ? `${(rec.probability * 100).toFixed(1)}%` : 'N/A'}
                    </span>
                    <span 
                      className="urgency-badge"
                      style={{ 
                        backgroundColor: urgencyColors.bg,
                        color: urgencyColors.text,
                        borderColor: urgencyColors.border
                      }}
                    >
                      <i className={`bi ${urgencyColors.icon}`}></i>
                      {rec.urgency || 'Routine'}
                    </span>
                  </div>
                </div>
                <button className="expand-button">
                  <i className={`bi bi-chevron-${isExpanded ? 'up' : 'down'}`}></i>
                </button>
              </div>

              {/* Card Body (Collapsible) */}
              {isExpanded && (
                <div className="treatment-card-body">
                  
                  {/* Medications */}
                  {rec.medications && rec.medications.length > 0 && (
                    <div className="treatment-section">
                      <h5 className="section-title">
                        <i className="bi bi-capsule-pill"></i> Medications
                      </h5>
                      <div className="medication-list">
                        {rec.medications.map((med, idx) => (
                          <div key={idx} className="medication-item">
                            <div className="medication-icon">
                              <i className="bi bi-prescription2"></i>
                            </div>
                            <div className="medication-details">
                              {typeof med === 'string' ? (
                                <span className="medication-name">{med}</span>
                              ) : (
                                <>
                                  <span className="medication-name">{med.name}</span>
                                  {med.dosage && <span className="medication-dosage">{med.dosage}</span>}
                                  {med.frequency && <span className="medication-frequency">{med.frequency}</span>}
                                  {med.duration && <span className="medication-duration">Duration: {med.duration}</span>}
                                </>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Procedures */}
                  {rec.procedures && rec.procedures.length > 0 && (
                    <div className="treatment-section">
                      <h5 className="section-title">
                        <i className="bi bi-heart-pulse"></i> Procedures
                      </h5>
                      <ul className="procedure-list">
                        {rec.procedures.map((proc, idx) => (
                          <li key={idx} className="procedure-item">
                            <i className="bi bi-check-circle-fill text-success"></i>
                            {proc}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Contraindications */}
                  {rec.contraindications && rec.contraindications.length > 0 && (
                    <div className="treatment-section alert-section alert-danger">
                      <h5 className="section-title">
                        <i className="bi bi-x-circle-fill"></i> Contraindications
                      </h5>
                      <ul className="contraindication-list">
                        {rec.contraindications.map((contra, idx) => (
                          <li key={idx}>{contra}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Alternative Treatments */}
                  {rec.alternatives && rec.alternatives.length > 0 && (
                    <div className="treatment-section">
                      <h5 className="section-title">
                        <i className="bi bi-arrow-left-right"></i> Alternative Treatments
                      </h5>
                      <div className="alternatives-list">
                        {rec.alternatives.map((alt, idx) => (
                          <div key={idx} className="alternative-item">
                            <i className="bi bi-arrow-right-circle"></i>
                            <span>{alt}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Follow-up Plan */}
                  {rec.followUp && (
                    <div className="treatment-section">
                      <h5 className="section-title">
                        <i className="bi bi-calendar-check"></i> Follow-up Plan
                      </h5>
                      <div className="followup-details">
                        {rec.followUp.schedule && (
                          <div className="followup-item">
                            <strong>Schedule:</strong> {rec.followUp.schedule}
                          </div>
                        )}
                        {rec.followUp.tests && rec.followUp.tests.length > 0 && (
                          <div className="followup-item">
                            <strong>Required Tests:</strong>
                            <ul>
                              {rec.followUp.tests.map((test, idx) => (
                                <li key={idx}>{test}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {rec.followUp.monitoring && (
                          <div className="followup-item">
                            <strong>Monitoring:</strong> {rec.followUp.monitoring}
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {/* Lifestyle Changes */}
                  {rec.lifestyle_changes && rec.lifestyle_changes.length > 0 && (
                    <div className="treatment-section">
                      <h5 className="section-title">
                        <i className="bi bi-heart"></i> Lifestyle Modifications
                      </h5>
                      <ul className="lifestyle-list">
                        {rec.lifestyle_changes.map((change, idx) => (
                          <li key={idx}>
                            <i className="bi bi-check2"></i>
                            {change}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Evidence Level */}
                  {rec.evidenceLevel && (
                    <div className="evidence-badge">
                      <i className="bi bi-journal-medical"></i>
                      Evidence Level: {rec.evidenceLevel}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Disclaimer */}
      <div className="treatment-disclaimer">
        <i className="bi bi-info-circle"></i>
        <div>
          <strong>Important Notice:</strong> These recommendations are AI-generated and should be reviewed by a qualified healthcare professional. 
          Do not start, stop, or change any medication without consulting your doctor.
        </div>
      </div>
    </div>
  );
};

export default TreatmentRecommendations;
