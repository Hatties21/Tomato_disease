/**
 * Risk Score Card Component
 * Displays clinical risk scores with color coding and interpretation
 * Supports: Framingham, TIMI, GRACE, CHA2DS2-VASc scores
 */

import React from 'react';
import './RiskScoreCard.css';

const RiskScoreCard = ({ 
  scoreName, 
  scoreValue, 
  maxScore, 
  interpretation,
  riskLevel, // 'low', 'moderate', 'high'
  details = {},
  className = ''
}) => {
  
  // Determine color based on risk level
  const getRiskColor = (level) => {
    switch (level?.toLowerCase()) {
      case 'low':
        return { bg: '#d4edda', border: '#28a745', text: '#155724' };
      case 'moderate':
        return { bg: '#fff3cd', border: '#ffc107', text: '#856404' };
      case 'high':
        return { bg: '#f8d7da', border: '#dc3545', text: '#721c24' };
      default:
        return { bg: '#e7f3ff', border: '#0d6efd', text: '#084298' };
    }
  };

  const colors = getRiskColor(riskLevel);
  
  // Calculate percentage for progress bar
  const percentage = maxScore ? (scoreValue / maxScore) * 100 : 0;

  // Get risk icon
  const getRiskIcon = (level) => {
    switch (level?.toLowerCase()) {
      case 'low':
        return 'bi-check-circle-fill';
      case 'moderate':
        return 'bi-exclamation-triangle-fill';
      case 'high':
        return 'bi-x-circle-fill';
      default:
        return 'bi-info-circle-fill';
    }
  };

  return (
    <div 
      className={`risk-score-card ${className}`}
      style={{ 
        backgroundColor: colors.bg,
        borderLeft: `4px solid ${colors.border}`
      }}
    >
      <div className="risk-score-header">
        <div className="score-name-section">
          <h4 className="score-name">{scoreName}</h4>
          <span 
            className="risk-badge"
            style={{ 
              backgroundColor: colors.border,
              color: '#fff'
            }}
          >
            <i className={`bi ${getRiskIcon(riskLevel)}`}></i>
            {riskLevel ? riskLevel.toUpperCase() : 'N/A'} RISK
          </span>
        </div>
        
        <div className="score-value-section">
          <div className="score-value" style={{ color: colors.text }}>
            {scoreValue !== null && scoreValue !== undefined ? scoreValue : 'N/A'}
            {maxScore && <span className="max-score">/{maxScore}</span>}
          </div>
        </div>
      </div>

      {/* Progress bar */}
      {maxScore && (
        <div className="score-progress">
          <div 
            className="score-progress-bar"
            style={{ 
              width: `${percentage}%`,
              backgroundColor: colors.border
            }}
          />
        </div>
      )}

      {/* Interpretation */}
      {interpretation && (
        <div className="score-interpretation" style={{ color: colors.text }}>
          <i className="bi bi-lightbulb"></i>
          <span>{interpretation}</span>
        </div>
      )}

      {/* Additional details */}
      {Object.keys(details).length > 0 && (
        <div className="score-details">
          <button 
            className="btn btn-sm btn-link details-toggle"
            type="button"
            data-bs-toggle="collapse"
            data-bs-target={`#details-${scoreName.replace(/\s+/g, '-')}`}
          >
            <i className="bi bi-chevron-down"></i> View Details
          </button>
          
          <div 
            className="collapse" 
            id={`details-${scoreName.replace(/\s+/g, '-')}`}
          >
            <div className="details-content">
              {Object.entries(details).map(([key, value]) => (
                <div key={key} className="detail-item">
                  <span className="detail-label">{key}:</span>
                  <span className="detail-value">{value}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

// Specialized component for Framingham Risk Score
export const FraminghamRiskCard = ({ score, riskPercentage }) => {
  let riskLevel = 'low';
  let interpretation = 'Low 10-year CVD risk';
  
  if (riskPercentage >= 20) {
    riskLevel = 'high';
    interpretation = 'High 10-year CVD risk - Consider aggressive risk factor modification';
  } else if (riskPercentage >= 10) {
    riskLevel = 'moderate';
    interpretation = 'Moderate 10-year CVD risk - Lifestyle modifications recommended';
  }

  return (
    <RiskScoreCard
      scoreName="Framingham Risk Score"
      scoreValue={`${riskPercentage}%`}
      maxScore={null}
      interpretation={interpretation}
      riskLevel={riskLevel}
      details={{
        'Risk Category': riskLevel.toUpperCase(),
        '10-Year CVD Risk': `${riskPercentage}%`,
        'Recommendation': interpretation
      }}
    />
  );
};

// Specialized component for TIMI Score
export const TIMIScoreCard = ({ score }) => {
  let riskLevel = 'low';
  let interpretation = 'Low risk for adverse cardiac events';
  let mortalityRisk = '<5%';
  
  if (score >= 5) {
    riskLevel = 'high';
    interpretation = 'High risk - Consider early invasive strategy';
    mortalityRisk = '>20%';
  } else if (score >= 3) {
    riskLevel = 'moderate';
    interpretation = 'Moderate risk - Close monitoring required';
    mortalityRisk = '5-20%';
  }

  return (
    <RiskScoreCard
      scoreName="TIMI Score (ACS)"
      scoreValue={score}
      maxScore={7}
      interpretation={interpretation}
      riskLevel={riskLevel}
      details={{
        'Score': `${score}/7`,
        'Risk Category': riskLevel.toUpperCase(),
        '14-Day Mortality Risk': mortalityRisk,
        'Management': interpretation
      }}
    />
  );
};

// Specialized component for GRACE Score
export const GRACEScoreCard = ({ score }) => {
  let riskLevel = 'low';
  let interpretation = 'Low risk for in-hospital mortality';
  let mortalityRisk = '<1%';
  
  if (score >= 140) {
    riskLevel = 'high';
    interpretation = 'High risk - Urgent intervention required';
    mortalityRisk = '>3%';
  } else if (score >= 109) {
    riskLevel = 'moderate';
    interpretation = 'Moderate risk - Early invasive strategy';
    mortalityRisk = '1-3%';
  }

  return (
    <RiskScoreCard
      scoreName="GRACE Score"
      scoreValue={score}
      maxScore={372}
      interpretation={interpretation}
      riskLevel={riskLevel}
      details={{
        'Score': `${score}/372`,
        'Risk Category': riskLevel.toUpperCase(),
        'In-Hospital Mortality': mortalityRisk,
        'Strategy': interpretation
      }}
    />
  );
};

// Specialized component for CHA2DS2-VASc Score
export const CHA2DS2VAScCard = ({ score }) => {
  let riskLevel = 'low';
  let interpretation = 'Low stroke risk - No anticoagulation needed';
  let strokeRisk = '<1%';
  let recommendation = 'No anticoagulation';
  
  if (score >= 2) {
    riskLevel = 'high';
    interpretation = 'High stroke risk - Anticoagulation recommended';
    strokeRisk = '>2.2%';
    recommendation = 'Oral anticoagulation (DOAC or Warfarin)';
  } else if (score === 1) {
    riskLevel = 'moderate';
    interpretation = 'Moderate stroke risk - Consider anticoagulation';
    strokeRisk = '1-2.2%';
    recommendation = 'Consider oral anticoagulation';
  }

  return (
    <RiskScoreCard
      scoreName="CHA₂DS₂-VASc Score"
      scoreValue={score}
      maxScore={9}
      interpretation={interpretation}
      riskLevel={riskLevel}
      details={{
        'Score': `${score}/9`,
        'Risk Category': riskLevel.toUpperCase(),
        'Annual Stroke Risk': strokeRisk,
        'Recommendation': recommendation
      }}
    />
  );
};

export default RiskScoreCard;
