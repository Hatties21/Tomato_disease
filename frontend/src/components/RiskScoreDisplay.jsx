import React from 'react';
import './RiskScoreDisplay.css';

const RiskScoreDisplay = ({ results }) => {
  const { risk_score, risk_category, confidence_interval, modalities_used, branch_scores } = results;

  const getRiskColor = (category) => {
    const colors = {
      'Low': '#28a745',
      'Medium': '#ffc107',
      'High': '#fd7e14',
      'Critical': '#dc3545'
    };
    return colors[category] || '#6c757d';
  };

  const getRiskIcon = (category) => {
    const icons = {
      'Low': '✅',
      'Medium': '⚠️',
      'High': '🔶',
      'Critical': '🔴'
    };
    return icons[category] || '❓';
  };

  const getRiskDescription = (category) => {
    const descriptions = {
      'Low': 'Rủi ro thấp - Tiếp tục theo dõi sức khỏe định kỳ',
      'Medium': 'Rủi ro trung bình - Nên tham khảo ý kiến bác sĩ',
      'High': 'Rủi ro cao - Cần khám bác sĩ sớm',
      'Critical': 'Rủi ro rất cao - Cần khám bác sĩ ngay lập tức'
    };
    return descriptions[category] || 'Không xác định';
  };

  // Calculate gauge angle (0-180 degrees)
  const gaugeAngle = (risk_score / 100) * 180;

  return (
    <div className="risk-score-display">
      <h2>📊 Kết Quả Đánh Giá Rủi Ro</h2>

      {/* Risk Score Gauge */}
      <div className="risk-gauge-container">
        <div className="risk-gauge">
          <svg viewBox="0 0 200 120" className="gauge-svg">
            {/* Background arc */}
            <path
              d="M 20 100 A 80 80 0 0 1 180 100"
              fill="none"
              stroke="#e0e0e0"
              strokeWidth="20"
              strokeLinecap="round"
            />
            
            {/* Colored segments */}
            <path
              d="M 20 100 A 80 80 0 0 1 65 35"
              fill="none"
              stroke="#28a745"
              strokeWidth="20"
              strokeLinecap="round"
            />
            <path
              d="M 65 35 A 80 80 0 0 1 100 20"
              fill="none"
              stroke="#ffc107"
              strokeWidth="20"
              strokeLinecap="round"
            />
            <path
              d="M 100 20 A 80 80 0 0 1 135 35"
              fill="none"
              stroke="#fd7e14"
              strokeWidth="20"
              strokeLinecap="round"
            />
            <path
              d="M 135 35 A 80 80 0 0 1 180 100"
              fill="none"
              stroke="#dc3545"
              strokeWidth="20"
              strokeLinecap="round"
            />
            
            {/* Needle */}
            <line
              x1="100"
              y1="100"
              x2={100 + 70 * Math.cos((180 - gaugeAngle) * Math.PI / 180)}
              y2={100 - 70 * Math.sin((180 - gaugeAngle) * Math.PI / 180)}
              stroke="#333"
              strokeWidth="3"
              strokeLinecap="round"
            />
            <circle cx="100" cy="100" r="5" fill="#333" />
          </svg>
          
          <div className="gauge-value">
            <span className="risk-score-number">{risk_score.toFixed(1)}%</span>
          </div>
        </div>
      </div>

      {/* Risk Category Badge */}
      <div 
        className="risk-category-badge"
        style={{ 
          backgroundColor: getRiskColor(risk_category),
          color: 'white'
        }}
      >
        <span className="risk-icon">{getRiskIcon(risk_category)}</span>
        <span className="risk-category-text">{risk_category}</span>
      </div>

      <p className="risk-description">{getRiskDescription(risk_category)}</p>

      {/* Confidence Interval */}
      {confidence_interval && (
        <div className="confidence-interval">
          <h4>Khoảng tin cậy 95%</h4>
          <div className="interval-bar">
            <div 
              className="interval-range"
              style={{
                left: `${confidence_interval[0]}%`,
                width: `${confidence_interval[1] - confidence_interval[0]}%`
              }}
            >
              <span className="interval-label">
                {confidence_interval[0].toFixed(1)}% - {confidence_interval[1].toFixed(1)}%
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Modalities Used */}
      <div className="modalities-used">
        <h4>Dữ liệu đã sử dụng</h4>
        <div className="modality-badges">
          {modalities_used.includes('xray') && (
            <span className="modality-badge xray">📷 X-ray</span>
          )}
          {modalities_used.includes('tabular') && (
            <span className="modality-badge tabular">🩺 Lâm sàng</span>
          )}
          {modalities_used.includes('ecg') && (
            <span className="modality-badge ecg">📊 ECG</span>
          )}
        </div>
      </div>

      {/* Branch Scores */}
      {branch_scores && (
        <div className="branch-scores">
          <h4>Điểm số từng nhánh</h4>
          <div className="branch-scores-grid">
            {branch_scores.xray !== undefined && (
              <div className="branch-score-item">
                <span className="branch-label">📷 X-ray</span>
                <div className="branch-score-bar">
                  <div 
                    className="branch-score-fill xray"
                    style={{ width: `${branch_scores.xray}%` }}
                  >
                    <span className="branch-score-value">{branch_scores.xray.toFixed(1)}%</span>
                  </div>
                </div>
              </div>
            )}
            {branch_scores.tabular !== undefined && (
              <div className="branch-score-item">
                <span className="branch-label">🩺 Lâm sàng</span>
                <div className="branch-score-bar">
                  <div 
                    className="branch-score-fill tabular"
                    style={{ width: `${branch_scores.tabular}%` }}
                  >
                    <span className="branch-score-value">{branch_scores.tabular.toFixed(1)}%</span>
                  </div>
                </div>
              </div>
            )}
            {branch_scores.ecg !== undefined && (
              <div className="branch-score-item">
                <span className="branch-label">📊 ECG</span>
                <div className="branch-score-bar">
                  <div 
                    className="branch-score-fill ecg"
                    style={{ width: `${branch_scores.ecg}%` }}
                  >
                    <span className="branch-score-value">{branch_scores.ecg.toFixed(1)}%</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default RiskScoreDisplay;
