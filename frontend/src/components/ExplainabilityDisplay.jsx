import React, { useState } from 'react';
import './ExplainabilityDisplay.css';

const ExplainabilityDisplay = ({ results }) => {
  const [activeTab, setActiveTab] = useState('overview');

  // Note: Explainability features will be populated when Task 5 integration is complete
  // For now, we show placeholders
  const hasExplainability = results.explanations !== undefined;

  return (
    <div className="explainability-display">
      <h2>🔍 Giải Thích Kết Quả</h2>

      {!hasExplainability && (
        <div className="explainability-placeholder">
          <p>⚠️ Tính năng giải thích chi tiết đang được phát triển</p>
          <p>Sẽ bao gồm:</p>
          <ul>
            <li>📊 SHAP values - Đóng góp của các yếu tố lâm sàng</li>
            <li>🔥 Grad-CAM heatmaps - Vùng quan trọng trên X-ray</li>
            <li>📈 Attention visualization - Phân đoạn quan trọng trên ECG</li>
          </ul>
        </div>
      )}

      {hasExplainability && (
        <>
          {/* Tabs */}
          <div className="explainability-tabs">
            <button
              className={`tab-button ${activeTab === 'overview' ? 'active' : ''}`}
              onClick={() => setActiveTab('overview')}
            >
              📋 Tổng Quan
            </button>
            <button
              className={`tab-button ${activeTab === 'shap' ? 'active' : ''}`}
              onClick={() => setActiveTab('shap')}
            >
              📊 SHAP Values
            </button>
            <button
              className={`tab-button ${activeTab === 'gradcam' ? 'active' : ''}`}
              onClick={() => setActiveTab('gradcam')}
            >
              🔥 Grad-CAM
            </button>
            <button
              className={`tab-button ${activeTab === 'attention' ? 'active' : ''}`}
              onClick={() => setActiveTab('attention')}
            >
              📈 ECG Attention
            </button>
          </div>

          {/* Tab Content */}
          <div className="tab-content">
            {activeTab === 'overview' && (
              <div className="overview-tab">
                <h3>Các yếu tố đóng góp chính</h3>
                {results.explanations.ecg_shap ? (
                  <div className="contributors-list">
                    {results.explanations.ecg_shap.top_features.slice(0, 5).map((feature, idx) => (
                      <div key={idx} className="contributor-item">
                        <span className="contributor-rank">#{idx + 1}</span>
                        <span className="contributor-name">{feature.feature_vi}</span>
                        <div className="contributor-bar">
                          <div 
                            className={`contributor-fill ${feature.shap_value > 0 ? 'positive' : 'negative'}`}
                            style={{ width: `${Math.abs(feature.shap_value) * 100}%` }}
                          />
                        </div>
                        <span className={`contributor-value ${feature.shap_value > 0 ? 'positive' : 'negative'}`}>
                          {feature.shap_value > 0 ? '↑' : '↓'} {(Math.abs(feature.shap_value) * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                ) : results.explanations.heart_shap ? (
                  <div className="contributors-list">
                    {results.explanations.heart_shap.top_features.slice(0, 5).map((feature, idx) => (
                      <div key={idx} className="contributor-item">
                        <span className="contributor-rank">#{idx + 1}</span>
                        <span className="contributor-name">{feature.feature_vi}</span>
                        <div className="contributor-bar">
                          <div 
                            className={`contributor-fill ${feature.shap_value > 0 ? 'positive' : 'negative'}`}
                            style={{ width: `${Math.abs(feature.shap_value) * 100}%` }}
                          />
                        </div>
                        <span className={`contributor-value ${feature.shap_value > 0 ? 'positive' : 'negative'}`}>
                          {feature.shap_value > 0 ? '↑' : '↓'} {(Math.abs(feature.shap_value) * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                ) : results.explanations.heart_risk_scores ? (
                  <div className="risk-scores-overview">
                    <h4>Điểm đánh giá rủi ro lâm sàng</h4>
                    {Object.entries(results.explanations.heart_risk_scores).map(([scoreName, scoreData]) => (
                      <div key={scoreName} className="risk-score-item">
                        <span className="score-name">{scoreName.toUpperCase()}</span>
                        <span className="score-value">{scoreData.score}</span>
                        <span className={`score-category ${scoreData.risk_category.toLowerCase()}`}>
                          {scoreData.risk_category}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p>Không có dữ liệu (cần dữ liệu lâm sàng hoặc X-ray)</p>
                )}
              </div>
            )}

            {activeTab === 'shap' && (
              <div className="shap-tab">
                <h3>SHAP Values - Đóng góp của các yếu tố</h3>
                {results.explanations.ecg_shap ? (
                  <div className="shap-visualization">
                    <div className="shap-features">
                      <h4>Top {results.explanations.ecg_shap.top_features.length} yếu tố ECG quan trọng nhất</h4>
                      <div className="shap-features-list">
                        {results.explanations.ecg_shap.top_features.map((feature, idx) => (
                          <div key={idx} className="shap-feature-item">
                            <div className="feature-header">
                              <span className="feature-rank">#{idx + 1}</span>
                              <span className="feature-name">{feature.feature_vi}</span>
                              <span className={`feature-impact ${feature.shap_value > 0 ? 'positive' : 'negative'}`}>
                                {feature.impact === 'tăng' ? '↑' : '↓'} {(Math.abs(feature.shap_value) * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="feature-details">
                              <span className="feature-value">Giá trị: {feature.value_display}</span>
                              <div className="feature-bar">
                                <div 
                                  className={`feature-bar-fill ${feature.shap_value > 0 ? 'positive' : 'negative'}`}
                                  style={{ width: `${Math.abs(feature.shap_value) * 100}%` }}
                                />
                              </div>
                            </div>
                            <p className="feature-explanation">{feature.explanation_vi}</p>
                          </div>
                        ))}
                      </div>
                      <div className="shap-summary">
                        <p><strong>Giá trị cơ sở (Base value):</strong> {(results.explanations.ecg_shap.base_value * 100).toFixed(1)}%</p>
                        <p><strong>Dự đoán cuối cùng:</strong> {(results.explanations.ecg_shap.prediction * 100).toFixed(1)}%</p>
                        <p className="shap-note">
                          💡 SHAP values cho biết mỗi yếu tố ECG đóng góp bao nhiêu vào dự đoán cuối cùng. 
                          Giá trị dương (↑) tăng nguy cơ, giá trị âm (↓) giảm nguy cơ.
                        </p>
                      </div>
                    </div>
                  </div>
                ) : results.explanations.heart_shap ? (
                  <div className="shap-visualization">
                    <div className="shap-features">
                      <h4>Top {results.explanations.heart_shap.top_features.length} yếu tố lâm sàng quan trọng nhất</h4>
                      <div className="shap-features-list">
                        {results.explanations.heart_shap.top_features.map((feature, idx) => (
                          <div key={idx} className="shap-feature-item">
                            <div className="feature-header">
                              <span className="feature-rank">#{idx + 1}</span>
                              <span className="feature-name">{feature.feature_vi}</span>
                              <span className={`feature-impact ${feature.shap_value > 0 ? 'positive' : 'negative'}`}>
                                {feature.impact === 'tăng' ? '↑' : '↓'} {(Math.abs(feature.shap_value) * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="feature-details">
                              <span className="feature-value">Giá trị: {feature.value_display}</span>
                              <div className="feature-bar">
                                <div 
                                  className={`feature-bar-fill ${feature.shap_value > 0 ? 'positive' : 'negative'}`}
                                  style={{ width: `${Math.abs(feature.shap_value) * 100}%` }}
                                />
                              </div>
                            </div>
                            <p className="feature-explanation">{feature.explanation_vi}</p>
                          </div>
                        ))}
                      </div>
                      <div className="shap-summary">
                        <p><strong>Giá trị cơ sở (Base value):</strong> {(results.explanations.heart_shap.base_value * 100).toFixed(1)}%</p>
                        <p><strong>Dự đoán cuối cùng:</strong> {(results.explanations.heart_shap.prediction * 100).toFixed(1)}%</p>
                        <p className="shap-note">
                          💡 SHAP values cho biết mỗi yếu tố đóng góp bao nhiêu vào dự đoán cuối cùng. 
                          Giá trị dương (↑) tăng nguy cơ, giá trị âm (↓) giảm nguy cơ.
                        </p>
                      </div>
                    </div>
                  </div>
                ) : (
                  <p>Không có dữ liệu SHAP (cần dữ liệu lâm sàng hoặc ECG)</p>
                )}
              </div>
            )}

            {activeTab === 'gradcam' && (
              <div className="gradcam-tab">
                <h3>Grad-CAM Heatmap - Vùng quan trọng trên X-ray</h3>
                {results.explanations.lung && results.explanations.lung.heatmaps ? (
                  <div className="gradcam-visualization">
                    <div className="heatmap-info">
                      <p className="info-note">
                        💡 Heatmap hiển thị các vùng trên X-ray mà mô hình AI tập trung vào khi đưa ra dự đoán. 
                        Vùng màu đỏ/vàng là vùng quan trọng nhất.
                      </p>
                    </div>
                    {results.explanations.lung.heatmaps.map((heatmap, idx) => (
                      <div key={idx} className="heatmap-item">
                        <h4>{heatmap.disease} - {(heatmap.confidence * 100).toFixed(1)}% confidence</h4>
                        {heatmap.heatmap_path && (
                          <img 
                            src={`http://localhost:5000${heatmap.heatmap_path}`}
                            alt={`${heatmap.disease} Heatmap`}
                            className="gradcam-image"
                            onError={(e) => {
                              e.target.style.display = 'none';
                              e.target.nextSibling.style.display = 'block';
                            }}
                          />
                        )}
                        <p style={{display: 'none', color: '#666', fontStyle: 'italic'}}>
                          Không thể tải heatmap từ server
                        </p>
                        {heatmap.bbox && (
                          <div className="bbox-info">
                            <p><strong>Vùng phát hiện:</strong> x={heatmap.bbox[0]}, y={heatmap.bbox[1]}, 
                            w={heatmap.bbox[2]}, h={heatmap.bbox[3]}</p>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : results.explanations.gradcam_heatmap_path ? (
                  <div className="gradcam-visualization">
                    <img 
                      src={results.explanations.gradcam_heatmap_path} 
                      alt="Grad-CAM Heatmap"
                      className="gradcam-image"
                    />
                    {results.explanations.cardiac_region && (
                      <div className="cardiac-region-info">
                        <h4>Vùng tim được phát hiện</h4>
                        <p>
                          Tọa độ: ({results.explanations.cardiac_region.x_min}, 
                          {results.explanations.cardiac_region.y_min}) - 
                          ({results.explanations.cardiac_region.x_max}, 
                          {results.explanations.cardiac_region.y_max})
                        </p>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="no-data-message">
                    <p>Không có dữ liệu Grad-CAM (cần ảnh X-ray)</p>
                    <p className="hint">
                      💡 Upload ảnh X-ray ngực để xem heatmap hiển thị các vùng quan trọng 
                      mà mô hình AI sử dụng để đưa ra dự đoán
                    </p>
                  </div>
                )}
              </div>
            )}

            {activeTab === 'attention' && (
              <div className="attention-tab">
                <h3>ECG Attention - Phân đoạn quan trọng</h3>
                {results.explanations.ecg_plots ? (
                  <div className="attention-visualization">
                    <div className="ecg-plots">
                      {/* Main 12-lead plot */}
                      {results.explanations.ecg_plots.main_plot && (
                        <div className="ecg-plot-section">
                          <h4>📊 Điện Tâm Đồ 12 Chuyển Đạo</h4>
                          <img 
                            key={results.explanations.ecg_plots.timestamp}
                            src={`http://localhost:5000${results.explanations.ecg_plots.main_plot}`}
                            alt="12-Lead ECG"
                            className="ecg-plot-image"
                            onError={(e) => {
                              console.error('Failed to load ECG plot:', e.target.src);
                              e.target.style.display = 'none';
                              e.target.nextSibling.style.display = 'block';
                            }}
                            onLoad={() => console.log('ECG plot loaded successfully')}
                          />
                          <p style={{display: 'none', color: '#666', fontStyle: 'italic'}}>
                            Không thể tải biểu đồ ECG từ server
                          </p>
                        </div>
                      )}
                      
                      {/* Lead II detail plot */}
                      {results.explanations.ecg_plots.lead_ii_plot && (
                        <div className="ecg-plot-section">
                          <h4>🔍 Chuyển Đạo II Chi Tiết (với vùng bất thường)</h4>
                          <img 
                            key={results.explanations.ecg_plots.timestamp + '_lead2'}
                            src={`http://localhost:5000${results.explanations.ecg_plots.lead_ii_plot}`}
                            alt="Lead II Detail"
                            className="ecg-plot-image"
                            onError={(e) => {
                              console.error('Failed to load Lead II plot:', e.target.src);
                              e.target.style.display = 'none';
                              e.target.nextSibling.style.display = 'block';
                            }}
                            onLoad={() => console.log('Lead II plot loaded successfully')}
                          />
                          <p style={{display: 'none', color: '#666', fontStyle: 'italic'}}>
                            Không thể tải biểu đồ ECG từ server
                          </p>
                          <div className="ecg-plot-info">
                            <p className="info-note">
                              💡 Vùng được tô màu hiển thị các phân đoạn bất thường mà mô hình AI phát hiện:
                            </p>
                            <ul className="abnormality-legend">
                              <li><span className="legend-color" style={{backgroundColor: '#ff4444'}}></span> Đỏ: Bất thường nghiêm trọng (nhịp tim nhanh, lệch ST)</li>
                              <li><span className="legend-color" style={{backgroundColor: '#ffaa00'}}></span> Cam: Cảnh báo (nhịp tim chậm, nhịp không đều)</li>
                              <li><span className="legend-color" style={{backgroundColor: '#44ff44'}}></span> Xanh: Bình thường</li>
                            </ul>
                          </div>
                        </div>
                      )}
                    </div>
                    
                    {/* Lead importance from ecg_attention */}
                    {results.explanations.ecg_attention && results.explanations.ecg_attention.lead_importance && (
                      <div className="lead-importance">
                        <h4>Độ quan trọng của các chuyển đạo</h4>
                        <div className="lead-bars">
                          {Object.entries(results.explanations.ecg_attention.lead_importance)
                            .sort((a, b) => b[1] - a[1])
                            .map(([lead, importance]) => (
                              <div key={lead} className="lead-bar-item">
                                <span className="lead-label">{lead}</span>
                                <div className="lead-bar">
                                  <div 
                                    className="lead-bar-fill"
                                    style={{ width: `${importance * 100}%` }}
                                  />
                                </div>
                                <span className="lead-value">{(importance * 100).toFixed(1)}%</span>
                              </div>
                            ))}
                        </div>
                      </div>
                    )}
                  </div>
                ) : results.explanations.ecg_attention_path ? (
                  <div className="attention-visualization">
                    <img 
                      src={results.explanations.ecg_attention_path} 
                      alt="ECG Attention Visualization"
                      className="attention-image"
                    />
                  </div>
                ) : (
                  <div className="no-data-message">
                    <p>Không có dữ liệu ECG (cần tín hiệu ECG)</p>
                    <p className="hint">
                      💡 Upload file ECG để xem biểu đồ điện tâm đồ với các vùng bất thường được đánh dấu
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};

export default ExplainabilityDisplay;
