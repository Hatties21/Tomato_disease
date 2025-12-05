// frontend/src/pages/Result.js 
import React, { useState, useEffect } from 'react';
import { useLocation, useNavigate, Link } from 'react-router-dom';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend
} from 'chart.js';
import { Bar } from 'react-chartjs-2';

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

// Map lại label cho đẹp
const diseaseLabels = [
  'Diabetes',
  'Heart',
  'Liver',
  'Lung',
  'CKD',
  'Hypertension',
  'Stroke',
  'Anemia'   // 🔹 NEW
];

export default function Result({ results: propResults }) {
  const location = useLocation();
  const navigate = useNavigate();
  const [threshold, setThreshold] = useState(50);

  // Lấy kết quả từ props (Records) hoặc từ state (Dashboard)
  const stateResults = location.state?.results;
  const resultsRaw = propResults || stateResults;

  // Unwrap nếu lồng { results: {...} }
  const raw = resultsRaw?.results ? resultsRaw.results : resultsRaw;

  // Nếu có thêm probabilities thì lấy ra
  const probObj = raw?.probabilities ? raw.probabilities : raw;
  const explanations = raw?.explanations || null;
  const treatmentRecommendations = raw?.treatment_recommendations || null;
  const personalizedSummary = raw?.personalized_summary || null;

  // Chuẩn hoá key về lowercase để tránh mismatch
  const results = {};
  if (probObj) {
    Object.entries(probObj).forEach(([k, v]) => {
      results[k.toLowerCase()] = v;
    });
  }

  // Nếu không có kết quả nào thì redirect về Dashboard
  useEffect(() => {
    if (!probObj) navigate('/');
  }, [probObj, navigate]);

  if (!probObj) return null;

  // Lấy xác suất (nếu thiếu thì để 0)
  const probs = [
    results.diabetes ?? 0,
    results.heart ?? 0,
    results.liver ?? 0,
    results.lung ?? 0,
    results.ckd ?? 0,
    results.hypertension ?? 0,
    results.stroke ?? 0,
    results.anemia ?? 0    // 🔹 NEW
  ];

  // Biểu đồ xác suất
  const probData = {
    labels: diseaseLabels,
    datasets: [{
      label: 'Xác suất (%)',
      data: probs,
      backgroundColor: [
        'rgba(75,192,192,0.5)',     // Diabetes
        'rgba(255,99,132,0.5)',     // Heart
        'rgba(255,206,86,0.5)',     // Liver
        'rgba(54,162,235,0.5)',     // Lung
        'rgba(91,52,235,0.5)',      // CKD
        'rgba(255,159,64,0.5)',     // Hypertension
        'rgba(153,102,255,0.5)',    // Stroke
        'rgba(0,200,100,0.5)'       // 🔹 Anemia
      ]
    }]
  };
  const probOptions = {
    responsive: true,
    plugins: { tooltip: { enabled: true }, legend: { display: false } },
    scales: { y: { beginAtZero: true, max: 100 } }
  };

  // Biểu đồ so sánh với threshold (ví dụ Diabetes)
  const compareData = {
    labels: ['Xác suất', 'Threshold'],
    datasets: [{
      data: [probs[0], threshold],
      backgroundColor: [
        'rgba(75,192,192,0.5)',
        'rgba(201,203,207,0.5)'
      ]
    }]
  };
  const compareOptions = {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: { y: { beginAtZero: true, max: 100 } }
  };

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl">
        <h1 className="page-header-modern-title">📊 Kết quả Chẩn đoán</h1>
        <p className="page-header-modern-subtitle">Phân tích chi tiết và khuyến nghị điều trị</p>
      </div>

      {/* Action Buttons */}
      <div className="flex gap-md mb-xl" style={{ flexWrap: 'wrap' }}>
        <a href="http://localhost:5000/export_pdf" className="btn-modern btn-modern-outline">
          📄 Export PDF
        </a>
        <a href="http://localhost:5000/export_excel" className="btn-modern btn-modern-outline">
          📊 Export Excel
        </a>
        <Link to="/history" className="btn-modern btn-modern-ghost">
          ← Quay lại lịch sử
        </Link>
      </div>

      {/* Main Chart */}
      <div className="modern-card mb-xl slide-up">
        <div className="modern-card-header">
          <h5>📈 Xác suất Nguy cơ Bệnh</h5>
        </div>
        <div className="modern-card-body">
          <Bar data={probData} options={probOptions} />
        </div>
      </div>

      {/* Threshold Control */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.1s' }}>
        <div className="modern-card-body">
          <label htmlFor="threshold-slider" className="input-label">
            Ngưỡng cảnh báo: <strong className="text-primary-600">{threshold}%</strong>
          </label>
          <input
            id="threshold-slider"
            type="range"
            className="form-range w-100"
            min="0"
            max="100"
            value={threshold}
            onChange={e => setThreshold(Number(e.target.value))}
            style={{ accentColor: 'var(--primary-500)' }}
          />
          <div className="flex justify-between mt-sm" style={{ fontSize: '0.75rem', color: 'var(--gray-600)' }}>
            <span>0%</span>
            <span>50%</span>
            <span>100%</span>
          </div>
        </div>
      </div>

      {/* Comparison Chart */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.2s' }}>
        <div className="modern-card-header">
          <h5>⚖️ So sánh với Ngưỡng</h5>
        </div>
        <div className="modern-card-body">
          <Bar data={compareData} options={compareOptions} />
        </div>
      </div>

      {/* Personalized Summary */}
      {personalizedSummary && (
        <div className="alert-modern alert-modern-info mb-xl slide-up" style={{ animationDelay: '0.3s' }}>
          <div className="alert-modern-icon">📋</div>
          <div className="alert-modern-content">
            <div className="alert-modern-title">Tóm tắt & Khuyến nghị</div>
            <div style={{ whiteSpace: 'pre-wrap', lineHeight: '1.8', marginTop: '0.5rem' }}>
              {personalizedSummary}
            </div>
          </div>
        </div>
      )}

      {/* Treatment Recommendations */}
      {treatmentRecommendations && Object.keys(treatmentRecommendations).length > 0 && (
        <div className="mb-xl">
          <h2 className="mb-lg" style={{ fontSize: '1.75rem', fontWeight: 700, color: 'var(--gray-900)' }}>
            💊 Khuyến nghị Điều trị
          </h2>
          
          <div className="grid-modern grid-modern-1" style={{ gap: 'var(--spacing-lg)' }}>
            {Object.entries(treatmentRecommendations).map(([disease, rec], index) => (
              <div key={disease} className="modern-card slide-up" style={{ animationDelay: `${0.4 + index * 0.1}s` }}>
                <div className={`modern-card-header ${
                  rec.risk_level === 'High' ? 'bg-danger' :
                  rec.risk_level === 'Medium' ? 'bg-warning' :
                  'bg-success'
                }`} style={{
                  background: rec.risk_level === 'High' 
                    ? 'linear-gradient(135deg, #f44336 0%, #d32f2f 100%)'
                    : rec.risk_level === 'Medium'
                    ? 'linear-gradient(135deg, #ff9800 0%, #f57c00 100%)'
                    : 'linear-gradient(135deg, #4caf50 0%, #388e3c 100%)'
                }}>
                  <div>
                    <h5 style={{ margin: 0, fontSize: '1.25rem' }}>
                      {disease.charAt(0).toUpperCase() + disease.slice(1)}
                    </h5>
                    <div style={{ fontSize: '0.875rem', opacity: 0.9, marginTop: '0.25rem' }}>
                      Xác suất: {rec.probability.toFixed(1)}% • Mức độ: {rec.risk_level}
                    </div>
                  </div>
                  <span className={`badge-modern ${
                    rec.urgency === 'high' ? 'badge-modern-danger' :
                    rec.urgency === 'medium' ? 'badge-modern-warning' :
                    'badge-modern-success'
                  }`} style={{ background: 'rgba(255,255,255,0.2)', color: 'white' }}>
                    {rec.urgency === 'high' ? '🚨 Khẩn cấp' :
                     rec.urgency === 'medium' ? '⚠️ Ưu tiên' :
                     '✅ Theo dõi'}
                  </span>
                </div>
                
                <div className="modern-card-body">
                  {/* Lifestyle Changes */}
                  {rec.lifestyle_changes && rec.lifestyle_changes.length > 0 && (
                    <div className="mb-lg">
                      <div className="flex items-center gap-sm mb-md">
                        <div className="stats-card-icon stats-card-icon-primary" style={{ width: '2rem', height: '2rem', fontSize: '1rem' }}>
                          🏃
                        </div>
                        <h6 style={{ margin: 0, fontWeight: 600, color: 'var(--primary-700)' }}>
                          Thay đổi lối sống
                        </h6>
                      </div>
                      <ul style={{ marginLeft: '2.5rem', color: 'var(--gray-700)' }}>
                        {rec.lifestyle_changes.map((item, idx) => (
                          <li key={idx} style={{ marginBottom: '0.5rem' }}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Monitoring */}
                  {rec.monitoring && rec.monitoring.length > 0 && (
                    <div className="mb-lg">
                      <div className="flex items-center gap-sm mb-md">
                        <div className="stats-card-icon stats-card-icon-success" style={{ width: '2rem', height: '2rem', fontSize: '1rem' }}>
                          📊
                        </div>
                        <h6 style={{ margin: 0, fontWeight: 600, color: 'var(--success-700)' }}>
                          Theo dõi & Kiểm tra
                        </h6>
                      </div>
                      <ul style={{ marginLeft: '2.5rem', color: 'var(--gray-700)' }}>
                        {rec.monitoring.map((item, idx) => (
                          <li key={idx} style={{ marginBottom: '0.5rem' }}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Medications */}
                  {rec.medications && rec.medications.length > 0 && (
                    <div className="mb-lg">
                      <div className="flex items-center gap-sm mb-md">
                        <div className="stats-card-icon stats-card-icon-warning" style={{ width: '2rem', height: '2rem', fontSize: '1rem' }}>
                          💊
                        </div>
                        <h6 style={{ margin: 0, fontWeight: 600, color: 'var(--warning-700)' }}>
                          Thuốc & Điều trị
                        </h6>
                      </div>
                      <ul style={{ marginLeft: '2.5rem', color: 'var(--gray-700)' }}>
                        {rec.medications.map((item, idx) => (
                          <li key={idx} style={{ marginBottom: '0.5rem' }}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Drug Warnings */}
                  {rec.drug_warnings && rec.drug_warnings.length > 0 && (
                    <div className="alert-modern alert-modern-warning mb-md">
                      <div className="alert-modern-icon">⚠️</div>
                      <div className="alert-modern-content">
                        <div className="alert-modern-title">Cảnh báo tương tác thuốc</div>
                        <ul style={{ marginTop: '0.5rem', marginBottom: 0 }}>
                          {rec.drug_warnings.map((warning, idx) => (
                            <li key={idx}>{warning}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  )}

                  {/* Mental Health Note */}
                  {rec.note && (
                    <div className="alert-modern alert-modern-info">
                      <div className="alert-modern-icon">💡</div>
                      <div className="alert-modern-content">
                        <strong>Lưu ý:</strong> {rec.note}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
          
          {/* Disclaimer */}
          <div className="alert-modern alert-modern-warning mt-lg">
            <div className="alert-modern-icon">⚠️</div>
            <div className="alert-modern-content">
              <div className="alert-modern-title">Lưu ý quan trọng</div>
              <p style={{ marginTop: '0.5rem', marginBottom: 0 }}>
                Đây chỉ là khuyến nghị từ hệ thống AI hỗ trợ. 
                Vui lòng tham khảo ý kiến bác sĩ chuyên khoa để được chẩn đoán và điều trị chính xác. 
                Không tự ý dùng thuốc khi chưa có chỉ định của bác sĩ.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Explanations nếu có */}
      {explanations && Object.keys(explanations).length > 0 && (
        <div className="modern-card mb-xl">
          <div className="modern-card-header">
            <h5>🔍 Giải thích Chi tiết</h5>
          </div>
          <div className="modern-card-body">
            <pre style={{ 
              whiteSpace: 'pre-wrap', 
              background: 'var(--gray-100)', 
              padding: 'var(--spacing-lg)', 
              borderRadius: 'var(--radius-md)',
              fontSize: '0.875rem',
              color: 'var(--gray-800)',
              overflow: 'auto'
            }}>
              {JSON.stringify(explanations, null, 2)}
            </pre>
          </div>
        </div>
      )}

      {/* Back Button */}
      <div className="flex justify-center mt-xl">
        <Link to="/" className="btn-modern btn-modern-primary">
          ← Quay lại Dashboard
        </Link>
      </div>
    </div>
  );
}
