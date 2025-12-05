// frontend/src/pages/History.js
import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import api from '../services/api';

const diseaseLabels = {
  diabetes: 'Tiểu đường',
  heart: 'Tim mạch',
  liver: 'Bệnh gan',
  lung: 'Phổi (X-ray)',
  ckd: 'Suy thận (CKD)',
  hypertension: 'Tăng huyết áp',
  stroke: 'Đột quỵ',
  anemia: 'Thiếu máu'  
};

export default function History() {
  const [rows, setRows] = useState([]);
  const [patients, setPatients] = useState([]);
  const [filter, setFilter] = useState({ disease: '', start_date: '', end_date: '', patientId: '' });
  const [loading, setLoading] = useState(true);

  // Fetch patients for dropdown
  const fetchPatients = async () => {
    try {
      const res = await api.get('/patients');
      setPatients(res.data || []);
    } catch (err) {
      console.error(err);
    }
  };

  const fetchHistory = async () => {
    setLoading(true);
    const params = {};
    if (filter.disease)    params.disease    = filter.disease;
    if (filter.start_date) params.start_date = filter.start_date;
    if (filter.end_date)   params.end_date   = filter.end_date;
    if (filter.patientId)  params.patientId  = filter.patientId;
    try {
      const res = await api.get('/history', { params });
      setRows(res.data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchPatients(); fetchHistory(); }, []);

  const handleChange = e => {
    const { name, value } = e.target;
    setFilter(f => ({ ...f, [name]: value }));
  };

  const handleFilter = e => {
    e.preventDefault();
    fetchHistory();
  };

  const handleReset = () => {
    setFilter({ disease: '', start_date: '', end_date: '', patientId: '' });
    setTimeout(() => fetchHistory(), 100);
  };

  // Build link export excel
  const buildExportLink = () => {
    const qs = new URLSearchParams(filter).toString();
    return `http://localhost:5000/export_excel?${qs}`;
  };

  const filteredRows = rows.filter(r => r.disease && typeof r.probability === 'number');

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <h1 className="page-header-modern-title">📜 Lịch sử dự đoán</h1>
        <p className="page-header-modern-subtitle">Xem và xuất báo cáo lịch sử chẩn đoán</p>
      </div>

      {/* Filter Card */}
      <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0 }}>🔍 Bộ lọc</h5>
        </div>
        <div className="modern-card-body">
          <form onSubmit={handleFilter}>
            <div className="grid-modern grid-modern-4" style={{ gap: 'var(--spacing-md)' }}>
              {/* Disease Filter */}
              <div>
                <label className="input-label">Loại bệnh</label>
                <select 
                  className="input-modern" 
                  name="disease" 
                  value={filter.disease} 
                  onChange={handleChange}
                >
                  <option value="">Tất cả</option>
                  <option value="diabetes">Tiểu đường</option>
                  <option value="heart">Tim mạch</option>
                  <option value="liver">Bệnh gan</option>
                  <option value="lung">Phổi (X-ray)</option>
                  <option value="ckd">Suy thận (CKD)</option>
                  <option value="hypertension">Tăng huyết áp</option>
                  <option value="stroke">Đột quỵ</option>
                  <option value="anemia">Thiếu máu</option>  
                </select>
              </div>

              {/* Patient Filter */}
              <div>
                <label className="input-label">Bệnh nhân</label>
                <select 
                  className="input-modern" 
                  name="patientId" 
                  value={filter.patientId} 
                  onChange={handleChange}
                >
                  <option value="">Tất cả</option>
                  {patients.map(p => (
                    <option key={p.id} value={p.id}>
                      {p.name} {p.mrn ? `(${p.mrn})` : ''}
                    </option>
                  ))}
                </select>
              </div>

              {/* Date From */}
              <div>
                <label className="input-label">Từ ngày</label>
                <input 
                  type="date" 
                  className="input-modern" 
                  name="start_date" 
                  value={filter.start_date} 
                  onChange={handleChange} 
                />
              </div>

              {/* Date To */}
              <div>
                <label className="input-label">Đến ngày</label>
                <input 
                  type="date" 
                  className="input-modern" 
                  name="end_date" 
                  value={filter.end_date} 
                  onChange={handleChange} 
                />
              </div>
            </div>

            {/* Action Buttons */}
            <div className="flex gap-sm" style={{ marginTop: 'var(--spacing-lg)' }}>
              <button type="submit" className="btn-modern btn-modern-primary">
                🔍 Lọc
              </button>
              <button 
                type="button" 
                className="btn-modern btn-modern-outline"
                onClick={handleReset}
              >
                🔄 Reset
              </button>
              <a 
                href={buildExportLink()} 
                className="btn-modern btn-modern-success"
                style={{ textDecoration: 'none' }}
              >
                📊 Xuất Excel
              </a>
            </div>
          </form>
        </div>
      </div>

      {/* Results Card */}
      <div className="modern-card slide-up" style={{ animationDelay: '0.1s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0 }}>
            📋 Kết quả ({filteredRows.length} bản ghi)
          </h5>
        </div>
        <div className="modern-card-body">
          {loading ? (
            <div style={{ textAlign: 'center', padding: '3rem' }}>
              <div className="spinner-modern" style={{ margin: '0 auto' }}></div>
              <p style={{ marginTop: '1rem', color: 'var(--gray-600)' }}>Đang tải dữ liệu...</p>
            </div>
          ) : filteredRows.length === 0 ? (
            <div style={{ textAlign: 'center', padding: '4rem 2rem' }}>
              <div style={{ fontSize: '4rem', marginBottom: '1rem', color: 'var(--gray-400)' }}>📭</div>
              <h5 style={{ color: 'var(--gray-600)', marginBottom: '0.5rem' }}>Không có dữ liệu</h5>
              <p style={{ color: 'var(--gray-500)', margin: 0 }}>
                Không tìm thấy lịch sử chẩn đoán phù hợp với bộ lọc
              </p>
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table className="table-modern">
                <thead>
                  <tr>
                    <th>Thời gian</th>
                    <th>Bệnh nhân</th>
                    <th>Loại bệnh</th>
                    <th>Xác suất</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.map((r, i) => (
                    <tr key={i}>
                      <td style={{ fontSize: '0.875rem', color: 'var(--gray-700)' }}>
                        {new Date(r.timestamp).toLocaleString('vi-VN')}
                      </td>
                      <td style={{ fontWeight: 500 }}>
                        {r.patient ? `${r.patient.name}${r.patient.mrn ? ' ('+r.patient.mrn+')' : ''}` : '-'}
                      </td>
                      <td>
                        <span className="badge-modern badge-modern-primary">
                          {diseaseLabels[r.disease] || r.disease}
                        </span>
                      </td>
                      <td>
                        <span className={`badge-modern ${
                          r.probability > 70 ? 'badge-modern-danger' :
                          r.probability > 40 ? 'badge-modern-warning' :
                          'badge-modern-success'
                        }`}>
                          {r.probability.toFixed(2)}%
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Back Button */}
      <div style={{ marginTop: 'var(--spacing-xl)' }}>
        <Link to="/" className="btn-modern btn-modern-outline">
          ← Quay lại Dashboard
        </Link>
      </div>
    </div>
  );
}
