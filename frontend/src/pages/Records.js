// frontend/src/pages/Records.js
import React, { useState } from 'react';
import api from '../services/api';
import Result from './Result';

export default function Records() {
  const [patient, setPatient] = useState({ mrn: '', name: '', sex: 'O', dob: '' });
  const [note, setNote] = useState('');
  const [files, setFiles] = useState([]);
  const [uploadRes, setUploadRes] = useState(null);

  const [parsedFields, setParsedFields] = useState({});
  const [warnings, setWarnings] = useState([]);
  const [diagnoseRes, setDiagnoseRes] = useState(null);

  const [loading, setLoading] = useState(false);

  const computeAgeFromDob = (dob) => {
    if (!dob) return undefined;
    const birth = new Date(dob);
    if (Number.isNaN(birth.getTime())) return undefined;
    const age = Math.floor((Date.now() - birth.getTime()) / (365.25 * 24 * 3600 * 1000));
    return age >= 0 && age < 150 ? age : undefined;
  };

  const mergeDemographics = (fields) => {
    const next = { ...fields };
    if (next.Age === undefined || next.Age === null) {
      const age = computeAgeFromDob(patient.dob);
      if (age !== undefined) next.Age = age;
      else next.Age = '';
    }
    if (next.Gender === undefined || next.Gender === null) {
      if (patient.sex === 'F') next.Gender = 0;
      else if (patient.sex === 'M') next.Gender = 1;
      else next.Gender = '';
    }
    return next;
  };

  const handleFile = (e) => setFiles(Array.from(e.target.files || []));

  const submitUpload = async (e) => {
    e.preventDefault();
    if (!files.length) { alert('Chọn ít nhất 1 file PDF/JPG/PNG'); return; }
    const fd = new FormData();
    fd.append('mrn', patient.mrn);
    fd.append('name', patient.name);
    fd.append('sex', patient.sex);
    fd.append('dob', patient.dob);
    fd.append('note', note);
    files.forEach(f => fd.append('files', f));
    setLoading(true);
    try {
      const res = await api.post('/records/upload', fd, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setUploadRes(res.data);
      setParsedFields({});
      setWarnings([]);
      setDiagnoseRes(null);
    } catch (err) {
      alert(err.message || 'Upload thất bại');
    } finally {
      setLoading(false);
    }
  };

  const doParse = async () => {
    if (!uploadRes?.encounter?.id) { alert('Chưa có Encounter'); return; }
    setLoading(true);
    try {
      const res = await api.post('/records/parse', { encounterId: uploadRes.encounter.id });
      const merged = mergeDemographics(res.data.fields || {});
      setParsedFields(merged);
      setWarnings(res.data.warnings || []);
    } catch (err) {
      alert(err.message || 'Parse thất bại');
    } finally {
      setLoading(false);
    }
  };

  const changeField = (k, v) => {
    // Validate numeric fields
    if (v !== '' && v !== null && v !== undefined) {
      const numValue = parseFloat(v);
      if (isNaN(numValue)) {
        alert(`${k} phải là số hợp lệ`);
        return;
      }
      setParsedFields(prev => ({ ...prev, [k]: numValue }));
    } else {
      setParsedFields(prev => ({ ...prev, [k]: v }));
    }
  };

  const doDiagnose = async () => {
    if (!uploadRes?.encounter?.id) {
      alert('Chưa có Encounter');
      return;
    }

    // Tự động ghép Age/Gender từ thông tin bệnh nhân nếu parser chưa trả về
    const fieldsForRequest = mergeDemographics(parsedFields);
    if (fieldsForRequest !== parsedFields) {
      setParsedFields(fieldsForRequest);
    }
    
    // Validate required fields
    const requiredFields = ['Age', 'Gender'];
    const missing = requiredFields.filter(f => 
      fieldsForRequest[f] === undefined || fieldsForRequest[f] === '' || fieldsForRequest[f] === null
    );
    
    if (missing.length > 0) {
      alert(`⚠️ Thiếu các trường bắt buộc:\n${missing.join(', ')}\n\nVui lòng điền đầy đủ thông tin trước khi chẩn đoán.`);
      return;
    }
    
    setLoading(true);
    try {
      console.log('→ Sending diagnosis request from records...');
      const res = await api.post('/records/diagnose', {
        encounterId: uploadRes.encounter.id,
        overrides: fieldsForRequest
      });
      console.log('✓ Diagnosis completed from records');
      
      // Handle response format
      const probabilities = res.data.probabilities || res.data.results?.probabilities || {};
      const explanations = res.data.explanations || res.data.results?.explanations || {};
      
      setDiagnoseRes({
        probabilities,
        explanations,
        encounter: res.data.encounter,
        patient: res.data.patient
      });
    } catch (err) {
      console.error('❌ Diagnosis error:', err);
      
      // Extract error message from response
      let errorMessage = 'Chẩn đoán thất bại';
      
      if (err.response?.data) {
        const errorData = err.response.data;
        if (errorData.error) {
          errorMessage = errorData.error;
          if (errorData.details) {
            errorMessage += `\n\nChi tiết: ${errorData.details}`;
          }
          if (errorData.action) {
            errorMessage += `\n\n${errorData.action}`;
          }
        }
      } else if (err.message) {
        errorMessage = err.message;
      }
      
      alert(`❌ Lỗi:\n\n${errorMessage}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
      {/* Page Header */}
      <div className="page-header-modern mb-xl fade-in">
        <h1 className="page-header-modern-title">📋 Hồ sơ bệnh án</h1>
        <p className="page-header-modern-subtitle">Upload, Parse & Chẩn đoán từ hồ sơ y tế</p>
      </div>

      <form onSubmit={submitUpload} className="modern-card mb-xl slide-up" style={{ animationDelay: '0s' }}>
        <div className="modern-card-header">
          <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>📤</span>
            <span>Tải lên hồ sơ</span>
          </h5>
        </div>
        <div className="modern-card-body">
          <div className="grid-modern grid-modern-4" style={{ marginBottom: 'var(--spacing-lg)' }}>
            <div>
              <label className="input-label">MRN (mã bệnh án)</label>
              <input 
                className="input-modern"
                value={patient.mrn}
                onChange={e=>setPatient(p=>({...p, mrn:e.target.value}))}
              />
            </div>
            <div>
              <label className="input-label">Họ tên</label>
              <input 
                className="input-modern"
                value={patient.name}
                onChange={e=>setPatient(p=>({...p, name:e.target.value}))}
              />
            </div>
            <div>
              <label className="input-label">Giới tính</label>
              <select 
                className="input-modern"
                value={patient.sex}
                onChange={e=>setPatient(p=>({...p, sex:e.target.value}))}
              >
                <option value="M">Nam</option>
                <option value="F">Nữ</option>
                <option value="O">Khác/Không rõ</option>
              </select>
            </div>
            <div>
              <label className="input-label">Ngày sinh</label>
              <input 
                type="date" 
                className="input-modern"
                value={patient.dob}
                onChange={e=>setPatient(p=>({...p, dob:e.target.value}))}
              />
            </div>
          </div>

          <div style={{ marginBottom: 'var(--spacing-lg)' }}>
            <label className="input-label">Ghi chú Encounter</label>
            <textarea 
              className="input-modern" 
              rows="2"
              value={note}
              onChange={e=>setNote(e.target.value)} 
            />
          </div>

          <div style={{ marginBottom: 'var(--spacing-lg)' }}>
            <label className="input-label">Tệp hồ sơ (PDF/JPG/PNG) — có thể chọn nhiều</label>
            <input 
              type="file" 
              className="input-modern"
              accept=".pdf,.jpg,.jpeg,.png,.bmp,.tif,.tiff,.webp"
              multiple 
              onChange={handleFile}
            />
          </div>

          <div className="flex gap-sm">
            <button className="btn-modern btn-modern-primary" disabled={loading}>
              {loading ? (
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span className="spinner-modern" style={{ width: '1rem', height: '1rem' }}></span>
                  <span>Đang xử lý…</span>
                </span>
              ) : (
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span>📤</span>
                  <span>Tải lên & OCR</span>
                </span>
              )}
            </button>
            {uploadRes?.encounter?.id && (
              <button 
                type="button" 
                className="btn-modern btn-modern-outline" 
                onClick={doParse} 
                disabled={loading}
              >
                {loading ? '...' : (
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span>🔍</span>
                    <span>Parse từ OCR</span>
                  </span>
                )}
              </button>
            )}
          </div>
        </div>
      </form>

      {uploadRes && (
        <>
          <div className="alert-modern alert-modern-success mb-xl slide-up" style={{ animationDelay: '0.1s' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span style={{ fontSize: '1.25rem' }}>✅</span>
              <span>
                Đã tạo Encounter cho bệnh nhân <strong>{uploadRes.patient?.name || '(không tên)'}</strong>
              </span>
            </div>
          </div>

          {uploadRes.documents?.map((d, idx) => (
            <div key={idx} className="modern-card mb-lg slide-up" style={{ animationDelay: `${0.2 + idx * 0.1}s` }}>
              <div className="modern-card-header">
                <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span>📄</span>
                  <span>{d.filename}</span>
                </h5>
              </div>
              <div className="modern-card-body">
                <div style={{ 
                  fontSize: '0.875rem', 
                  color: 'var(--gray-600)', 
                  marginBottom: 'var(--spacing-sm)' 
                }}>
                  {d.mimeType}
                </div>
                <pre style={{
                  whiteSpace: 'pre-wrap',
                  background: 'var(--gray-50)',
                  padding: 'var(--spacing-md)',
                  borderRadius: 'var(--radius-md)',
                  fontSize: '0.875rem',
                  maxHeight: '300px',
                  overflow: 'auto',
                  margin: 0
                }}>
                  {d.ocrPreview || '(không trích xuất được văn bản)'}
                </pre>
              </div>
            </div>
          ))}
        </>
      )}

      {warnings?.length > 0 && (
        <div className="alert-modern alert-modern-warning mb-xl">
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.375rem' }}>
            {warnings.map((w, i) => (
              <div key={i} style={{ display: 'flex', alignItems: 'start', gap: '0.5rem' }}>
                <span>⚠️</span>
                <span>{w}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {Object.keys(parsedFields || {}).length > 0 && (
        <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.3s' }}>
          <div className="modern-card-header">
            <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span>✏️</span>
              <span>Trường đã chuẩn hoá (có thể chỉnh trước khi chẩn đoán)</span>
            </h5>
          </div>
          <div className="modern-card-body">
            <div className="table-modern-wrapper">
              <table className="table-modern">
                <thead>
                  <tr>
                    <th>Field</th>
                    <th>Giá trị</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(parsedFields).map(([k, v]) => (
                    <tr key={k}>
                      <td style={{ fontWeight: 600 }}>{k}</td>
                      <td style={{ maxWidth: '300px' }}>
                        <input 
                          type="number" 
                          className="input-modern"
                          value={v}
                          onChange={e => changeField(k, e.target.value)} 
                          placeholder={k === 'Age' ? 'Nhập tuổi nếu OCR không bắt được' : undefined}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ marginTop: 'var(--spacing-lg)' }}>
              <button className="btn-modern btn-modern-success" onClick={doDiagnose} disabled={loading}>
                {loading ? (
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span className="spinner-modern" style={{ width: '1rem', height: '1rem' }}></span>
                    <span>Đang chẩn đoán…</span>
                  </span>
                ) : (
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span>🩺</span>
                    <span>Chẩn đoán từ hồ sơ</span>
                  </span>
                )}
              </button>
            </div>
          </div>
        </div>
      )}

      {diagnoseRes?.probabilities && (
        <div className="slide-up" style={{ animationDelay: '0.4s' }}>
          <div className="alert-modern alert-modern-success mb-xl">
            <div>
              <h4 style={{ 
                margin: 0, 
                marginBottom: 'var(--spacing-sm)',
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem'
              }}>
                <span>✅</span>
                <span>Kết quả chẩn đoán</span>
              </h4>
              {diagnoseRes.patient && (
                <div>
                  <strong>Bệnh nhân:</strong> {diagnoseRes.patient.name}
                </div>
              )}
            </div>
          </div>
          
          <div className="modern-card">
            <div className="modern-card-header">
              <h5 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <span>📊</span>
                <span>Xác suất mắc bệnh</span>
              </h5>
            </div>
            <div className="modern-card-body">
              <div className="table-modern-wrapper">
                <table className="table-modern">
                  <thead>
                    <tr>
                      <th>Bệnh</th>
                      <th>Xác suất (%)</th>
                      <th>Mức độ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(diagnoseRes.probabilities).map(([disease, prob]) => {
                      const probability = typeof prob === 'number' ? prob : prob?.probability;
                      if (probability === null || probability === undefined) return null;
                      
                      let riskLevel = 'Thấp';
                      let badgeClass = 'badge-modern-success';
                      if (probability > 70) {
                        riskLevel = 'Cao';
                        badgeClass = 'badge-modern-danger';
                      } else if (probability > 40) {
                        riskLevel = 'Trung bình';
                        badgeClass = 'badge-modern-warning';
                      }
                      
                      return (
                        <tr key={disease}>
                          <td style={{ textTransform: 'capitalize', fontWeight: 600 }}>{disease}</td>
                          <td>
                            <span style={{ 
                              fontWeight: 700,
                              color: probability > 70 ? 'var(--danger-700)' : 
                                     probability > 40 ? 'var(--warning-700)' : 
                                     'var(--success-700)'
                            }}>
                              {probability.toFixed(2)}%
                            </span>
                          </td>
                          <td>
                            <span className={`badge-modern ${badgeClass}`}>
                              {riskLevel}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              
              {diagnoseRes.explanations && Object.keys(diagnoseRes.explanations).length > 0 && (
                <div style={{ marginTop: 'var(--spacing-xl)' }}>
                  <h6 style={{ 
                    marginBottom: 'var(--spacing-md)',
                    fontWeight: 600
                  }}>
                    Chi tiết bổ sung:
                  </h6>
                  {Object.entries(diagnoseRes.explanations).map(([disease, details]) => (
                    <div key={disease} className="alert-modern alert-modern-info" style={{ marginBottom: 'var(--spacing-md)' }}>
                      <strong style={{ textTransform: 'capitalize', display: 'block', marginBottom: 'var(--spacing-sm)' }}>
                        {disease}:
                      </strong>
                      <pre style={{
                        margin: 0,
                        background: 'rgba(255, 255, 255, 0.5)',
                        padding: 'var(--spacing-sm)',
                        borderRadius: 'var(--radius-sm)',
                        fontSize: '0.875rem',
                        overflow: 'auto'
                      }}>
                        {JSON.stringify(details, null, 2)}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
