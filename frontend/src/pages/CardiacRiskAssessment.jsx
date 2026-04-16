import React, { useState } from 'react';
import axios from 'axios';
import RiskScoreDisplay from '../components/RiskScoreDisplay';
import ExplainabilityDisplay from '../components/ExplainabilityDisplay';
import './CardiacRiskAssessment.css';

const CardiacRiskAssessment = () => {
  const [ecgFile, setEcgFile] = useState(null);
  const [clinicalData, setClinicalData] = useState({
    age: '',
    sex: '',
    cp: '',
    trestbps: '',
    chol: '',
    fbs: '',
    restecg: '',
    thalach: '',
    exang: '',
    oldpeak: '',
    slope: '',
    ca: '',
    thal: ''
  });
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [importSuccess, setImportSuccess] = useState(null);

  const handleEcgSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setEcgFile(file);
    }
  };

  const handleClinicalChange = (field, value) => {
    setClinicalData(prev => ({
      ...prev,
      [field]: value
    }));
  };

  const handleImportPatientRecord = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    // Clear previous messages
    setError(null);
    setImportSuccess(null);

    try {
      const text = await file.text();
      const lines = text.trim().split('\n');
      
      if (lines.length < 2) {
        setError('File CSV không hợp lệ (cần ít nhất 2 dòng: header + data)');
        return;
      }

      // Check if this is the new format (with CLINICAL_DATA and ECG_SIGNAL markers)
      const isNewFormat = lines[0].startsWith('CLINICAL_DATA');
      
      if (isNewFormat) {
        // New format: CLINICAL_DATA + ECG_SIGNAL in same file
        // Line 0: CLINICAL_DATA,age,sex,cp,...
        // Line 1: CLINICAL_DATA,63,1,3,...
        // Line 2: ECG_SIGNAL,Lead_I,Lead_II,...
        // Line 3+: ECG_SIGNAL,0.123,0.456,...
        
        // Parse clinical data (line 1)
        const clinicalHeaders = lines[0].split(',').map(h => h.trim());
        const clinicalValues = lines[1].split(',').map(v => v.trim());
        
        const patientData = {};
        clinicalHeaders.forEach((header, index) => {
          if (header !== 'CLINICAL_DATA') {
            patientData[header] = clinicalValues[index];
          }
        });
        
        // Map CSV fields to clinical data
        const importedClinicalData = {
          age: patientData.age || '',
          sex: patientData.sex || '',
          cp: patientData.cp || '',
          trestbps: patientData.trestbps || '',
          chol: patientData.chol || '',
          fbs: patientData.fbs || '',
          restecg: patientData.restecg || '',
          thalach: patientData.thalach || '',
          exang: patientData.exang || '',
          oldpeak: patientData.oldpeak || '',
          slope: patientData.slope || '',
          ca: patientData.ca || '',
          thal: patientData.thal || ''
        };
        
        setClinicalData(importedClinicalData);
        
        // Parse ECG data (line 3+)
        const ecgDataLines = lines.filter(line => line.startsWith('ECG_SIGNAL,') && !line.includes('Lead_I'));
        
        if (ecgDataLines.length > 0) {
          // Extract ECG signal values (remove ECG_SIGNAL prefix)
          const ecgSignalText = ecgDataLines.map(line => {
            const parts = line.split(',');
            return parts.slice(1).join(','); // Remove first column (ECG_SIGNAL marker)
          }).join('\n');
          
          // Create a Blob from ECG data and convert to File
          const ecgBlob = new Blob([ecgSignalText], { type: 'text/csv' });
          const ecgFile = new File([ecgBlob], 'imported_ecg.csv', { type: 'text/csv' });
          
          setEcgFile(ecgFile);
          setImportSuccess(`✅ Đã import dữ liệu lâm sàng và ECG thành công! (${ecgDataLines.length} samples)`);
        } else {
          setImportSuccess('✅ Đã import dữ liệu lâm sàng thành công!');
        }
        
      } else {
        // Old format: clinical data only
        const headers = lines[0].split(',').map(h => h.trim());
        const values = lines[1].split(',').map(v => v.trim());
        
        const patientData = {};
        headers.forEach((header, index) => {
          patientData[header] = values[index];
        });

        const importedClinicalData = {
          age: patientData.age || '',
          sex: patientData.sex || '',
          cp: patientData.cp || '',
          trestbps: patientData.trestbps || '',
          chol: patientData.chol || '',
          fbs: patientData.fbs || '',
          restecg: patientData.restecg || '',
          thalach: patientData.thalach || '',
          exang: patientData.exang || '',
          oldpeak: patientData.oldpeak || '',
          slope: patientData.slope || '',
          ca: patientData.ca || '',
          thal: patientData.thal || ''
        };

        setClinicalData(importedClinicalData);

        if (patientData.ecg_file_path && patientData.ecg_file_path !== '') {
          setImportSuccess(`✅ Đã import dữ liệu lâm sàng thành công! ⚠️ Vui lòng upload file ECG riêng.`);
        } else {
          setImportSuccess('✅ Đã import dữ liệu lâm sàng thành công!');
        }
      }

    } catch (err) {
      console.error('Error importing patient record:', err);
      setError('Lỗi khi đọc file CSV. Vui lòng kiểm tra định dạng file.');
    }

    // Reset file input
    e.target.value = '';
  };

  const handleSubmit = async () => {
    // ========== TASK 3.7: Client-side validation ==========
    // Validate at least one modality
    const hasEcg = ecgFile !== null;
    const hasClinical = Object.values(clinicalData).some(v => v !== '');

    if (!hasEcg && !hasClinical) {
      setError('Vui lòng cung cấp ít nhất một loại dữ liệu (ECG hoặc dữ liệu lâm sàng)');
      return;
    }

    // If only ECG is provided, check for basic info (age, sex)
    if (hasEcg && !hasClinical) {
      // ECG only mode - no validation needed
      // Will use default values in backend
    }

    // Validate clinical data if provided (full clinical data)
    if (hasClinical) {
      // Check if user wants full clinical prediction (all fields filled)
      const requiredFields = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope'];
      const filledFields = requiredFields.filter(field => clinicalData[field] && clinicalData[field] !== '');
      
      // If user started filling clinical data, require all fields
      if (filledFields.length > 0 && filledFields.length < requiredFields.length) {
        const missingFields = requiredFields.filter(field => !clinicalData[field] || clinicalData[field] === '');
        setError(`Vui lòng điền đầy đủ các trường bắt buộc: ${missingFields.join(', ')}`);
        return;
      }
      
      // Validate field ranges (only if fields are filled)
      if (clinicalData.age) {
        const age = parseInt(clinicalData.age);
        if (age < 30 || age > 100) {
          setError('Tuổi phải trong khoảng 30-100');
          return;
        }
      }
      
      if (clinicalData.trestbps) {
        const trestbps = parseInt(clinicalData.trestbps);
        if (trestbps < 90 || trestbps > 200) {
          setError('Huyết áp tâm thu phải trong khoảng 90-200 mmHg');
          return;
        }
      }
      
      if (clinicalData.chol) {
        const chol = parseInt(clinicalData.chol);
        if (chol < 100 || chol > 600) {
          setError('Cholesterol phải trong khoảng 100-600 mg/dl');
          return;
        }
      }
      
      if (clinicalData.thalach) {
        const thalach = parseInt(clinicalData.thalach);
        if (thalach < 60 || thalach > 220) {
          setError('Nhịp tim tối đa phải trong khoảng 60-220 bpm');
          return;
        }
      }
      
      if (clinicalData.oldpeak) {
        const oldpeak = parseFloat(clinicalData.oldpeak);
        if (oldpeak < 0 || oldpeak > 6) {
          setError('ST depression phải trong khoảng 0.0-6.0');
          return;
        }
      }
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    
    if (ecgFile) {
      formData.append('ecg_signal', ecgFile);
    }
    
    if (hasClinical) {
      formData.append('clinical_data', JSON.stringify(clinicalData));
    } else if (hasEcg) {
      // ECG only mode - provide minimal default clinical data
      const defaultClinicalData = {
        age: 50,  // Default age
        sex: 1,   // Default sex (male)
        cp: 0,
        trestbps: 120,
        chol: 200,
        fbs: 0,
        restecg: 0,
        thalach: 150,
        exang: 0,
        oldpeak: 0,
        slope: 1,
        ca: 0,
        thal: 0
      };
      formData.append('clinical_data', JSON.stringify(defaultClinicalData));
    }

    try {
      const response = await axios.post('http://localhost:5000/api/cardiac-risk/predict', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      console.log('Cardiac risk prediction result:', response.data);
      // Backend returns {success: true, data: {...}}
      // Extract the actual data from response.data.data
      const resultData = response.data.data || response.data;
      setResults(resultData);
    } catch (err) {
      console.error('Error predicting cardiac risk:', err);
      
      // Handle validation errors from backend
      if (err.response?.data?.error) {
        const errorData = err.response.data.error;
        setError(errorData.message || errorData.details || 'Lỗi khi dự đoán rủi ro tim mạch');
      } else {
        setError(err.response?.data?.error || 'Lỗi khi dự đoán rủi ro tim mạch');
      }
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setEcgFile(null);
    setClinicalData({
      age: '',
      sex: '',
      cp: '',
      trestbps: '',
      chol: '',
      fbs: '',
      restecg: '',
      thalach: '',
      exang: '',
      oldpeak: '',
      slope: '',
      ca: '',
      thal: ''
    });
    setResults(null);
    setError(null);
    setImportSuccess(null);
  };

  return (
    <div className="cardiac-risk-container">
      <div className="cardiac-risk-header">
        <h1>❤️ Đánh Giá Rủi Ro Tim Mạch</h1>
        <p>Hệ thống AI tích hợp dữ liệu lâm sàng và tín hiệu ECG để dự đoán rủi ro bệnh tim mạch</p>
      </div>

      <div className="cardiac-risk-content">
        {/* Input Section */}
        <div className="input-section">
          {/* ECG Upload */}
          <div className="input-card">
            <h3>📊 Tín Hiệu ECG (Tùy chọn)</h3>
            <div className="file-input-wrapper">
              <input
                type="file"
                id="ecg-file"
                accept=".csv"
                onChange={handleEcgSelect}
                style={{ display: 'none' }}
              />
              <label htmlFor="ecg-file" className="file-input-label">
                {ecgFile ? ecgFile.name : 'Chọn file ECG (CSV, 12 leads)'}
              </label>
            </div>
            {ecgFile && (
              <div className="file-info">
                ✅ File đã chọn: {ecgFile.name}
              </div>
            )}
          </div>

          {/* Clinical Data Form */}
          <div className="input-card clinical-data-card">
            <div className="clinical-data-header">
              <h3>🩺 Dữ Liệu Lâm Sàng (Tùy chọn)</h3>
              <div className="import-button-wrapper">
                <input
                  type="file"
                  id="import-patient-record"
                  accept=".csv"
                  onChange={handleImportPatientRecord}
                  style={{ display: 'none' }}
                />
                <label htmlFor="import-patient-record" className="btn-import">
                  📋 Import Hồ sơ
                </label>
              </div>
            </div>
            <div className="clinical-form">
              <div className="form-row">
                <div className="form-group">
                  <label>Tuổi</label>
                  <input
                    type="number"
                    value={clinicalData.age}
                    onChange={(e) => handleClinicalChange('age', e.target.value)}
                    placeholder="30-100"
                  />
                </div>
                <div className="form-group">
                  <label>Giới tính</label>
                  <select
                    value={clinicalData.sex}
                    onChange={(e) => handleClinicalChange('sex', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Nữ</option>
                    <option value="1">Nam</option>
                  </select>
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Loại đau ngực (cp)</label>
                  <select
                    value={clinicalData.cp}
                    onChange={(e) => handleClinicalChange('cp', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Typical angina</option>
                    <option value="1">Atypical angina</option>
                    <option value="2">Non-anginal pain</option>
                    <option value="3">Asymptomatic</option>
                  </select>
                </div>
                <div className="form-group">
                  <label>Huyết áp tâm thu (mmHg)</label>
                  <input
                    type="number"
                    value={clinicalData.trestbps}
                    onChange={(e) => handleClinicalChange('trestbps', e.target.value)}
                    placeholder="90-200"
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Cholesterol (mg/dl)</label>
                  <input
                    type="number"
                    value={clinicalData.chol}
                    onChange={(e) => handleClinicalChange('chol', e.target.value)}
                    placeholder="100-600"
                  />
                </div>
                <div className="form-group">
                  <label>Đường huyết lúc đói > 120 mg/dl</label>
                  <select
                    value={clinicalData.fbs}
                    onChange={(e) => handleClinicalChange('fbs', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Không</option>
                    <option value="1">Có</option>
                  </select>
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Kết quả ECG nghỉ (restecg)</label>
                  <select
                    value={clinicalData.restecg}
                    onChange={(e) => handleClinicalChange('restecg', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Normal</option>
                    <option value="1">ST-T abnormality</option>
                    <option value="2">LV hypertrophy</option>
                  </select>
                </div>
                <div className="form-group">
                  <label>Nhịp tim tối đa (bpm)</label>
                  <input
                    type="number"
                    value={clinicalData.thalach}
                    onChange={(e) => handleClinicalChange('thalach', e.target.value)}
                    placeholder="60-220"
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Đau ngực khi vận động</label>
                  <select
                    value={clinicalData.exang}
                    onChange={(e) => handleClinicalChange('exang', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Không</option>
                    <option value="1">Có</option>
                  </select>
                </div>
                <div className="form-group">
                  <label>ST depression (oldpeak)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={clinicalData.oldpeak}
                    onChange={(e) => handleClinicalChange('oldpeak', e.target.value)}
                    placeholder="0.0-6.0"
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Slope of ST segment</label>
                  <select
                    value={clinicalData.slope}
                    onChange={(e) => handleClinicalChange('slope', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Upsloping</option>
                    <option value="1">Flat</option>
                    <option value="2">Downsloping</option>
                  </select>
                </div>
                <div className="form-group">
                  <label>Số mạch máu chính (ca)</label>
                  <select
                    value={clinicalData.ca}
                    onChange={(e) => handleClinicalChange('ca', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">0</option>
                    <option value="1">1</option>
                    <option value="2">2</option>
                    <option value="3">3</option>
                  </select>
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label>Thalassemia (thal)</label>
                  <select
                    value={clinicalData.thal}
                    onChange={(e) => handleClinicalChange('thal', e.target.value)}
                  >
                    <option value="">Chọn</option>
                    <option value="0">Normal</option>
                    <option value="1">Fixed defect</option>
                    <option value="2">Reversible defect</option>
                  </select>
                </div>
              </div>
            </div>
          </div>

          {/* Action Buttons */}
          <div className="action-buttons">
            <button
              onClick={handleSubmit}
              disabled={loading}
              className="btn-predict"
            >
              {loading ? '⏳ Đang phân tích...' : '🔍 Dự Đoán Rủi Ro'}
            </button>
            <button
              onClick={handleClear}
              disabled={loading}
              className="btn-clear"
            >
              🗑️ Xóa
            </button>
          </div>

          {error && (
            <div className="error-message">
              ❌ {error}
            </div>
          )}

          {importSuccess && (
            <div className="success-message">
              {importSuccess}
            </div>
          )}
        </div>

        {/* Results Section */}
        {results && (
          <div className="results-section">
            <RiskScoreDisplay results={results} />
            <ExplainabilityDisplay results={results} />
          </div>
        )}
      </div>
    </div>
  );
};

export default CardiacRiskAssessment;
