// src/pages/Dashboard.js
import React, { useState, useContext } from 'react';
import api from '../services/api';
import UserContext from '../UserContext';
import { Bar } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend
} from 'chart.js';

import '../styles/Dashboard.css'; // Import stylesheet mới
import '../styles/Professional.css'; // Professional theme

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

// Form nhập nhanh, không trùng trường
const allEssential = [
  'Glucose',          // Tiểu đường
  'BMI',
  'Age',
  'Gender',
  'Cholesterol',      // Tim mạch
  'RestingBP',        // CKD
  'total_bilirubin',  // Gan
  'albumin',          // Gan & CKD
  'xray_image',       // Phổi (ảnh)
  // CKD
  'sg',
  'sc',
  'htn',
  // Hypertension
  'Salt_Intake',
  'Stress_Score',
  // 🔹 Thêm các chỉ số chính cho Anemia
  'RBC',
  'HGB',
  'HCT',
  'MCV',
  'MCH',
  'MCHC',
  'PLT'
];

// Trường bổ sung cho từng bệnh (refine)
const fullFields = {
  diabetes: [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
  ],
  heart: [
    'Age', 'Gender', 'ChestPainType', 'RestingBP', 'Cholesterol',
    'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina',
    'Oldpeak', 'ST_Slope'
  ],
  liver: [
    'Age', 'Gender', 'total_bilirubin', 'direct_bilirubin',
    'alkaline_phosphotase', 'alamine_aminotransferase',
    'aspartate_aminotransferase', 'total_proteins', 'albumin',
    'albumin_and_globulin_ratio'
  ],
  lung: ['xray_image'],
  ckd: [
    'age', 'RestingBP', 'sg', 'albumin', 'sc', 'pc', 'pcc', 'ba', 'bgr',
    'bu', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc', 'htn',
    'cad', 'appet', 'pe', 'ane', 'rbc'
  ],
  hypertension: [
    'Age', 'Gender', 'BMI', 'RestingBP', 'Cholesterol', 'Salt_Intake', 'Stress_Score',
    'Sleep_Duration', 'Family_History', 'Exercise_Level', 'Smoking_Status',
    'BP_History', 'Medication'
  ],
  stroke: [
    'Age', 'Gender', 'BMI', 'Glucose', 'htn',
    'smoking_status','work_type','Residence_type','ever_married','heart_disease'
  ],
  anemia: [ // 🔹 Các chỉ số CBC cho Anemia
    'WBC','RBC','HGB','HCT','MCV','MCH','MCHC','PLT','PDW','PCT','LYMp','NEUTp','LYMn','NEUTn'
  ]
};

const diseaseLabels = {
  diabetes: 'Tiểu đường',
  heart: 'Tim mạch',
  liver: 'Bệnh gan',
  lung: 'Phổi (X-ray)',
  ckd: 'Suy thận (CKD)',
  hypertension: 'Huyết áp cao',
  stroke: 'Đột quỵ',
  anemia: 'Thiếu máu',
  depression: 'Trầm cảm',
  anxiety: 'Rối loạn lo âu',
  bipolar: 'Rối loạn lưỡng cực',
  adhd: 'Tăng động giảm chú ý (ADHD)'
};

// PHQ-9 Questions for Depression (9 questions)
const phq9Questions = [
  'Ít quan tâm hoặc hứng thú với các hoạt động?',
  'Cảm thấy chán nản, trầm cảm hoặc tuyệt vọng?',
  'Khó ngủ, ngủ không sâu giấc hoặc ngủ quá nhiều?',
  'Cảm thấy mệt mỏi hoặc thiếu năng lượng?',
  'Ăn không ngon hoặc ăn quá nhiều?',
  'Cảm thấy tệ về bản thân - hoặc cảm thấy mình là kẻ thất bại?',
  'Khó tập trung vào việc đọc sách, xem TV hoặc làm việc?',
  'Di chuyển hoặc nói chuyện chậm chạp, hoặc ngược lại - bồn chồn?',
  'Nghĩ rằng tốt hơn nên chết hoặc tự làm hại bản thân?'
];

// GAD-7 Questions for Anxiety (7 questions)
const gad7Questions = [
  'Cảm thấy lo lắng, bồn chồn hoặc căng thẳng?',
  'Không thể ngừng lo lắng hoặc kiểm soát sự lo lắng?',
  'Lo lắng quá nhiều về những việc khác nhau?',
  'Khó thư giãn?',
  'Bồn chồn đến mức khó có thể ngồi yên?',
  'Dễ bực mình hoặc cáu kỉnh?',
  'Cảm thấy sợ hãi như thể điều gì đó tồi tệ sẽ xảy ra?'
];

// Response options for PHQ-9 and GAD-7 (0-3 scale)
const mentalHealthOptions = [
  { label: 'Không', value: '0' },
  { label: 'Vài ngày', value: '1' },
  { label: 'Hơn nửa số ngày', value: '2' },
  { label: 'Gần như mỗi ngày', value: '3' }
];

// MDQ Questions for Bipolar (13 yes/no questions)
const mdqQuestions = [
  'Bạn đã bao giờ cảm thấy quá phấn khích hoặc hưng phấn đến mức người khác nghĩ bạn không bình thường?',
  'Bạn đã bao giờ quá cáu kỉnh đến mức la hét người khác hoặc gây gổ?',
  'Bạn đã bao giờ cảm thấy tự tin hơn bình thường rất nhiều?',
  'Bạn đã bao giờ ngủ ít hơn bình thường nhưng vẫn không cảm thấy mệt?',
  'Bạn đã bao giờ nói nhiều hơn hoặc nhanh hơn bình thường?',
  'Bạn đã bao giờ có quá nhiều ý tưởng trong đầu cùng lúc?',
  'Bạn đã bao giờ dễ bị phân tâm đến mức khó tập trung?',
  'Bạn đã bao giờ có nhiều năng lượng hơn bình thường rất nhiều?',
  'Bạn đã bao giờ hoạt động xã hội nhiều hơn bình thường?',
  'Bạn đã bao giờ quan tâm đến tình dục nhiều hơn bình thường?',
  'Bạn đã bao giờ làm những điều bốc đồng hoặc liều lĩnh?',
  'Bạn đã bao giờ tiêu tiền quá mức gây ra vấn đề?',
  'Bạn đã bao giờ tham gia vào các hoạt động có thể gây ra hậu quả xấu?'
];

// ASRS Questions for ADHD (18 questions, 0-4 scale)
const asrsQuestions = [
  'Khó hoàn thành chi tiết cuối cùng của một dự án sau khi làm xong phần khó?',
  'Khó sắp xếp công việc khi phải làm việc đòi hỏi tổ chức?',
  'Khó nhớ các cuộc hẹn hoặc nghĩa vụ?',
  'Trì hoãn bắt đầu công việc đòi hỏi nhiều suy nghĩ?',
  'Bồn chồn, ngọ nguậy khi phải ngồi yên lâu?',
  'Cảm thấy quá năng động như thể có động cơ bên trong?',
  'Mắc lỗi do bất cẩn khi làm việc nhàm chán?',
  'Khó tập trung khi làm việc lặp đi lặp lại?',
  'Khó tập trung khi nói chuyện trực tiếp?',
  'Đặt nhầm chỗ đồ vật cần thiết ở nhà hoặc nơi làm việc?',
  'Dễ bị phân tâm bởi hoạt động xung quanh?',
  'Rời khỏi chỗ ngồi trong cuộc họp khi phải ngồi yên?',
  'Cảm thấy bồn chồn hoặc căng thẳng?',
  'Khó thư giãn khi có thời gian rảnh?',
  'Nói quá nhiều trong các tình huống xã hội?',
  'Kết thúc câu của người khác trước khi họ nói xong?',
  'Khó đợi đến lượt trong tình huống xếp hàng?',
  'Ngắt lời hoặc xen ngang người khác?'
];

// ASRS response options (0-4 scale)
const asrsOptions = [
  { label: 'Không bao giờ', value: '0' },
  { label: 'Hiếm khi', value: '1' },
  { label: 'Thỉnh thoảng', value: '2' },
  { label: 'Thường xuyên', value: '3' },
  { label: 'Rất thường xuyên', value: '4' }
];

const optionsMap = {
  Gender: [ { label: 'Nam', value: '1' }, { label: 'Nữ', value: '0' } ],
  ChestPainType: [ { label: 'Typical Angina', value: 'TA' }, { label: 'Atypical Angina', value: 'ATA' }, { label: 'Non-anginal Pain', value: 'NAP' }, { label: 'Asymptomatic', value: 'ASY' } ],
  RestingECG: [ { label: 'Normal', value: 'Normal' }, { label: 'ST-T Wave Abnormality', value: 'ST' }, { label: 'Left Ventricular Hypertrophy', value: 'LVH' } ],
  ExerciseAngina: [ { label: 'Có', value: 'Y' }, { label: 'Không', value: 'N' } ],
  ST_Slope: [ { label: 'Up', value: 'Up' }, { label: 'Flat', value: 'Flat' }, { label: 'Down', value: 'Down' } ],
  FastingBS: [ { label: '0 (Bình thường)', value: '0' }, { label: '1 (Cao)', value: '1' } ],
  htn: [ { label: 'Không', value: '0' }, { label: 'Có', value: '1' } ],
  pc: [ { label: 'Bình thường', value: 'normal' }, { label: 'Bất thường', value: 'abnormal' } ],
  pcc: [ { label: 'Không hiện diện', value: 'notpresent' }, { label: 'Hiện diện', value: 'present' } ],
  ba: [ { label: 'Không hiện diện', value: 'notpresent' }, { label: 'Hiện diện', value: 'present' } ],
  appet: [ { label: 'Bình thường', value: 'good' }, { label: 'Kém', value: 'poor' } ],
  pe: [ { label: 'Không', value: 'no' }, { label: 'Có', value: 'yes' } ],
  ane: [ { label: 'Không', value: 'no' }, { label: 'Có', value: 'yes' } ],
  rbc: [ { label: 'Bình thường', value: 'normal' }, { label: 'Bất thường', value: 'abnormal' } ],
  Family_History: [ { label: 'Có', value: 'Yes' }, { label: 'Không', value: 'No' } ],
  Exercise_Level: [ { label: 'Thấp', value: 'Low' }, { label: 'Vừa', value: 'Moderate' }, { label: 'Cao', value: 'High' } ],
  Smoking_Status: [ { label: 'Hút thuốc', value: 'Smoker' }, { label: 'Không', value: 'Non-Smoker' } ],
  BP_History: [ { label: 'Bình thường', value: 'Normal' }, { label: 'Tiền tăng huyết áp', value: 'Prehypertension' }, { label: 'Tăng huyết áp', value: 'Hypertension' } ],
  Medication: [ { label: 'Không dùng', value: 'None' }, { label: 'ACE Inhibitor', value: 'ACE Inhibitor' }, { label: 'Beta Blocker', value: 'Beta Blocker' }, { label: 'Diuretic', value: 'Diuretic' }, { label: 'Khác', value: 'Other' } ],
  smoking_status: [ { label: 'Trước đây đã hút', value: 'formerly smoked' }, { label: 'Chưa từng hút', value: 'never smoked' }, { label: 'Đang hút', value: 'smokes' }, { label: 'Không rõ', value: 'Unknown' } ],
  work_type: [ { label: 'Tư nhân', value: 'Private' }, { label: 'Tự làm', value: 'Self-employed' }, { label: 'Cơ quan nhà nước', value: 'Govt_job' }, { label: 'Trẻ em', value: 'children' }, { label: 'Chưa từng làm', value: 'Never_worked' } ],
  Residence_type: [ { label: 'Thành thị', value: 'Urban' }, { label: 'Nông thôn', value: 'Rural' } ],
  ever_married: [ { label: 'Đã kết hôn', value: 'Yes' }, { label: 'Chưa kết hôn', value: 'No' } ],
  heart_disease: [ { label: '0 - Không', value: '0' }, { label: '1 - Có', value: '1' } ]
};

// 🔹 Các phần code phía dưới (handleChange, handleSubmit, chartData, render form, refine modal, ...)
// giữ nguyên như file gốc của bạn, chỉ bổ sung thêm bệnh "anemia" đã khai báo ở trên.


export default function Dashboard() {
  const { user } = useContext(UserContext);
  const threshold = 50;
  const [form, setForm] = useState({});
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});
  const [expandDisease, setExpandDisease] = useState(null);
  const [extraInputs, setExtraInputs] = useState({});
  const [preview, setPreview] = useState(null);
  const [refineResult, setRefineResult] = useState(null);
  const [refinedDisease, setRefinedDisease] = useState(null);
  
  // Mental health state
  const [showMentalHealth, setShowMentalHealth] = useState(false);
  const [phq9Responses, setPhq9Responses] = useState(Array(9).fill(null));
  const [gad7Responses, setGad7Responses] = useState(Array(7).fill(null));
  const [mdqResponses, setMdqResponses] = useState(Array(13).fill(null));
  const [mdqSameTime, setMdqSameTime] = useState(null);
  const [mdqProblems, setMdqProblems] = useState(null);
  const [asrsResponses, setAsrsResponses] = useState(Array(18).fill(null));

  // Comprehensive field validation
  const validateField = (name, value) => {
    const errors = {};
    
    if (!value || value === '') {
      return errors; // Skip validation for empty fields
    }
    
    const numValue = parseFloat(value);
    
    // Age validation
    if (name === 'Age') {
      if (isNaN(numValue) || numValue < 0 || numValue > 150) {
        errors[name] = 'Tuổi phải từ 0-150';
      }
    }
    
    // BMI validation
    if (name === 'BMI') {
      if (isNaN(numValue) || numValue < 10 || numValue > 60) {
        errors[name] = 'BMI phải từ 10-60';
      }
    }
    
    // Blood pressure validation
    if (name === 'RestingBP' || name === 'BloodPressure') {
      if (isNaN(numValue) || numValue < 60 || numValue > 250) {
        errors[name] = 'Huyết áp phải từ 60-250 mmHg';
      }
    }
    
    // Glucose validation
    if (name === 'Glucose') {
      if (isNaN(numValue) || numValue < 50 || numValue > 500) {
        errors[name] = 'Glucose phải từ 50-500 mg/dL';
      }
    }
    
    // Cholesterol validation
    if (name === 'Cholesterol') {
      if (isNaN(numValue) || numValue < 100 || numValue > 400) {
        errors[name] = 'Cholesterol phải từ 100-400 mg/dL';
      }
    }
    
    // General numeric validation for other fields
    if (!['Gender', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 
          'FastingBS', 'htn', 'pc', 'pcc', 'ba', 'appet', 'pe', 'ane', 'rbc',
          'Family_History', 'Exercise_Level', 'Smoking_Status', 'BP_History', 
          'Medication', 'smoking_status', 'work_type', 'Residence_type', 
          'ever_married', 'heart_disease'].includes(name)) {
      if (isNaN(numValue)) {
        errors[name] = `${name} phải là số hợp lệ`;
      } else if (numValue < 0) {
        errors[name] = `${name} không được âm`;
      }
    }
    
    return errors;
  };
  
  // Comprehensive form validation before submission
  const validateForm = (formData, showMentalHealth) => {
    const errors = {};
    
    // Check if user filled any physical health data
    const physicalFields = Object.keys(formData).filter(k => k !== 'xray_image' && formData[k] !== '');
    const hasPhysicalData = physicalFields.length > 0;
    
    if (hasPhysicalData) {
      // Required fields for physical health
      const requiredFields = ['Age', 'Gender', 'BMI', 'Glucose'];
      requiredFields.forEach(field => {
        if (!formData[field] || formData[field] === '') {
          errors[field] = `${field} là trường bắt buộc`;
        }
      });
      
      // Validate each filled field
      Object.entries(formData).forEach(([key, value]) => {
        if (key !== 'xray_image' && value !== '') {
          const fieldErrors = validateField(key, value);
          Object.assign(errors, fieldErrors);
        }
      });
    }
    
    // Mental health validation
    if (showMentalHealth) {
      // PHQ-9 validation
      if (phq9Responses.some(val => val === null || val === undefined)) {
        errors.phq9 = 'Vui lòng trả lời đầy đủ 9 câu hỏi PHQ-9 (Trầm cảm)';
      }
      
      // GAD-7 validation
      if (gad7Responses.some(val => val === null || val === undefined)) {
        errors.gad7 = 'Vui lòng trả lời đầy đủ 7 câu hỏi GAD-7 (Lo âu)';
      }
      
      // MDQ validation
      if (mdqResponses.some(val => val === null || val === undefined) || 
          mdqSameTime === null || mdqProblems === null) {
        errors.mdq = 'Vui lòng trả lời đầy đủ câu hỏi MDQ (Rối loạn Lưỡng cực)';
      }
      
      // ASRS validation
      if (asrsResponses.some(val => val === null || val === undefined)) {
        errors.asrs = 'Vui lòng trả lời đầy đủ 18 câu hỏi ASRS (ADHD)';
      }
    }
    
    // Must have at least one type of data
    if (!hasPhysicalData && !showMentalHealth) {
      errors.general = 'Vui lòng chọn ít nhất một loại chẩn đoán (Sức khỏe thể chất hoặc Tâm lý)';
    }
    
    return errors;
  };

  const handleChange = e => {
    const { name, value, files } = e.target;
    
    if (name === 'xray_image') {
      setForm(f => ({ ...f, [name]: files[0] }));
      setPreview(URL.createObjectURL(files[0]));
      // Clear error for this field
      setFieldErrors(prev => {
        const newErrors = { ...prev };
        delete newErrors[name];
        return newErrors;
      });
    } else {
      setForm(f => ({ ...f, [name]: value }));
      
      // Real-time validation
      const errors = validateField(name, value);
      setFieldErrors(prev => {
        const newErrors = { ...prev };
        if (Object.keys(errors).length > 0) {
          return { ...newErrors, ...errors };
        } else {
          delete newErrors[name];
          return newErrors;
        }
      });
    }
  };

  const filterDuplicate = fields => {
    const seen = {};
    return fields.filter(field => {
      const norm = field.trim().toLowerCase() === 'sex'
        ? 'gender'
        : field.trim().toLowerCase();
      if (seen[norm]) return false;
      seen[norm] = true;
      return true;
    });
  };

  const handleSubmit = async e => {
    e.preventDefault();
    
    // Validate form
    const validationErrors = validateForm(form, showMentalHealth);
    
    if (Object.keys(validationErrors).length > 0) {
      setFieldErrors(validationErrors);
      
      // Show user-friendly error message
      const errorMessages = Object.entries(validationErrors).map(([key, msg]) => {
        if (key === 'general') return msg;
        if (['phq9', 'gad7', 'mdq', 'asrs'].includes(key)) return `• ${msg}`;
        return `• ${key}: ${msg}`;
      });
      
      alert('⚠️ Vui lòng sửa các lỗi sau:\n\n' + errorMessages.join('\n'));
      return;
    }
    
    // Clear any previous errors
    setFieldErrors({});

    setLoading(true);
    setError(null);
    setRefineResult(null);
    setRefinedDisease(null);
    
    try {
      const data = new FormData();
      
      // Add physical health data with proper type conversion
      allEssential.forEach(f => {
        if (form[f] !== undefined && form[f] !== '') {
          if (f === 'xray_image') {
            data.append(f, form[f]); // File object
          } else {
            // Convert to number if possible
            const numValue = parseFloat(form[f]);
            data.append(f, isNaN(numValue) ? form[f] : numValue);
          }
        }
      });
      
      // Add mental health data if section is shown
      if (showMentalHealth) {
        phq9Responses.forEach((val, idx) => {
          if (val !== null && val !== undefined) {
            data.append(`phq9_q${idx + 1}`, val);
          }
        });
        gad7Responses.forEach((val, idx) => {
          if (val !== null && val !== undefined) {
            data.append(`gad7_q${idx + 1}`, val);
          }
        });
        mdqResponses.forEach((val, idx) => {
          if (val !== null && val !== undefined) {
            data.append(`mdq_q${idx + 1}`, val);
          }
        });
        if (mdqSameTime !== null) data.append('mdq_same_time', mdqSameTime);
        if (mdqProblems !== null) data.append('mdq_problems', mdqProblems);
        asrsResponses.forEach((val, idx) => {
          if (val !== null && val !== undefined) {
            data.append(`asrs_q${idx + 1}`, val);
          }
        });
      }
      
      console.log('→ Sending diagnosis request...');
      
      const res = await api.post('/diagnose', data);
      console.log('✓ Diagnosis completed');
      
      // Handle response
      const probabilities = res.data.probabilities || res.data;
      const explanations = res.data.explanations || {};
      const predictionId = res.data.predictionId;
      const warning = res.data.warning;
      
      // Merge explanations vào results cho mental health
      const mergedResults = {};
      Object.entries(probabilities).forEach(([disease, value]) => {
        if (explanations[disease]) {
          // Mental health diseases: merge probability với details
          mergedResults[disease] = {
            probability: value,
            ...explanations[disease]
          };
        } else {
          // Physical health diseases: giữ nguyên
          mergedResults[disease] = value;
        }
      });
      
      setResults(mergedResults);
      
      // Show success message
      if (predictionId) {
        console.log('✓ Prediction saved with ID:', predictionId);
      }
      
      if (warning) {
        console.warn('⚠️', warning);
      }
      
      // Notify user if high risk detected
      const highRisk = Object.entries(probabilities)
        .filter(([_, prob]) => {
          const probValue = typeof prob === 'number' ? prob : null;
          return probValue !== null && probValue > 70;
        });
      
      if (highRisk.length > 0 && user) {
        const diseases = highRisk.map(([d, p]) => {
          const probValue = typeof p === 'number' ? p : p.probability;
          return `${diseaseLabels[d] || d} (${probValue}%)`;
        }).join(', ');
        
        setTimeout(() => {
          const shouldConsult = window.confirm(
            `⚠️ Phát hiện nguy cơ cao:\n${diseases}\n\nBạn có muốn xem chi tiết kết quả và lịch sử chẩn đoán không?`
          );
          if (shouldConsult) {
            window.location.href = '/patient/my-predictions';
          }
        }, 500);
      }
    } catch (err) {
      console.error('❌ Diagnosis error:', err);
      
      // Extract error message from response
      let errorMessage = 'Không thể thực hiện chẩn đoán. Vui lòng thử lại.';
      
      if (err.response?.data) {
        const errorData = err.response.data;
        if (errorData.error) {
          errorMessage = errorData.error;
          if (errorData.details) {
            errorMessage += `\n\nChi tiết: ${errorData.details}`;
          }
          if (errorData.action || errorData.suggestion) {
            errorMessage += `\n\n${errorData.action || errorData.suggestion}`;
          }
        }
      } else if (err.message) {
        errorMessage = err.message;
      }
      
      setError(errorMessage);
      alert(`❌ Lỗi chẩn đoán:\n\n${errorMessage}`);
    } finally {
      setLoading(false);
    }
  };

  const handleExtraChange = e => {
    const { name, value, files } = e.target;
    if (name === 'xray_image') {
      setExtraInputs(f => ({ ...f, [name]: files[0] }));
    } else {
      setExtraInputs(f => ({ ...f, [name]: value }));
    }
  };

  const handleRefine = async disease => {
    setLoading(true);
    try {
      const data = new FormData();
      // luôn gửi các trường essential trước (tái sử dụng dùng chung)
      allEssential.forEach(f => {
        if (form[f] !== undefined && form[f] !== '')
          data.append(f, form[f]);
      });
      // sau đó bổ sung các trường riêng của bệnh (tránh trùng với allEssential)
      filterDuplicate(fullFields[disease])
        .filter(f => !allEssential.includes(f))
        .forEach(f => {
          if (extraInputs[f] !== undefined && extraInputs[f] !== '')
            data.append(f, extraInputs[f]);
        });
      const res = await api.post('/diagnose', data);
      setRefineResult(res.data.probabilities || res.data);
      setRefinedDisease(disease);
      setExpandDisease(null);
      setExtraInputs({});
    } catch {
      alert('Có lỗi khi refine!');
    } finally {
      setLoading(false);
    }
  };

  const chartData = (() => {
    // Chỉ hiển thị các bệnh thể chất có xác suất > 50%
    const physicalOverThreshold = Object.entries(results || {}).filter(([disease, value]) => {
      if (['depression', 'anxiety', 'bipolar', 'adhd'].includes(disease)) return false;
      const prob = typeof value === 'number'
        ? value
        : (value && typeof value.probability === 'number' ? value.probability : null);
      return prob !== null && prob > threshold;
    });

    const labels = physicalOverThreshold.map(([disease]) => diseaseLabels[disease] || disease);
    const data = physicalOverThreshold.map(([_, value]) => {
      if (typeof value === 'number') return value;
      return value && typeof value.probability === 'number' ? value.probability : 0;
    });

    return {
      labels,
      datasets: [{
        label: 'Xác suất (%)',
        data,
        backgroundColor: ['rgba(0,128,128,0.5)']
      }]
    };
  })();

  return (
    <>
      {/* Loading Overlay */}
      {loading && (
        <div style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          background: 'rgba(255, 255, 255, 0.95)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 9999
        }}>
          <div style={{ textAlign: 'center' }}>
            <div className="spinner-modern" style={{ width: '3rem', height: '3rem', margin: '0 auto' }}></div>
            <h5 style={{ marginTop: '1.5rem', color: 'var(--gray-900)', fontWeight: 600 }}>
              Đang phân tích dữ liệu...
            </h5>
            <p style={{ color: 'var(--gray-600)', margin: '0.5rem 0 0 0' }}>
              Vui lòng đợi trong giây lát
            </p>
          </div>
        </div>
      )}

      {/* Phần nhập liệu và kết quả */}
      <div className="container-modern" style={{ paddingTop: '2rem', paddingBottom: '3rem' }}>
        <div className="modern-card mb-xl fade-in">
          <div className="modern-card-header">
            <h5 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', margin: 0 }}>
              <span style={{ fontSize: '1.5rem' }}>🏥</span>
              <span>Chẩn đoán Bệnh Lâm sàng Đa năng</span>
            </h5>
          </div>
          <div className="modern-card-body">
        
        {error && (
          <div className="alert-modern alert-modern-danger" style={{ marginBottom: 'var(--spacing-lg)' }}>
            <div style={{ display: 'flex', alignItems: 'start', gap: '0.75rem' }}>
              <span style={{ fontSize: '1.25rem' }}>⚠️</span>
              <div style={{ flex: 1 }}>
                <strong>Lỗi!</strong> {error}
              </div>
              <button 
                onClick={() => setError(null)}
                style={{
                  background: 'none',
                  border: 'none',
                  fontSize: '1.25rem',
                  cursor: 'pointer',
                  color: 'var(--danger-700)',
                  padding: 0,
                  lineHeight: 1
                }}
              >
                ×
              </button>
            </div>
          </div>
        )}
        <form onSubmit={handleSubmit} encType="multipart/form-data">
          <div className="grid-modern grid-modern-4" style={{ gap: 'var(--spacing-md)' }}>
            {allEssential.map(key => (
              <div key={key}>
                <label className="input-label">{key}</label>
                {key === 'xray_image' ? (
                  <input
                    type="file"
                    name={key}
                    accept="image/*"
                    onChange={handleChange}
                    className="input-modern"
                    style={{ padding: '0.5rem' }}
                  />
                ) : optionsMap[key] ? (
                  <select
                    name={key}
                    value={form[key] || ''}  
                    onChange={handleChange}
                    className="input-modern"
                  >
                    <option value="">--Chọn--</option>
                    {optionsMap[key].map(opt => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                ) : (
                  <>
                    <input
                      type="number"
                      name={key}
                      step={key.toLowerCase().includes('glucose') ? '0.01' : 'any'}
                      value={form[key] || ''}
                      onChange={handleChange}
                      className={`input-modern ${fieldErrors[key] ? 'input-modern-error' : ''}`}
                    />
                    {fieldErrors[key] && (
                      <small style={{ 
                        display: 'block', 
                        marginTop: '0.25rem', 
                        fontSize: '0.75rem', 
                        color: 'var(--danger-600)' 
                      }}>
                        {fieldErrors[key]}
                      </small>
                    )}
                  </>
                )}
              </div>
            ))}
          </div>
          {preview && (
            <div style={{ marginTop: 'var(--spacing-lg)', marginBottom: 'var(--spacing-lg)' }}>
              <img
                src={preview}
                alt="preview"
                style={{ 
                  maxWidth: '100%', 
                  height: 'auto', 
                  borderRadius: 'var(--radius-md)',
                  border: '2px solid var(--gray-200)',
                  boxShadow: 'var(--shadow-sm)'
                }}
              />
            </div>
          )}
          
          {/* Mental Health Section */}
          <div className="modern-card" style={{ marginTop: 'var(--spacing-xl)', marginBottom: 'var(--spacing-xl)' }}>
            <div 
              className="modern-card-header" 
              style={{ 
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                background: 'linear-gradient(135deg, var(--primary-500), var(--primary-600))',
                color: 'white'
              }}
              onClick={() => setShowMentalHealth(!showMentalHealth)}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <span style={{ fontSize: '1.25rem' }}>🧠</span>
                <span>Sàng lọc Sức khỏe Tâm lý (PHQ-9 + GAD-7 + MDQ + ASRS)</span>
              </div>
              <span className="badge-modern" style={{ 
                background: 'rgba(255, 255, 255, 0.2)', 
                color: 'white',
                fontSize: '0.875rem'
              }}>
                {showMentalHealth ? '▼ Thu gọn' : '► Mở rộng'}
              </span>
            </div>
            
            {showMentalHealth && (
              <div className="modern-card-body">
                <div className="alert-modern alert-modern-info" style={{ marginBottom: 'var(--spacing-xl)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span style={{ fontSize: '1.25rem' }}>ℹ️</span>
                    <span>
                      Trong <strong>2 tuần qua</strong>, bạn có gặp các vấn đề sau với tần suất như thế nào?
                    </span>
                  </div>
                </div>
                
                {/* PHQ-9: Depression Screening */}
                <div style={{ marginBottom: 'var(--spacing-2xl)' }}>
                  <h6 style={{ 
                    color: 'var(--primary-700)', 
                    marginBottom: 'var(--spacing-lg)', 
                    fontWeight: 600,
                    fontSize: '1rem'
                  }}>
                    📋 PHQ-9: Sàng lọc Trầm cảm
                  </h6>
                  {phq9Questions.map((question, idx) => (
                    <div key={idx} style={{ 
                      marginBottom: 'var(--spacing-md)', 
                      padding: 'var(--spacing-md)', 
                      border: '1px solid var(--gray-200)', 
                      borderRadius: 'var(--radius-md)',
                      background: 'var(--gray-50)'
                    }}>
                      <label style={{ 
                        display: 'block',
                        marginBottom: 'var(--spacing-sm)', 
                        fontWeight: 600,
                        color: 'var(--gray-800)',
                        fontSize: '0.875rem'
                      }}>
                        {idx + 1}. {question}
                      </label>
                      <div style={{ display: 'flex', gap: 'var(--spacing-md)', flexWrap: 'wrap' }}>
                        {mentalHealthOptions.map(opt => (
                          <div key={opt.value} style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                            <input
                              type="radio"
                              name={`phq9_q${idx}`}
                              id={`phq9_q${idx}_${opt.value}`}
                              value={opt.value}
                              checked={phq9Responses[idx] === parseInt(opt.value)}
                              onChange={(e) => {
                                const newResponses = [...phq9Responses];
                                newResponses[idx] = parseInt(e.target.value);
                                setPhq9Responses(newResponses);
                              }}
                              style={{ cursor: 'pointer' }}
                            />
                            <label
                              htmlFor={`phq9_q${idx}_${opt.value}`}
                              style={{ cursor: 'pointer', fontSize: '0.875rem', color: 'var(--gray-700)' }}
                            >
                              {opt.label}
                            </label>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                  <div className="alert alert-info">
                    <strong>Tổng điểm PHQ-9:</strong> {phq9Responses.filter(v => v !== null).reduce((a, b) => a + b, 0)}/27
                    {phq9Responses.some(v => v === null) && (
                      <span className="text-muted ms-2">(Chưa trả lời hết)</span>
                    )}
                  </div>
                </div>
                
                {/* GAD-7: Anxiety Screening */}
                <div className="mb-4">
                  <h6 className="text-warning mb-3">
                    📋 GAD-7: Sàng lọc Lo âu
                  </h6>
                  {gad7Questions.map((question, idx) => (
                    <div key={idx} className="mb-3 p-3 border rounded">
                      <label className="form-label fw-bold">
                        {idx + 1}. {question}
                      </label>
                      <div className="d-flex gap-3 flex-wrap">
                        {mentalHealthOptions.map(opt => (
                          <div key={opt.value} className="form-check">
                            <input
                              className="form-check-input"
                              type="radio"
                              name={`gad7_q${idx}`}
                              id={`gad7_q${idx}_${opt.value}`}
                              value={opt.value}
                              checked={gad7Responses[idx] === parseInt(opt.value)}
                              onChange={(e) => {
                                const newResponses = [...gad7Responses];
                                newResponses[idx] = parseInt(e.target.value);
                                setGad7Responses(newResponses);
                              }}
                            />
                            <label
                              className="form-check-label"
                              htmlFor={`gad7_q${idx}_${opt.value}`}
                            >
                              {opt.label}
                            </label>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                  <div className="alert alert-warning">
                    <strong>Tổng điểm GAD-7:</strong> {gad7Responses.filter(v => v !== null).reduce((a, b) => a + b, 0)}/21
                    {gad7Responses.some(v => v === null) && (
                      <span className="text-muted ms-2">(Chưa trả lời hết)</span>
                    )}
                  </div>
                </div>
                
                {/* MDQ: Bipolar Screening */}
                <div className="mb-5">
                  <h6 className="text-danger mb-3">
                    📋 MDQ: Sàng lọc Rối loạn Lưỡng cực
                  </h6>
                  {mdqQuestions.map((question, idx) => (
                    <div key={idx} className="mb-3 p-3 border rounded">
                      <label className="form-label fw-bold">
                        {idx + 1}. {question}
                      </label>
                      <div className="d-flex gap-3">
                        <div className="form-check">
                          <input
                            className="form-check-input"
                            type="radio"
                            name={`mdq_q${idx}`}
                            id={`mdq_q${idx}_no`}
                            value="0"
                            checked={mdqResponses[idx] === 0}
                            onChange={() => {
                              const newResponses = [...mdqResponses];
                              newResponses[idx] = 0;
                              setMdqResponses(newResponses);
                            }}
                          />
                          <label className="form-check-label" htmlFor={`mdq_q${idx}_no`}>
                            Không
                          </label>
                        </div>
                        <div className="form-check">
                          <input
                            className="form-check-input"
                            type="radio"
                            name={`mdq_q${idx}`}
                            id={`mdq_q${idx}_yes`}
                            value="1"
                            checked={mdqResponses[idx] === 1}
                            onChange={() => {
                              const newResponses = [...mdqResponses];
                              newResponses[idx] = 1;
                              setMdqResponses(newResponses);
                            }}
                          />
                          <label className="form-check-label" htmlFor={`mdq_q${idx}_yes`}>
                            Có
                          </label>
                        </div>
                      </div>
                    </div>
                  ))}
                  
                  {/* MDQ Additional Questions */}
                  <div className="mb-3 p-3 border rounded bg-light">
                    <label className="form-label fw-bold">
                      14. Nếu bạn trả lời CÓ cho nhiều câu hỏi trên, các triệu chứng đó có xảy ra trong cùng một khoảng thời gian không?
                    </label>
                    <div className="d-flex gap-3">
                      <div className="form-check">
                        <input
                          className="form-check-input"
                          type="radio"
                          name="mdq_same_time"
                          id="mdq_same_time_no"
                          value="0"
                          checked={mdqSameTime === 0}
                          onChange={() => setMdqSameTime(0)}
                        />
                        <label className="form-check-label" htmlFor="mdq_same_time_no">
                          Không
                        </label>
                      </div>
                      <div className="form-check">
                        <input
                          className="form-check-input"
                          type="radio"
                          name="mdq_same_time"
                          id="mdq_same_time_yes"
                          value="1"
                          checked={mdqSameTime === 1}
                          onChange={() => setMdqSameTime(1)}
                        />
                        <label className="form-check-label" htmlFor="mdq_same_time_yes">
                          Có
                        </label>
                      </div>
                    </div>
                  </div>
                  
                  <div className="mb-3 p-3 border rounded bg-light">
                    <label className="form-label fw-bold">
                      15. Các vấn đề này đã gây ra bao nhiêu khó khăn cho bạn?
                    </label>
                    <div className="d-flex gap-3 flex-wrap">
                      <div className="form-check">
                        <input
                          className="form-check-input"
                          type="radio"
                          name="mdq_problems"
                          id="mdq_problems_0"
                          value="0"
                          checked={mdqProblems === 0}
                          onChange={() => setMdqProblems(0)}
                        />
                        <label className="form-check-label" htmlFor="mdq_problems_0">
                          Không có vấn đề
                        </label>
                      </div>
                      <div className="form-check">
                        <input
                          className="form-check-input"
                          type="radio"
                          name="mdq_problems"
                          id="mdq_problems_1"
                          value="1"
                          checked={mdqProblems === 1}
                          onChange={() => setMdqProblems(1)}
                        />
                        <label className="form-check-label" htmlFor="mdq_problems_1">
                          Vấn đề nhỏ
                        </label>
                      </div>
                      <div className="form-check">
                        <input
                          className="form-check-input"
                          type="radio"
                          name="mdq_problems"
                          id="mdq_problems_2"
                          value="2"
                          checked={mdqProblems === 2}
                          onChange={() => setMdqProblems(2)}
                        />
                        <label className="form-check-label" htmlFor="mdq_problems_2">
                          Vấn đề vừa
                        </label>
                      </div>
                      <div className="form-check">
                        <input
                          className="form-check-input"
                          type="radio"
                          name="mdq_problems"
                          id="mdq_problems_3"
                          value="3"
                          checked={mdqProblems === 3}
                          onChange={() => setMdqProblems(3)}
                        />
                        <label className="form-check-label" htmlFor="mdq_problems_3">
                          Vấn đề nghiêm trọng
                        </label>
                      </div>
                    </div>
                  </div>
                  
                  <div className="alert alert-danger">
                    <strong>Tổng điểm MDQ:</strong> {mdqResponses.filter(v => v !== null).reduce((a, b) => a + b, 0)}/13
                    {mdqResponses.some(v => v === null) && (
                      <span className="text-muted ms-2">(Chưa trả lời hết)</span>
                    )}
                    {mdqResponses.filter(v => v !== null).reduce((a, b) => a + b, 0) >= 7 && mdqSameTime === 1 && mdqProblems >= 2 && (
                      <div className="mt-2">
                        <span className="badge bg-danger">Screening Positive</span>
                        <small className="d-block mt-1">7+ triệu chứng + cùng thời gian + vấn đề vừa/nghiêm trọng</small>
                      </div>
                    )}
                  </div>
                </div>
                
                {/* ASRS: ADHD Screening */}
                <div className="mb-4">
                  <h6 className="text-success mb-3">
                    📋 ASRS: Sàng lọc ADHD
                  </h6>
                  <p className="text-muted mb-3">
                    <i className="bi bi-info-circle"></i> Trong <strong>6 tháng qua</strong>, bạn có gặp các vấn đề sau với tần suất như thế nào?
                  </p>
                  {asrsQuestions.map((question, idx) => (
                    <div key={idx} className="mb-3 p-3 border rounded">
                      <label className="form-label fw-bold">
                        {idx + 1}. {question}
                        {idx < 6 && <span className="badge bg-info ms-2">Part A</span>}
                      </label>
                      <div className="d-flex gap-3 flex-wrap">
                        {asrsOptions.map(opt => (
                          <div key={opt.value} className="form-check">
                            <input
                              className="form-check-input"
                              type="radio"
                              name={`asrs_q${idx}`}
                              id={`asrs_q${idx}_${opt.value}`}
                              value={opt.value}
                              checked={asrsResponses[idx] === parseInt(opt.value)}
                              onChange={(e) => {
                                const newResponses = [...asrsResponses];
                                newResponses[idx] = parseInt(e.target.value);
                                setAsrsResponses(newResponses);
                              }}
                            />
                            <label
                              className="form-check-label"
                              htmlFor={`asrs_q${idx}_${opt.value}`}
                            >
                              {opt.label}
                            </label>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                  <div className="alert alert-success">
                    <strong>Tổng điểm ASRS:</strong> {asrsResponses.filter(v => v !== null).reduce((a, b) => a + b, 0)}/72
                    {asrsResponses.some(v => v === null) && (
                      <span className="text-muted ms-2">(Chưa trả lời hết)</span>
                    )}
                    <br />
                    <strong>Part A (6 câu đầu):</strong> {asrsResponses.slice(0, 6).filter(v => v !== null).reduce((a, b) => a + b, 0)}/24
                    {asrsResponses.slice(0, 6).filter(x => x !== null && x >= 3).length >= 4 && (
                      <div className="mt-2">
                        <span className="badge bg-warning text-dark">Nguy cơ cao ADHD</span>
                        <small className="d-block mt-1">Part A có 4+ câu được đánh "Thường xuyên" hoặc "Rất thường xuyên"</small>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
          
          <div style={{ textAlign: 'center', marginTop: 'var(--spacing-xl)' }}>
            <button
              type="submit"
              className="btn-modern btn-modern-primary btn-modern-lg"
              disabled={loading}
              style={{ minWidth: '200px' }}
            >
              {loading ? (
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', justifyContent: 'center' }}>
                  <span className="spinner-modern" style={{ width: '1rem', height: '1rem' }}></span>
                  Đang phân tích...
                </span>
              ) : (
                <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', justifyContent: 'center' }}>
                  <span>🏥</span>
                  Chẩn đoán ngay
                </span>
              )}
            </button>
          </div>
        </form>

        {results && (
          <div style={{ marginTop: 'var(--spacing-2xl)' }} className="fade-in">
            {/* Mental Health Results - Special Display */}
            {(results.depression || results.anxiety || results.bipolar || results.adhd) && (
              <div className="modern-card mb-xl slide-up">
                <div className="modern-card-header" style={{ 
                  background: 'linear-gradient(135deg, var(--primary-500), var(--primary-600))',
                  color: 'white'
                }}>
                  <h5 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', margin: 0 }}>
                    <span style={{ fontSize: '1.25rem' }}>💚</span>
                    <span>Kết quả Sức khỏe Tâm lý</span>
                  </h5>
                </div>
                <div className="modern-card-body">
                  <div className="grid-modern grid-modern-2">
                    {/* Depression Result */}
                    {results.depression && typeof results.depression === 'object' && (
                      <div className="modern-card" style={{
                        borderLeft: `4px solid ${
                          results.depression.severity === 'Severe' ? 'var(--danger-500)' :
                          results.depression.severity === 'Moderately Severe' ? 'var(--warning-500)' :
                          results.depression.severity === 'Moderate' ? 'var(--warning-500)' :
                          results.depression.severity === 'Mild' ? 'var(--primary-500)' : 'var(--success-500)'
                        }`
                      }}>
                        <div className="modern-card-body">
                          <h6 style={{ marginBottom: 'var(--spacing-md)', fontWeight: 600, fontSize: '1rem' }}>
                            😔 Trầm cảm (Depression)
                          </h6>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Điểm PHQ-9:</strong> {results.depression.phq9_score}/{results.depression.max_score}
                          </p>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Mức độ:</strong> {results.depression.severity_vi}
                          </p>
                          <p style={{ margin: 0, fontSize: '0.875rem' }}>
                            <strong>Xác suất:</strong>{' '}
                            <span className={`badge-modern ${
                              results.depression.probability > 70 ? 'badge-modern-danger' :
                              results.depression.probability > 40 ? 'badge-modern-warning' : 'badge-modern-success'
                            }`}>
                              {results.depression.probability}%
                            </span>
                          </p>
                        </div>
                      </div>
                    )}
                    
                    {/* Anxiety Result */}
                    {results.anxiety && typeof results.anxiety === 'object' && (
                      <div className="modern-card" style={{
                        borderLeft: `4px solid ${
                          results.anxiety.severity === 'Severe' ? 'var(--danger-500)' :
                          results.anxiety.severity === 'Moderate' ? 'var(--warning-500)' :
                          results.anxiety.severity === 'Mild' ? 'var(--primary-500)' : 'var(--success-500)'
                        }`
                      }}>
                        <div className="modern-card-body">
                          <h6 style={{ marginBottom: 'var(--spacing-md)', fontWeight: 600, fontSize: '1rem' }}>
                            😰 Lo âu (Anxiety)
                          </h6>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Điểm GAD-7:</strong> {results.anxiety.gad7_score}/{results.anxiety.max_score}
                          </p>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Mức độ:</strong> {results.anxiety.severity_vi}
                          </p>
                          <p style={{ margin: 0, fontSize: '0.875rem' }}>
                            <strong>Xác suất:</strong>{' '}
                            <span className={`badge-modern ${
                              results.anxiety.probability > 70 ? 'badge-modern-danger' :
                              results.anxiety.probability > 40 ? 'badge-modern-warning' : 'badge-modern-success'
                            }`}>
                              {results.anxiety.probability}%
                            </span>
                          </p>
                        </div>
                      </div>
                    )}
                    
                    {/* Bipolar Result */}
                    {results.bipolar && typeof results.bipolar === 'object' && (
                      <div className="modern-card" style={{
                        borderLeft: `4px solid ${
                          results.bipolar.screening === 'Positive' ? 'var(--danger-500)' : 'var(--success-500)'
                        }`
                      }}>
                        <div className="modern-card-body">
                          <h6 style={{ marginBottom: 'var(--spacing-md)', fontWeight: 600, fontSize: '1rem' }}>
                            🌓 Rối loạn Lưỡng cực (Bipolar)
                          </h6>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Điểm MDQ:</strong> {results.bipolar.mdq_score}/{results.bipolar.max_score}
                          </p>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Kết quả:</strong> {results.bipolar.screening_vi}
                          </p>
                          <p style={{ marginBottom: results.bipolar.screening === 'Positive' ? 'var(--spacing-sm)' : 0, fontSize: '0.875rem' }}>
                            <strong>Xác suất:</strong>{' '}
                            <span className={`badge-modern ${
                              results.bipolar.probability > 70 ? 'badge-modern-danger' :
                              results.bipolar.probability > 40 ? 'badge-modern-warning' : 'badge-modern-success'
                            }`}>
                              {results.bipolar.probability}%
                            </span>
                          </p>
                          {results.bipolar.screening === 'Positive' && (
                            <small style={{ display: 'block', color: 'var(--gray-600)', fontSize: '0.75rem' }}>
                              ℹ️ Screening dương tính: {results.bipolar.mdq_score}+ triệu chứng + cùng thời gian + vấn đề nghiêm trọng
                            </small>
                          )}
                        </div>
                      </div>
                    )}
                    
                    {/* ADHD Result */}
                    {results.adhd && typeof results.adhd === 'object' && (
                      <div className="modern-card" style={{
                        borderLeft: `4px solid ${
                          results.adhd.severity === 'High' ? 'var(--danger-500)' :
                          results.adhd.severity === 'Moderate' ? 'var(--warning-500)' : 'var(--success-500)'
                        }`
                      }}>
                        <div className="modern-card-body">
                          <h6 style={{ marginBottom: 'var(--spacing-md)', fontWeight: 600, fontSize: '1rem' }}>
                            ⚡ ADHD (Tăng động giảm chú ý)
                          </h6>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Điểm ASRS:</strong> {results.adhd.asrs_total}/{results.adhd.max_score}
                          </p>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Part A:</strong> {results.adhd.asrs_part_a}/24
                          </p>
                          <p style={{ marginBottom: 'var(--spacing-sm)', fontSize: '0.875rem' }}>
                            <strong>Mức độ:</strong> {results.adhd.severity_vi}
                          </p>
                          <p style={{ marginBottom: results.adhd.screening === 'Positive' ? 'var(--spacing-sm)' : 0, fontSize: '0.875rem' }}>
                            <strong>Xác suất:</strong>{' '}
                            <span className={`badge-modern ${
                              results.adhd.probability > 70 ? 'badge-modern-danger' :
                              results.adhd.probability > 40 ? 'badge-modern-warning' : 'badge-modern-success'
                            }`}>
                              {results.adhd.probability}%
                            </span>
                          </p>
                          {results.adhd.screening === 'Positive' && (
                            <small style={{ display: 'block', color: 'var(--gray-600)', fontSize: '0.75rem' }}>
                              ⚠️ Nguy cơ cao: Part A có nhiều câu "Thường xuyên/Rất thường xuyên"
                            </small>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                  
                  {/* Recommendation */}
                  {((results.depression && typeof results.depression === 'object' && results.depression.probability > 40) || 
                    (results.anxiety && typeof results.anxiety === 'object' && results.anxiety.probability > 40) ||
                    (results.bipolar && typeof results.bipolar === 'object' && results.bipolar.screening === 'Positive') ||
                    (results.adhd && typeof results.adhd === 'object' && results.adhd.probability > 40)) && (
                    <div className="alert-modern alert-modern-warning" style={{ marginTop: 'var(--spacing-lg)' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span style={{ fontSize: '1.25rem' }}>⚠️</span>
                        <div>
                          <strong>Khuyến nghị:</strong> Bạn nên gặp bác sĩ tâm lý hoặc chuyên gia tư vấn để được đánh giá và hỗ trợ thêm.
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
            
            {/* Physical Health Results - Chart */}
            <div className="modern-card mb-xl slide-up" style={{ animationDelay: '0.2s' }}>
              <div className="modern-card-header" style={{ 
                background: 'linear-gradient(135deg, var(--success-500), var(--success-600))',
                color: 'white'
              }}>
                <h5 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', margin: 0 }}>
                  <span style={{ fontSize: '1.25rem' }}>❤️</span>
                  <span>Kết quả Sức khỏe Thể chất</span>
                </h5>
              </div>
              <div className="modern-card-body">
                <Bar data={chartData} />
            
            {/* Physical Health High Risk Alerts */}
            {Object.entries(results)
              .filter(([disease, value]) => 
                !['depression', 'anxiety', 'bipolar', 'adhd'].includes(disease) && 
                value != null && 
                (typeof value === 'number' ? value > threshold : false)
              )
              .map(([disease, value]) => (
                <div
                  key={disease}
                  className="alert-modern alert-modern-warning"
                  style={{ 
                    marginTop: 'var(--spacing-md)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 'var(--spacing-md)',
                    flexWrap: 'wrap'
                  }}
                >
                  <div style={{ flex: 1, minWidth: '250px' }}>
                    <strong style={{ display: 'block', marginBottom: '0.5rem', fontSize: '1rem' }}>
                      <span style={{ marginRight: '0.5rem' }}>⚠️</span>
                      {diseaseLabels[disease] || disease}: {value}%
                    </strong>
                    <span style={{ fontSize: '0.875rem' }}>
                      Bạn có muốn nhập đầy đủ thông tin cho{' '}
                      <b>{diseaseLabels[disease] || disease}</b>{' '}
                      để chẩn đoán chính xác hơn không?
                    </span>
                  </div>
                  <button
                    className="btn-modern btn-modern-primary"
                    onClick={() => setExpandDisease(disease)}
                    style={{ minWidth: '150px', whiteSpace: 'nowrap' }}
                  >
                    <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', justifyContent: 'center' }}>
                      <span>➕</span>
                      Nhập thêm
                    </span>
                  </button>
                </div>
              ))}

              </div>
            </div>

            {expandDisease && (
              <div style={{
                position: 'fixed',
                top: 0,
                left: 0,
                right: 0,
                bottom: 0,
                background: 'rgba(0, 0, 0, 0.5)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                zIndex: 9999,
                padding: '1rem'
              }}>
                <div className="modern-card" style={{ 
                  maxWidth: '600px', 
                  width: '100%',
                  maxHeight: '90vh',
                  overflow: 'auto'
                }}>
                  <div className="modern-card-header">
                    <h5 style={{ margin: 0 }}>
                      Nhập bổ sung cho{' '}
                      {diseaseLabels[expandDisease] || expandDisease}
                    </h5>
                  </div>
                  <div className="modern-card-body">
                    {filterDuplicate(fullFields[expandDisease]).map(field => (
                      <div key={field} style={{ marginBottom: 'var(--spacing-md)' }}>
                        <label className="input-label">{field}</label>
                        {field === 'xray_image' ? (
                          <input
                            type="file"
                            name={field}
                            accept="image/*"
                            onChange={handleExtraChange}
                            className="input-modern"
                            style={{ padding: '0.5rem' }}
                          />
                        ) : optionsMap[field] ? (
                          <select
                            name={field}
                            value={extraInputs[field] || ''}
                            onChange={handleExtraChange}
                            className="input-modern"
                          >
                            <option value="">--Chọn--</option>
                            {optionsMap[field].map(opt => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            type="number"
                            name={field}
                            step={field.toLowerCase().includes('glucose') ? '0.01' : 'any'}
                            value={extraInputs[field] || ''}
                            onChange={handleExtraChange}
                            className="input-modern"
                          />
                        )}
                      </div>
                    ))}
                    <div className="flex gap-sm" style={{ marginTop: 'var(--spacing-lg)' }}>
                      <button
                        className="btn-modern btn-modern-success"
                        onClick={() => handleRefine(expandDisease)}
                      >
                        Gửi bổ sung
                      </button>
                      <button
                        className="btn-modern btn-modern-outline"
                        onClick={() => setExpandDisease(null)}
                      >
                        Đóng
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {refineResult && refinedDisease && (
          <div
            style={{
              position: 'fixed',
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              background: 'rgba(0,0,0,0.15)',
              zIndex: 2000,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center'
            }}
          >
            <div
              className="card shadow border-0"
              style={{ width: 400, background: "#fffbe6", position: 'relative' }}
            >
              <button
                style={{
                  position: 'absolute',
                  top: 12,
                  right: 12,
                  border: 'none',
                  background: 'transparent',
                  fontSize: 26,
                  fontWeight: 700,
                  color: '#d35400',
                  cursor: 'pointer',
                  zIndex: 2
                }}
                onClick={() => { setRefineResult(null); setRefinedDisease(null); }}
                aria-label="Đóng"
              >
                ×
              </button>
              <div className="card-body text-center pt-4">
                <h5 className="mb-3" style={{ color: '#e67e22', fontWeight: 700 }}>
                  Kết quả chẩn đoán lại: {diseaseLabels[refinedDisease] || refinedDisease}
                </h5>
                <div className="progress mb-3 mx-auto" style={{ height: 36 }}>
                  <div
                    className="progress-bar progress-bar-striped progress-bar-animated bg-warning"
                    role="progressbar"
                    style={{ width: (refineResult[refinedDisease] || 0) + '%' }}
                    aria-valuenow={refineResult[refinedDisease]}
                    aria-valuemin="0"
                    aria-valuemax="100"
                  >
                    <span style={{ fontSize: 18, color: '#2d3436' }}>
                      {refineResult[refinedDisease] || 0}%
                    </span>
                  </div>
                </div>
                <div style={{ fontSize: 20, marginTop: 16 }}>
                  <b>{diseaseLabels[refinedDisease] || refinedDisease}</b> {refineResult[refinedDisease] >= 50 ? 'nguy cơ cao' : 'nguy cơ thấp'}
                </div>
              </div>
            </div>
          </div>
        )}
          </div>{/* .professional-card-body */}
        </div>{/* .professional-card */}
      </div>{/* .container */}
    </>
  );
}
