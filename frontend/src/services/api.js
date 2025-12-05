// frontend/src/services/api.js
// Một lớp bọc Axios gọn gàng cho frontend:
// - Tự động chọn baseURL từ ENV hoặc fallback hợp lý
// - withCredentials để dùng session cookie từ backend (Express-session)
// - Chuẩn hoá lỗi, hook xử lý 401, helpers upload/download

import axios from 'axios';

/** Xác định baseURL theo môi trường chạy */
function resolveBaseURL() {
  // Ưu tiên: biến global (có thể set lúc runtime trong index.html)
  const fromGlobal =
    typeof window !== 'undefined' ? window.__API_BASE_URL__ : undefined;

  // Vite: import.meta.env.VITE_API_URL
  const fromVite =
    typeof import.meta !== 'undefined' &&
    import.meta.env &&
    import.meta.env.VITE_API_URL
      ? import.meta.env.VITE_API_URL
      : undefined;

  // CRA / Next: REACT_APP_API_URL / NEXT_PUBLIC_API_URL
  const fromProcess =
    typeof process !== 'undefined' && process?.env
      ? process.env.REACT_APP_API_URL || process.env.NEXT_PUBLIC_API_URL
      : undefined;

  const envBase = fromGlobal || fromVite || fromProcess;
  if (envBase) return envBase;

  // Fallback:
  // - Dev: localhost:5000 (backend Node đang chạy port 5000)
  // - Prod: same-origin (đã reverse proxy / deploy cùng domain)
  if (typeof window !== 'undefined') {
    const { hostname, origin } = window.location;
    if (hostname === 'localhost' || hostname === '127.0.0.1') {
      return 'http://localhost:5000';
    }
    return origin;
  }

  return 'http://localhost:5000';
}

/** Chuẩn hoá lỗi Axios thành Error có message, status, data */
function normalizeAxiosError(error) {
  if (error?.response) {
    const { status, data } = error.response;
    const message =
      (data && (data.error || data.message)) || `HTTP ${status}`;
    const err = new Error(message);
    err.status = status;
    err.data = data;
    return err;
  }
  if (error?.request) {
    const err = new Error(
      'Không thể kết nối tới máy chủ. Vui lòng kiểm tra mạng hoặc thử lại sau.'
    );
    err.isNetworkError = true;
    return err;
  }
  return error instanceof Error ? error : new Error(String(error));
}

const api = axios.create({
  baseURL: resolveBaseURL(),
  withCredentials: true, // ⚠️ cần thiết cho session cookie (express-session)
  // Chẩn đoán lần đầu phải load model ML (TensorFlow, joblib) nên có thể lâu hơn 15s
  timeout: 60000,        // 60s
});

// ====== Interceptors ======

/** Cho phép app đăng ký handler khi gặp 401 (chưa đăng nhập/hết phiên) */
let onUnauthorized = null;
export function setOnUnauthorized(handler) {
  onUnauthorized = typeof handler === 'function' ? handler : null;
}

// Request: (tùy chọn) đính kèm Bearer token nếu bạn dùng JWT song song với session
export function setAuthToken(token) {
  if (token) {
    api.defaults.headers.common['Authorization'] = `Bearer ${token}`;
  } else {
    delete api.defaults.headers.common['Authorization'];
  }
}

api.interceptors.response.use(
  (res) => res,
  (error) => {
    if (error?.response?.status === 401 && onUnauthorized) {
      try {
        onUnauthorized(error);
      } catch (_) {}
    }
    return Promise.reject(normalizeAxiosError(error));
  }
);

// ====== Helpers tiện dụng ======

/** Upload form-data (ví dụ: ảnh X-ray, hoặc form chẩn đoán có file) */
export function upload(endpoint, formData, config = {}) {
  return api.post(endpoint, formData, {
    ...config,
    headers: {
      ...(config.headers || {}),
      'Content-Type': 'multipart/form-data',
    },
  });
}

/** Tải file (Excel/PDF). Trả về blob, đồng thời hỗ trợ auto-save trên trình duyệt */
export async function download(endpoint, params = {}, filename = 'download') {
  const res = await api.get(endpoint, { params, responseType: 'blob' });
  const blob = new Blob([res.data]); // ✅ đảm bảo luôn là Blob

  // Nếu chạy trong trình duyệt, tự lưu file
  if (typeof window !== 'undefined') {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  return blob;
}

/** Tạo AbortController để huỷ request khi unmount (Axios v1 hỗ trợ signal) */
export function createAbortController() {
  return new AbortController();
}

export default api;

/*
Hướng dẫn nhanh:
1) Cấu hình ENV (chọn 1):
   - Vite: đặt VITE_API_URL="http://localhost:5000" trong .env.local
   - CRA:  đặt REACT_APP_API_URL="http://localhost:5000"
   - Next: đặt NEXT_PUBLIC_API_URL="http://localhost:5000"
   - Hoặc set window.__API_BASE_URL__ trong index.html khi cần override runtime.

2) Dùng trong component:
   import api, { upload, download, setOnUnauthorized, createAbortController } from '@/services/api';

   useEffect(() => {
     const ac = createAbortController();
     api.get('/history', { signal: ac.signal })
        .then(res => setRows(res.data))
        .catch(err => toast.error(err.message));
     return () => ac.abort();
   }, []);

   // Upload
   const fd = new FormData();
   fd.append('image', file);
   upload('/diagnose', fd).then(...);

   // Download
   download('/export_excel', { disease, start_date, end_date }, 'lich_su_du_doan.xlsx');

   // 401 handler (ví dụ điều hướng về /login)
   setOnUnauthorized(() => {
     window.location.href = '/login';
   });
*/
