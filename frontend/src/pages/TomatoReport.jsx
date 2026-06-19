import React, { useState, useEffect } from 'react';
import {
  PieChart, Pie, Cell, BarChart, Bar, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import api from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import './TomatoReport.css';

const COLORS = [
  '#e53e3e', '#dd6b20', '#d69e2e', '#38a169', '#3182ce',
  '#5a67d8', '#805ad5', '#d53f8c', '#319795', '#2f855a'
];

const diseaseLabelsVi = {
  Bacterial_Spot: 'Đốm Vi Khuẩn',
  Early_Blight: 'Bệnh Héo Sớm',
  Late_Blight: 'Bệnh Héo Muộn',
  Leaf_Mold: 'Nấm Lá',
  Septoria_Leaf_Spot: 'Đốm Lá Septoria',
  Spider_Mites: 'Nhện Đỏ',
  Target_Spot: 'Đốm Mục Tiêu',
  Yellow_Leaf_Curl_Virus: 'Virus Xoăn Lá Vàng',
  Mosaic_Virus: 'Virus Khảm',
  Healthy: 'Khỏe Mạnh',
};

const TomatoReport = () => {
  const { user, isAuthenticated, loading: authLoading } = useAuth();
  const userId = user?._id || '';
  const [statistics, setStatistics] = useState(null);
  const [timeline, setTimeline] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [days, setDays] = useState(30);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    if (authLoading) return;
    if (!isAuthenticated || !userId) {
      setStatistics(null);
      setTimeline(null);
      setLoading(false);
      return;
    }

    fetchData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [days, authLoading, isAuthenticated, userId]);

  const fetchData = async () => {
    if (!isAuthenticated || !userId) {
      setLoading(false);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const [statsRes, timelineRes] = await Promise.all([
        api.get('/api/tomato/statistics', { params: { userId } }),
        api.get('/api/tomato/statistics/timeline', { params: { userId, days } })
      ]);
      setStatistics(statsRes.data);
      setTimeline(timelineRes.data.data);
    } catch (err) {
      setError(err.message || 'Không thể tải dữ liệu báo cáo.');
    } finally {
      setLoading(false);
    }
  };

  const handleExportExcel = async () => {
    if (!isAuthenticated || !userId) {
      alert('Vui lòng đăng nhập để xuất báo cáo của bạn.');
      return;
    }

    setExporting(true);
    try {
      const response = await api.get('/api/tomato/export-excel', {
        params: { userId, days },
        responseType: 'blob'
      });
      const blob = new Blob([response.data], {
        type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `bao_cao_chan_doan_${userId}_${new Date().toISOString().slice(0, 10)}.xlsx`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      alert('Lỗi khi xuất Excel: ' + (err.message || 'Unknown error'));
    } finally {
      setExporting(false);
    }
  };

  // Prepare pie chart data
  const pieData = statistics?.statistics?.diseaseDistribution?.map(item => ({
    name: diseaseLabelsVi[item._id] || item._id,
    value: item.count,
    diseaseClass: item._id
  })) || [];

  // Prepare bar chart data
  const barData = statistics?.statistics?.diseaseDistribution?.map(item => ({
    name: diseaseLabelsVi[item._id] || item._id,
    'Số lượng': item.count,
    // 'Độ tin cậy TB': parseFloat(item.avgConfidence?.toFixed(1)) || 0
  })) || [];

  // Timeline data
  const timelineData = timeline?.timeline || [];

  // Summary
  const summary = timeline?.summary || {};

  if (authLoading || loading) {
    return (
      <div className="report-container">
        <div className="loading-state">
          <div className="spinner" />
          <p>Đang tải dữ liệu báo cáo...</p>
        </div>
      </div>
    );
  }


  if (!isAuthenticated || !userId) {
    return (
      <div className="report-container">
        <div className="report-header">
          <div className="report-title-section">
            <h1>Báo Cáo & Thống Kê</h1>
            <p>Tổng quan kết quả chẩn đoán bệnh lá cà chua</p>
          </div>
        </div>
        <div className="auth-prompt">
          <p>Vui lòng đăng nhập để xem báo cáo và thống kê của riêng bạn.</p>
          <p>Báo cáo chỉ hiển thị dữ liệu theo từng người dùng.</p>
          <a href="/login" className="btn-prompt-login">Đăng nhập</a>
          <a href="/register" className="btn-prompt-register">Đăng ký tài khoản</a>
        </div>
      </div>
    );
  }


  if (error) {
    return (
      <div className="report-container">
        <div className="error-state">
          <p>{error}</p>
          <button onClick={fetchData} className="btn-retry">Thử lại</button>
        </div>
      </div>
    );
  }

  return (
    <div className="report-container">
      <div className="report-header">
        <div className="report-title-section">
          <h1>Báo Cáo & Thống Kê</h1>
          <p>Tổng quan kết quả chẩn đoán bệnh lá cà chua</p>
          <p className="report-user-scope">User ID: <code>{userId}</code></p>
        </div>
        <div className="report-actions">
          <select
            value={days}
            onChange={(e) => setDays(Number(e.target.value))}
            className="days-select"
          >
            <option value={7}>7 ngày gần đây</option>
            <option value={14}>14 ngày gần đây</option>
            <option value={30}>30 ngày gần đây</option>
            <option value={60}>60 ngày gần đây</option>
            <option value={90}>90 ngày gần đây</option>
          </select>
          <button
            onClick={handleExportExcel}
            disabled={exporting}
            className="btn-export"
          >
            {exporting ? 'Đang xuất...' : 'Xuất Excel'}
          </button>
        </div>
      </div>

      {/* Summary Cards */}
      <div className="summary-cards">
        <div className="summary-card card-total">
          <div className="card-value">{summary.totalDiagnoses || 0}</div>
          <div className="card-label">Tổng chẩn đoán</div>
        </div>
        <div className="summary-card card-diseased">
          <div className="card-value">{summary.diseasedCount || 0}</div>
          <div className="card-label">Có bệnh</div>
        </div>
        <div className="summary-card card-healthy">
          <div className="card-value">{summary.healthyCount || 0}</div>
          <div className="card-label">Khỏe mạnh</div>
        </div>
        {/* Ẩn độ tin cậy
        <div className="summary-card card-confidence">
          <div className="card-value">{summary.avgConfidence?.toFixed(1) || 0}%</div>
          <div className="card-label">Độ tin cậy TB</div>
        </div>
        */}
      </div>

      {/* Charts Section */}
      <div className="charts-grid">
        {/* Pie Chart */}
        <div className="chart-card">
          <h3>Phân bố loại bệnh</h3>
          {pieData.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <PieChart>
                <Pie
                  data={pieData}
                  cx="50%"
                  cy="50%"
                  outerRadius={100}
                  dataKey="value"
                  label={({ name, percent }) => `${name} (${(percent * 100).toFixed(0)}%)`}
                  labelLine={true}
                >
                  {pieData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <div className="no-data">Không có dữ liệu</div>
          )}
        </div>

        {/* Bar Chart */}
        <div className="chart-card">
          <h3>Số lượng theo loại bệnh</h3>
          {barData.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={barData} margin={{ top: 5, right: 20, left: 0, bottom: 60 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" angle={-35} textAnchor="end" fontSize={11} interval={0} />
                <YAxis />
                <Tooltip />
                <Legend verticalAlign="top" />
                <Bar dataKey="Số lượng" fill="#4CAF50" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="no-data">Không có dữ liệu</div>
          )}
        </div>

        {/* Line Chart - Timeline */}
        <div className="chart-card chart-wide">
          <h3>Xu hướng chẩn đoán theo thời gian ({days} ngày)</h3>
          {timelineData.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={timelineData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="date" fontSize={11} />
                <YAxis />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="total" name="Tổng" stroke="#2196F3" strokeWidth={2} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="no-data">Không có dữ liệu timeline</div>
          )}
        </div>
      </div>

      {/* Summary Table */}
      <div className="report-table-section">
        <h3>Bảng tổng hợp theo loại bệnh</h3>
        <div className="table-wrapper">
          <table className="report-table">
            <thead>
              <tr>
                <th>STT</th>
                <th>Loại bệnh</th>
                <th>Tên tiếng Việt</th>
                <th>Số lượng</th>
                <th>Tỷ lệ</th>
                {/* <th>Độ tin cậy TB</th> */}
              </tr>
            </thead>
            <tbody>
              {(statistics?.statistics?.diseaseDistribution || []).map((item, idx) => {
                const total = statistics?.statistics?.totalDiagnoses || 1;
                return (
                  <tr key={item._id}>
                    <td>{idx + 1}</td>
                    <td><code>{item._id}</code></td>
                    <td>{diseaseLabelsVi[item._id] || item._id}</td>
                    <td><strong>{item.count}</strong></td>
                    <td>{((item.count / total) * 100).toFixed(1)}%</td>
                    {/* <td>{item.avgConfidence?.toFixed(1)}%</td> */}
                  </tr>
                );
              })}
            </tbody>
            <tfoot>
              <tr>
                <td colSpan={3}><strong>TỔNG CỘNG</strong></td>
                <td><strong>{statistics?.statistics?.totalDiagnoses || 0}</strong></td>
                <td>100%</td>
                <td>—</td>
              </tr>
            </tfoot>
          </table>
        </div>
      </div>
    </div>
  );
};

export default TomatoReport;
