// frontend/src/index.js
import React from 'react';
import ReactDOM from 'react-dom/client';        // <-- import từ 'react-dom/client'
import App from './App';
import 'bootstrap/dist/css/bootstrap.min.css';
import './styles/theme.css';                    // Global theme + tokens
import './styles/modern-theme.css';             // Utility classes: cards, badges, progress, grid

const container = document.getElementById('root');
const root = ReactDOM.createRoot(container);   // <-- tạo root mới
root.render(<App />);                          // <-- gọi .render trên root
