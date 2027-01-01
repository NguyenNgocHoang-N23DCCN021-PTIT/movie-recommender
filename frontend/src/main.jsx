import React, { Suspense, lazy } from 'react';
import ReactDOM from 'react-dom/client';
import App from './App.jsx';
import './index.css';

// Trang quản trị nằm ở /admin và chỉ tải mã khi có người mở. Quyền do máy chủ kiểm tra, không phải do đường dẫn này
const AdminApp = lazy(() => import('./admin/AdminApp.jsx'));
const isAdminPage = /^\/admin\/?$/.test(window.location.pathname);

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Suspense fallback={null}>{isAdminPage ? <AdminApp /> : <App />}</Suspense>
  </React.StrictMode>
);
