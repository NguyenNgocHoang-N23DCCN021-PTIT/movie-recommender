import React, { useCallback, useEffect, useState } from 'react';
import { Bot, Film, History, LayoutDashboard, LogOut, MessageSquareText, Users } from 'lucide-react';
import { api, getStoredToken, setStoredToken } from '../api/client';
import { adminApi } from './adminApi';
import AdminLogin from './AdminLogin';
import Ai1Page from './Ai1Page';
import LogPage from './LogPage';
import MoviesPage from './MoviesPage';
import OverviewPage from './OverviewPage';
import ReviewsPage from './ReviewsPage';
import UsersPage from './UsersPage';
import { Button, Message } from './ui';

const PAGES = [
  { id: 'overview', label: 'Tổng quan', icon: LayoutDashboard, Component: OverviewPage },
  { id: 'ai1', label: 'Model AI 1', icon: Bot, Component: Ai1Page },
  { id: 'movies', label: 'Phim', icon: Film, Component: MoviesPage },
  { id: 'users', label: 'Người dùng', icon: Users, Component: UsersPage },
  { id: 'reviews', label: 'Bình luận', icon: MessageSquareText, Component: ReviewsPage },
  { id: 'log', label: 'Nhật ký', icon: History, Component: LogPage },
];
const pageFromHash = () => PAGES.find((page) => `#${page.id}` === window.location.hash) || PAGES[0];

/**
 * Trang quản trị. Giao diện này chỉ để tiện dùng: máy chủ kiểm tra quyền ở từng yêu cầu,
 * nên người không có quyền dù mở được trang cũng không đọc hay sửa được gì.
 */
export default function AdminApp() {
  const [admin, setAdmin] = useState(null);
  const [checking, setChecking] = useState(true);
  const [notice, setNotice] = useState('');
  const [page, setPage] = useState(pageFromHash);
  const [toast, setToast] = useState('');

  const checkSession = useCallback(async () => {
    setAdmin(await adminApi.getSession());
    setNotice('');
  }, []);

  useEffect(() => {
    document.title = 'Quản trị CineMind';
    const start = getStoredToken() ? checkSession() : Promise.resolve();
    start
      .catch((err) => {
        if (err.status !== 401 && err.status !== 403) setNotice(err.message);
      })
      .finally(() => setChecking(false));
  }, [checkSession]);

  // Hết phiên hoặc bị thu quyền giữa chừng: quay về màn hình đăng nhập
  useEffect(() => {
    const onApiError = ({ detail }) => {
      if (!detail.path.startsWith('/admin') || (detail.status !== 401 && detail.status !== 403)) return;
      setAdmin((current) => {
        if (current) setNotice('Phiên quản trị đã hết. Bạn đăng nhập lại nhé.');
        return null;
      });
    };
    const onHashChange = () => setPage(pageFromHash());
    window.addEventListener('cinemind-api-error', onApiError);
    window.addEventListener('hashchange', onHashChange);
    return () => {
      window.removeEventListener('cinemind-api-error', onApiError);
      window.removeEventListener('hashchange', onHashChange);
    };
  }, []);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(''), 4000);
    return () => clearTimeout(timer);
  }, [toast]);

  const signOut = async () => {
    await api.logout().catch(() => {});
    setStoredToken('');
    setAdmin(null);
  };

  if (checking) return null;
  if (!admin) return <AdminLogin notice={notice} onSignedIn={checkSession} />;

  const { Component } = page;
  return (
    <div className="min-h-screen md:flex">
      <aside className="md:w-60 md:h-screen md:sticky md:top-0 shrink-0 bg-surface border-b md:border-b-0 md:border-r border-white/10 p-4 md:flex md:flex-col gap-6">
        <div className="font-extrabold text-lg text-white mb-3 md:mb-0">Quản trị CineMind</div>
        <nav className="flex md:flex-col gap-1 overflow-x-auto">
          {PAGES.map(({ id, label, icon: Icon }) => (
            <a
              key={id}
              href={`#${id}`}
              aria-current={page.id === id ? 'page' : undefined}
              className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-semibold whitespace-nowrap transition ${
                page.id === id ? 'bg-rose-600 text-white' : 'text-slate-300 hover:bg-white/5'
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              {label}
            </a>
          ))}
        </nav>
        <div className="md:mt-auto pt-3 flex md:flex-col items-center md:items-stretch justify-between gap-2 text-sm">
          <span className="text-slate-400 truncate">{admin.display_name}</span>
          <a href="/" className="text-slate-300 hover:text-white">
            Về trang xem phim
          </a>
          <Button onClick={signOut}>
            <LogOut className="w-4 h-4" /> Đăng xuất
          </Button>
        </div>
      </aside>

      <main className="flex-1 min-w-0 p-4 sm:p-8 max-w-6xl">
        <Component onNotify={setToast} onNavigate={(id) => (window.location.hash = id)} />
      </main>

      <div className="fixed bottom-6 left-1/2 -translate-x-1/2 z-[60] rounded-lg bg-obsidian">
        <Message tone="success">{toast}</Message>
      </div>
    </div>
  );
}
