import React, { useCallback, useEffect, useState } from 'react';
import { adminApi } from './adminApi';
import { formatNumber } from './format';
import { LogEntry } from './LogPage';
import { Button, Message, PageHeader } from './ui';

const REFRESH_MS = 10000;

function StatCard({ label, value, details, onClick }) {
  return (
    <button type="button" onClick={onClick} className="p-5 rounded-xl bg-surface border border-white/10 hover:border-white/25 text-left transition">
      <div className="text-sm text-slate-400">{label}</div>
      <div className="text-3xl font-extrabold text-white mt-1">{formatNumber(value)}</div>
      <div className="text-sm text-slate-400 mt-1">{details}</div>
    </button>
  );
}

export default function OverviewPage({ onNavigate }) {
  const [overview, setOverview] = useState(null);
  const [recentLog, setRecentLog] = useState([]);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    try {
      const [found, log] = await Promise.all([adminApi.getOverview(), adminApi.getLog({ limit: 5 })]);
      setOverview(found);
      setRecentLog(log.entries);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    load();
    const timer = setInterval(load, REFRESH_MS);
    return () => clearInterval(timer);
  }, [load]);

  const { movies, users, activity } = overview || {};
  return (
    <div className="space-y-8">
      <PageHeader title="Tổng quan" />
      <Message>{error}</Message>
      {overview && (
        <>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard label="Phim đang hiện" value={movies.visible} details={`${formatNumber(movies.hidden)} phim đang ẩn`} onClick={() => onNavigate('movies')} />
            <StatCard
              label="Người đã đăng ký"
              value={users.registered}
              details={`${formatNumber(users.locked)} tài khoản đang bị khóa`}
              onClick={() => onNavigate('users')}
            />
            <StatCard
              label="Bình luận"
              value={activity.reviews}
              details={`${formatNumber(activity.negative_reviews)} bình luận chê phim`}
              onClick={() => onNavigate('reviews')}
            />
            <StatCard label="Lượt chấm sao" value={activity.ratings} details="Gồm cả dữ liệu mẫu" onClick={() => onNavigate('reviews')} />
          </div>

          <section className="p-5 rounded-xl bg-surface border border-white/10 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="font-bold text-white">Model AI 1</h2>
              <p className="text-sm text-slate-300 mt-1">Xem AI 1 xử lý từng câu hỏi qua những bước nào, và chọn mô hình đang chạy.</p>
            </div>
            <Button variant="primary" onClick={() => onNavigate('ai1')}>
              Xem AI 1 xử lý
            </Button>
          </section>

          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="font-bold text-white">Thao tác gần đây</h2>
              <Button onClick={() => onNavigate('log')}>Xem nhật ký</Button>
            </div>
            {recentLog.length ? (
              <ul className="rounded-xl border border-white/10 divide-y divide-white/10 bg-surface">
                {recentLog.map((entry) => (
                  <li key={entry.id} className="p-4">
                    <LogEntry entry={entry} />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-slate-400">Chưa có thao tác nào.</p>
            )}
          </section>
        </>
      )}
    </div>
  );
}
