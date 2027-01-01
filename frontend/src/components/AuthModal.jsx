import React, { useState } from 'react';
import { X, LogIn, UserPlus, Sparkles, UserCheck, ShieldCheck } from 'lucide-react';
import { api, setStoredToken } from '../api/client';

export default function AuthModal({ isOpen, onClose, demoUsers, activeUserId, onAuthSuccess }) {
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  if (!isOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const res =
        mode === 'register'
          ? await api.register(username.trim(), password, displayName.trim())
          : await api.login(username.trim(), password);
      setStoredToken(res.token);
      onAuthSuccess(res.user, true, Boolean(res.needs_onboarding));
      onClose();
    } catch (err) {
      setError(err.message || 'Đăng nhập thất bại, vui lòng thử lại.');
    } finally {
      setLoading(false);
    }
  };

  const handleQuickDemo = async (uid) => {
    setError('');
    setLoading(true);
    try {
      const res = await api.demoLogin(uid);
      setStoredToken(res.token);
      onAuthSuccess(res.user, true, Boolean(res.needs_onboarding));
      onClose();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md">
      <div className="w-full max-w-lg rounded-3xl bg-[#11131e] border border-white/15 p-6 sm:p-8 shadow-2xl space-y-6 relative max-h-[92vh] overflow-y-auto">
        <button
          onClick={onClose}
          className="absolute top-5 right-5 p-2 rounded-full bg-white/5 hover:bg-white/15 text-slate-300 transition"
        >
          <X className="w-5 h-5" />
        </button>

        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-rose-500/15 border border-rose-500/30 text-rose-300 text-xs font-bold">
            <Sparkles className="w-3.5 h-3.5" /> Tài khoản CineMind AI
          </div>
          <h2 className="text-2xl font-extrabold text-white">
            {mode === 'login' ? 'Đăng nhập để cá nhân hóa' : 'Tạo tài khoản mới'}
          </h2>
          <p className="text-xs text-slate-400">
            {mode === 'register'
              ? 'Tài khoản mới (0 lịch sử) sẽ được AI hỏi vài câu ngắn để gợi ý ngay ≥ 10 phim đúng gu — hoặc bạn có thể bấm Bỏ qua.'
              : 'Đăng nhập để lưu lịch sử đánh giá, bình luận tiếng Việt và bộ lọc đề xuất hôm nay của riêng bạn.'}
          </p>
        </div>

        {/* Mode Switch */}
        <div className="grid grid-cols-2 bg-white/5 p-1 rounded-xl border border-white/10">
          <button
            type="button"
            onClick={() => {
              setMode('login');
              setError('');
            }}
            className={`py-2 rounded-lg text-xs font-bold flex items-center justify-center gap-1.5 transition ${
              mode === 'login' ? 'bg-rose-600 text-white shadow' : 'text-slate-300 hover:text-white'
            }`}
          >
            <LogIn className="w-3.5 h-3.5" /> Đăng nhập
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('register');
              setError('');
            }}
            className={`py-2 rounded-lg text-xs font-bold flex items-center justify-center gap-1.5 transition ${
              mode === 'register' ? 'bg-violet-600 text-white shadow' : 'text-slate-300 hover:text-white'
            }`}
          >
            <UserPlus className="w-3.5 h-3.5" /> Đăng ký mới
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3.5">
          {mode === 'register' && (
            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Tên hiển thị</label>
              <input
                type="text"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="VD: Nguyễn Ngọc Hoàng"
                className="w-full px-4 py-2.5 rounded-xl bg-[#090a0f] border border-white/15 text-sm text-white focus:outline-none focus:border-violet-500"
              />
            </div>
          )}

          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-1">Tên đăng nhập (username)</label>
            <input
              type="text"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="VD: hoang_ptit (viết liền, không dấu)"
              className="w-full px-4 py-2.5 rounded-xl bg-[#090a0f] border border-white/15 text-sm text-white focus:outline-none focus:border-rose-500"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-1">Mật khẩu</label>
            <input
              type="password"
              required
              minLength={mode === 'register' ? 8 : 1}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === 'register' ? 'Tối thiểu 8 ký tự' : 'Mật khẩu'}
              className="w-full px-4 py-2.5 rounded-xl bg-[#090a0f] border border-white/15 text-sm text-white focus:outline-none focus:border-rose-500"
            />
          </div>

          {error && (
            <div className="p-3 rounded-xl bg-rose-500/15 border border-rose-500/35 text-xs text-rose-200">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full py-3 rounded-xl bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 disabled:opacity-50 text-sm font-bold text-white shadow-lg shadow-rose-600/25 transition"
          >
            {loading ? 'Đang xử lý...' : mode === 'login' ? 'Đăng nhập ngay' : 'Tạo tài khoản & Bắt đầu'}
          </button>
        </form>

        {/* Quick Demo Accounts */}
        <div className="pt-4 border-t border-white/10 space-y-2.5">
          <div className="text-xs font-bold text-slate-300 flex items-center gap-1.5">
            <UserCheck className="w-4 h-4 text-amber-400" />
            Hoặc dùng nhanh 1-click tài khoản Demo (để thử User cũ vs User mới Cold-Start):
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {(demoUsers || []).map((u) => {
              const isCurrent = u.id === activeUserId;
              return (
                <button
                  key={u.id}
                  type="button"
                  disabled={loading}
                  onClick={() => handleQuickDemo(u.id)}
                  className={`p-2.5 rounded-xl border text-left transition flex items-center justify-between gap-2 ${
                    isCurrent
                      ? 'bg-rose-500/15 border-rose-500/50 text-white'
                      : 'bg-white/5 hover:bg-white/10 border-white/10 text-slate-200'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="text-xs font-bold truncate">{u.display_name.split('(')[0].trim()}</div>
                    <div className="text-[10px] text-slate-400 truncate">
                      {u.rating_count > 0 ? `User cũ • ${u.rating_count} đánh giá` : 'User mới • Cold-Start (0★)'}
                    </div>
                  </div>
                  {isCurrent && <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
