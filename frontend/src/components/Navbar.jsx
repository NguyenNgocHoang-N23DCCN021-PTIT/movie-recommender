import React from 'react';
import {
  Sparkles,
  FlaskConical,
  Compass,
  Trophy,
  MessageSquareText,
  LogIn,
  LogOut,
  SlidersHorizontal,
  UserCircle2,
} from 'lucide-react';

export default function Navbar({
  activeTab,
  setActiveTab,
  currentUser,
  isAuthenticated,
  onOpenAuth,
  onLogout,
  onOpenOnboarding,
  onToggleChat,
}) {
  return (
    <header className="sticky top-0 z-40 glass-panel border-b border-white/10">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
        {/* Brand */}
        <div
          onClick={() => setActiveTab('discover')}
          className="flex items-center gap-2.5 cursor-pointer group shrink-0"
        >
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-rose-600 to-violet-600 flex items-center justify-center shadow-lg shadow-rose-600/30 group-hover:scale-105 transition">
            <Sparkles className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="font-extrabold text-lg tracking-tight leading-none flex items-center gap-1">
              <span>CineMind</span>
              <span className="text-rose-500">AI</span>
            </div>
            <div className="text-[10px] text-slate-400 font-medium tracking-wide hidden sm:block">
              HYBRID ML • NLP VIỆT • BOX OFFICE
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="hidden lg:flex items-center bg-white/5 p-1 rounded-xl border border-white/10">
          <button
            onClick={() => setActiveTab('discover')}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-sm font-semibold transition ${
              activeTab === 'discover'
                ? 'bg-rose-600 text-white shadow-md shadow-rose-600/25'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Compass className="w-4 h-4" />
            Trang chủ & Đề xuất
          </button>
          <button
            onClick={() => setActiveTab('charts')}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-sm font-semibold transition ${
              activeTab === 'charts'
                ? 'bg-amber-600 text-white shadow-md shadow-amber-600/25'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Trophy className="w-4 h-4" />
            Bảng Xếp Hạng
          </button>
          <button
            onClick={() => setActiveTab('lab')}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-sm font-semibold transition ${
              activeTab === 'lab'
                ? 'bg-violet-600 text-white shadow-md shadow-violet-600/25'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <FlaskConical className="w-4 h-4" />
            Phòng Lab ML & NLP
          </button>
        </nav>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          {/* Current Account / Auth Trigger */}
          {currentUser ? (
            <div className="flex items-center gap-1.5">
              <button
                onClick={onOpenAuth}
                className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 transition max-w-[200px]"
                title="Đổi tài khoản hoặc Đăng ký tài khoản mới"
              >
                <div className="w-6 h-6 rounded-full bg-gradient-to-br from-rose-500 to-amber-500 flex items-center justify-center text-[11px] font-extrabold text-white shrink-0">
                  {(currentUser.display_name || currentUser.username || 'U')[0].toUpperCase()}
                </div>
                <div className="text-left min-w-0 hidden sm:block">
                  <div className="text-xs font-bold text-white truncate leading-tight">
                    {currentUser.display_name.split('(')[0].trim()}
                  </div>
                  <div className="text-[10px] text-slate-400 leading-tight">
                    {currentUser.rating_count || 0}★ • {isAuthenticated ? 'Đã đăng nhập' : 'Demo'}
                  </div>
                </div>
              </button>

              {isAuthenticated && (
                <button
                  onClick={onLogout}
                  className="p-2 rounded-xl bg-white/5 hover:bg-rose-600/20 border border-white/10 text-slate-300 hover:text-rose-300 transition"
                  title="Đăng xuất"
                >
                  <LogOut className="w-4 h-4" />
                </button>
              )}
            </div>
          ) : (
            <button
              onClick={onOpenAuth}
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-xs sm:text-sm font-bold text-white transition"
            >
              <LogIn className="w-4 h-4 text-rose-400" />
              Đăng nhập
            </button>
          )}

          {!isAuthenticated && (
            <button
              onClick={onOpenAuth}
              className="hidden sm:flex items-center gap-1.5 px-3 py-2 rounded-xl bg-rose-600/15 hover:bg-rose-600/25 border border-rose-500/35 text-xs font-bold text-rose-300 transition"
              title="Đăng nhập / Tạo tài khoản mới"
            >
              <UserCircle2 className="w-3.5 h-3.5" />
              Đăng nhập / ĐK
            </button>
          )}

          <button
            onClick={onOpenOnboarding}
            className="hidden md:flex items-center gap-1.5 px-3 py-2 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-semibold text-slate-200 transition"
            title="Khảo sát gu phim (Cold-Start Onboarding)"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-amber-400" />
            Khảo sát gu
          </button>

          <button
            onClick={onToggleChat}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 text-xs sm:text-sm font-semibold text-white shadow-lg shadow-rose-600/25 transition shrink-0"
          >
            <MessageSquareText className="w-4 h-4" />
            <span className="hidden sm:inline">Trợ lý AI</span>
          </button>
        </div>
      </div>

      {/* Mobile / Tablet Tabs */}
      <div className="flex lg:hidden border-t border-white/10 px-4 py-2 gap-2">
        <button
          onClick={() => setActiveTab('discover')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold ${
            activeTab === 'discover' ? 'bg-rose-600 text-white' : 'bg-white/5 text-slate-300'
          }`}
        >
          Trang chủ
        </button>
        <button
          onClick={() => setActiveTab('charts')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold ${
            activeTab === 'charts' ? 'bg-amber-600 text-white' : 'bg-white/5 text-slate-300'
          }`}
        >
          Bảng Xếp Hạng
        </button>
        <button
          onClick={() => setActiveTab('lab')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold ${
            activeTab === 'lab' ? 'bg-violet-600 text-white' : 'bg-white/5 text-slate-300'
          }`}
        >
          Lab ML & NLP
        </button>
      </div>
    </header>
  );
}
