import React from 'react';
import { Sparkles, FlaskConical, Compass, MessageSquareText, UserCheck, SlidersHorizontal } from 'lucide-react';

export default function Navbar({
  activeTab,
  setActiveTab,
  users,
  activeUserId,
  onSelectUser,
  onOpenOnboarding,
  onToggleChat,
}) {
  return (
    <header className="sticky top-0 z-40 glass-panel border-b border-white/10">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        {/* Brand */}
        <div
          onClick={() => setActiveTab('discover')}
          className="flex items-center gap-2.5 cursor-pointer group"
        >
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-rose-600 to-violet-600 flex items-center justify-center shadow-lg shadow-rose-600/30 group-hover:scale-105 transition">
            <Sparkles className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="font-extrabold text-lg tracking-tight leading-none flex items-center gap-1.5">
              <span>CineMind</span>
              <span className="text-rose-500">AI</span>
            </div>
            <div className="text-[10px] text-slate-400 font-medium tracking-wide">
              HYBRID ML • NLP VIỆT • RAG LLM
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="hidden md:flex items-center bg-white/5 p-1 rounded-xl border border-white/10">
          <button
            onClick={() => setActiveTab('discover')}
            className={`flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-semibold transition ${
              activeTab === 'discover'
                ? 'bg-rose-600 text-white shadow-md shadow-rose-600/25'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Compass className="w-4 h-4" />
            Khám phá & Gợi ý
          </button>
          <button
            onClick={() => setActiveTab('lab')}
            className={`flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-semibold transition ${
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
        <div className="flex items-center gap-2.5">
          {/* Demo User Switcher */}
          <div className="flex items-center gap-1.5 bg-white/5 border border-white/10 rounded-xl px-2.5 py-1.5">
            <UserCheck className="w-4 h-4 text-rose-400 shrink-0" />
            <select
              value={activeUserId}
              onChange={(e) => onSelectUser(Number(e.target.value))}
              className="bg-transparent text-xs sm:text-sm font-medium text-slate-100 focus:outline-none cursor-pointer max-w-[170px] sm:max-w-[230px]"
              title="Chuyển hồ sơ người dùng để thử nghiệm cá nhân hóa & Cold-Start"
            >
              {users.map((u) => (
                <option key={u.id} value={u.id} className="bg-[#12141f] text-slate-100">
                  {u.display_name} ({u.rating_count}★)
                </option>
              ))}
            </select>
          </div>

          <button
            onClick={onOpenOnboarding}
            className="hidden sm:flex items-center gap-1.5 px-3 py-2 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-semibold text-slate-200 transition"
            title="Chọn sở thích ban đầu (Cold-Start Onboarding)"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-amber-400" />
            Gu phim
          </button>

          <button
            onClick={onToggleChat}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 text-xs sm:text-sm font-semibold text-white shadow-lg shadow-rose-600/25 transition"
          >
            <MessageSquareText className="w-4 h-4" />
            <span className="hidden sm:inline">Trợ lý AI</span>
          </button>
        </div>
      </div>

      {/* Mobile Tabs */}
      <div className="flex md:hidden border-t border-white/10 px-4 py-2 gap-2">
        <button
          onClick={() => setActiveTab('discover')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold ${
            activeTab === 'discover' ? 'bg-rose-600 text-white' : 'bg-white/5 text-slate-300'
          }`}
        >
          Khám phá & Gợi ý
        </button>
        <button
          onClick={() => setActiveTab('lab')}
          className={`flex-1 py-1.5 rounded-lg text-xs font-semibold ${
            activeTab === 'lab' ? 'bg-violet-600 text-white' : 'bg-white/5 text-slate-300'
          }`}
        >
          Phòng Lab ML & NLP
        </button>
      </div>
    </header>
  );
}
