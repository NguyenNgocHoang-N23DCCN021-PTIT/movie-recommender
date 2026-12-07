import React, { useState } from 'react';
import { X, Sparkles, Check, RotateCcw } from 'lucide-react';
import { api } from '../api/client';
import PosterImage from './PosterImage';

export default function OnboardingModal({ userId, userName, genres, movies, onClose, onSaved }) {
  const [selectedGenres, setSelectedGenres] = useState([]);
  const [selectedMovies, setSelectedMovies] = useState([]);
  const [saving, setSaving] = useState(false);

  const toggleGenre = (g) => {
    setSelectedGenres((prev) => (prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]));
  };

  const toggleMovie = (id) => {
    setSelectedMovies((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      await api.saveOnboarding(userId, selectedGenres, selectedMovies);
      onSaved();
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setSaving(true);
    try {
      await api.resetUser(userId);
      onSaved();
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md">
      <div className="w-full max-w-3xl max-h-[88vh] overflow-y-auto rounded-3xl bg-[#11131e] border border-white/15 p-6 sm:p-8 space-y-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-300 text-xs font-bold mb-2">
              <Sparkles className="w-3.5 h-3.5" /> Giải quyết bài toán Cold-Start
            </span>
            <h2 className="text-2xl font-extrabold text-white">Thiết lập gu điện ảnh cho {userName}</h2>
            <p className="text-xs text-slate-400 mt-1">
              Chọn thể loại và 2–5 bộ phim bạn yêu thích. Mô hình Adaptive Hybrid sẽ học ngay lập tức!
            </p>
          </div>
          <button onClick={onClose} className="p-2 rounded-full bg-white/5 hover:bg-white/15 text-slate-300">
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Step 1: Genres */}
        <div className="space-y-2.5">
          <div className="text-sm font-bold text-slate-200">1. Thể loại bạn yêu thích</div>
          <div className="flex flex-wrap gap-2">
            {genres.map((g) => {
              const active = selectedGenres.includes(g);
              return (
                <button
                  key={g}
                  onClick={() => toggleGenre(g)}
                  className={`px-3.5 py-1.5 rounded-full text-xs font-semibold border transition ${
                    active
                      ? 'bg-rose-600 border-rose-500 text-white shadow-md shadow-rose-600/25'
                      : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                  }`}
                >
                  {active && <Check className="w-3 h-3 inline mr-1" />}
                  {g}
                </button>
              );
            })}
          </div>
        </div>

        {/* Step 2: Pick Movies */}
        <div className="space-y-2.5">
          <div className="text-sm font-bold text-slate-200">
            2. Chọn vài bộ phim bạn từng thích ({selectedMovies.length} đã chọn)
          </div>
          <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5 max-h-64 overflow-y-auto pr-1">
            {movies.slice(0, 24).map((m) => {
              const active = selectedMovies.includes(m.id);
              return (
                <div
                  key={m.id}
                  onClick={() => toggleMovie(m.id)}
                  className={`relative rounded-xl overflow-hidden cursor-pointer border-2 transition ${
                    active ? 'border-rose-500 scale-[0.98]' : 'border-transparent hover:border-white/25'
                  }`}
                >
                  <div className="aspect-[2/3]">
                    <PosterImage movie={m} />
                  </div>
                  {active && (
                    <div className="absolute inset-0 bg-rose-600/35 flex items-center justify-center">
                      <div className="w-7 h-7 rounded-full bg-rose-600 text-white flex items-center justify-center shadow-lg">
                        <Check className="w-4 h-4" />
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-white/10">
          <button
            onClick={handleReset}
            disabled={saving}
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-semibold text-slate-300 transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset về Cold-Start (0 tương tác)
          </button>

          <button
            onClick={handleSave}
            disabled={saving || (selectedGenres.length === 0 && selectedMovies.length === 0)}
            className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 disabled:opacity-50 text-sm font-bold text-white shadow-lg shadow-rose-600/25 transition"
          >
            {saving ? 'Đang cập nhật ML...' : 'Lưu & Cá nhân hóa ngay'}
          </button>
        </div>
      </div>
    </div>
  );
}
