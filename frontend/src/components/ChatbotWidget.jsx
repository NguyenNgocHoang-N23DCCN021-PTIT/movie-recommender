import React, { useState, useRef, useEffect } from 'react';
import { X, Send, Sparkles, Bot, Settings, Cpu, ShieldAlert, RefreshCw, ThumbsUp, ThumbsDown } from 'lucide-react';
import { api } from '../api/client';
import PosterImage from './PosterImage';

const QUICK_CHATS = [
  'Tối nay trời mưa hơi buồn, gợi ý phim chữa lành nhẹ nhàng, không kinh dị nhé',
  'Mình thích phim hack não kiểu Inception, có phim nào tương tự không?',
  'Gợi ý phim Việt Nam hay về gia đình để xem cuối tuần',
];

export default function ChatbotWidget({ isOpen, onClose, userId, onOpenMovie, onProfileSynced }) {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        'Xin chào! Mình là **CineMind Concierge** — trợ lý điện ảnh chạy **Ollama Local LLM (100% nội bộ trên máy)** kết hợp **RAG + Hybrid ML (EASE^R & LightGCN) + NLP Tiếng Việt**.\n\nHãy kể cho mình tâm trạng hôm nay hoặc thể loại bạn muốn xem (hoặc muốn tránh), mình sẽ tư vấn phim chuẩn gu nhất cho bạn!',
      mode: 'ready',
      movies: [],
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState(null);
  const [selectedModel, setSelectedModel] = useState(
    () => localStorage.getItem('cinemind_ollama_model') || 'qwen2.5:3b'
  );
  const bottomRef = useRef(null);

  const refreshOllamaStatus = () => {
    api
      .getOllamaStatus()
      .then((st) => {
        setOllamaStatus(st);
        const saved = localStorage.getItem('cinemind_ollama_model');
        if (!saved && st?.default_model) {
          setSelectedModel(st.default_model);
        }
      })
      .catch(() => setOllamaStatus({ online: false, available_models: [], default_model: 'qwen2.5:3b' }));
  };

  useEffect(() => {
    if (isOpen) refreshOllamaStatus();
  }, [isOpen]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  if (!isOpen) return null;

  const chooseModel = (val) => {
    setSelectedModel(val);
    localStorage.setItem('cinemind_ollama_model', val);
  };

  const sendMessage = async (textToSend) => {
    const text = (textToSend || input).trim();
    if (!text || loading) return;

    const userMsg = { role: 'user', content: text };
    const nextHistory = messages
      .filter((m) => m.mode !== 'ready')
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setLoading(true);

    try {
      const res = await api.chat(userId, text, nextHistory, selectedModel || null);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: res.reply,
          mode: res.mode,
          llmNote: res.llm_note,
          nlp: res.nlp_analysis,
          filteredOut: res.filtered_out_by_negation,
          profileUpdated: res.profile_updated,
          memoriesUsed: res.episodic_memories_used || 0,
          sourcePrompt: text,
          feedbackVote: 0,
          feedbackNote: '',
          suggestedReplies: res.suggested_replies || [],
          movies: res.recommended_movies || [],
        },
      ]);
      if (res.profile_updated && onProfileSynced) {
        onProfileSynced(res.synced_signals);
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Xin lỗi, kết nối tới máy chủ gặp sự cố: ${err.message}`,
          mode: 'error',
          movies: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleFeedback = async (msgIdx, vote) => {
    const target = messages[msgIdx];
    if (!target || target.feedbackVote === vote) return;
    try {
      const res = await api.sendChatFeedback({
        userId,
        prompt: target.sourcePrompt || 'Hội thoại CineMind AI',
        response: target.content,
        ratingVote: vote,
        targetType: 'chat',
      });
      setMessages((prev) =>
        prev.map((m, i) =>
          i === msgIdx ? { ...m, feedbackVote: vote, feedbackNote: res.message } : m
        )
      );
    } catch {
      // ignore transient errors
    }
  };

  const modelChoices =
    ollamaStatus?.available_models?.length > 0
      ? ollamaStatus.available_models
      : [selectedModel || 'qwen2.5:3b'];

  return (
    <div className="fixed inset-y-0 right-0 z-50 w-full sm:w-[440px] bg-[#0e101a] border-l border-white/15 shadow-2xl flex flex-col">
      {/* Header */}
      <div className="p-4 border-b border-white/10 flex items-center justify-between bg-[#131624]">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-rose-600 to-violet-600 flex items-center justify-center">
            <Bot className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="font-bold text-sm text-white flex items-center gap-1.5">
              CineMind AI Chatbot
              <span
                className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${
                  ollamaStatus?.online
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-amber-500/20 text-amber-300'
                }`}
              >
                {ollamaStatus?.online ? 'Ollama Local' : 'Local RAG'}
              </span>
            </div>
            <div className="text-[11px] text-slate-400">
              {ollamaStatus?.online
                ? `Model tự chủ trên máy: ${selectedModel}`
                : 'Ollama đang tắt — dùng Local RAG Grounded'}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setShowSettings((s) => !s)}
            className={`p-2 rounded-lg transition ${
              showSettings ? 'bg-violet-600 text-white' : 'text-slate-400 hover:bg-white/10 hover:text-white'
            }`}
            title="Chọn mô hình Ollama Local LLM"
          >
            <Settings className="w-4 h-4" />
          </button>
          <button
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:bg-white/10 hover:text-white transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Local Ollama Model Selector Drawer */}
      {showSettings && (
        <div className="p-3.5 bg-violet-950/30 border-b border-violet-500/20 space-y-2.5">
          <div className="flex items-center justify-between">
            <div className="text-xs font-bold text-violet-300 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5" />
              Mô hình Ollama Local LLM (Không cần API Key)
            </div>
            <button
              type="button"
              onClick={refreshOllamaStatus}
              className="text-[11px] text-slate-300 hover:text-white inline-flex items-center gap-1"
              title="Kiểm tra lại Ollama"
            >
              <RefreshCw className="w-3 h-3" /> Làm mới
            </button>
          </div>
          <select
            value={selectedModel}
            onChange={(e) => chooseModel(e.target.value)}
            className="w-full px-3 py-2 rounded-xl bg-black/50 border border-white/15 text-xs text-white focus:outline-none focus:border-violet-400"
          >
            {modelChoices.map((m) => (
              <option key={m} value={m} className="bg-[#11131e]">
                {m}
              </option>
            ))}
          </select>
          <div className="text-[11px] text-slate-400">
            Trạng thái:{' '}
            <strong className={ollamaStatus?.online ? 'text-emerald-400' : 'text-amber-400'}>
              {ollamaStatus?.online
                ? `Online (${ollamaStatus.available_models?.length || 0} model sẵn sàng)`
                : 'Offline (Chạy `ollama serve` để bật LLM nội bộ)'}
            </strong>
          </div>
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((msg, idx) => (
          <div key={idx} className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
            <div
              className={`max-w-[92%] rounded-2xl px-4 py-3 text-xs sm:text-sm leading-relaxed whitespace-pre-line ${
                msg.role === 'user'
                  ? 'bg-gradient-to-r from-rose-600 to-violet-600 text-white rounded-br-sm'
                  : 'bg-[#171a29] border border-white/10 text-slate-200 rounded-bl-sm'
              }`}
            >
              {msg.content}

              {msg.nlp?.excluded_genres?.length > 0 && (
                <div className="mt-2 pt-2 border-t border-white/10 text-[11px] text-rose-300 flex items-center gap-1">
                  <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                  NLP đã loại trừ: {msg.nlp.excluded_genres.join(', ')} ({msg.filteredOut} phim)
                </div>
              )}

              {msg.profileUpdated && (
                <div className="mt-1.5 text-[11px] text-emerald-300 font-medium">
                  🔄 Đã đồng bộ gu từ cuộc chat sang Model 2 (Trang chủ Web đã cập nhật!)
                </div>
              )}

              {msg.mode && msg.mode !== 'ready' && msg.role === 'assistant' && (
                <div className="mt-2 pt-2 border-t border-white/10 flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500">
                  <span>
                    Engine: {msg.mode}
                    {msg.memoriesUsed > 0 ? ` • 🧠 ${msg.memoriesUsed} ký ức 👍` : ''}
                    {msg.llmNote ? ` (${msg.llmNote})` : ''}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleFeedback(idx, 1)}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border transition ${
                        msg.feedbackVote === 1
                          ? 'bg-emerald-500/25 border-emerald-400 text-emerald-300 font-bold'
                          : 'bg-white/5 border-white/10 text-slate-400 hover:text-emerald-300'
                      }`}
                      title="Hữu ích — lưu vào Bộ nhớ Episodic Memory cho Model 1"
                    >
                      <ThumbsUp className="w-3 h-3" /> Đúng ý
                    </button>
                    <button
                      type="button"
                      onClick={() => handleFeedback(idx, -1)}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border transition ${
                        msg.feedbackVote === -1
                          ? 'bg-rose-500/25 border-rose-400 text-rose-300 font-bold'
                          : 'bg-white/5 border-white/10 text-slate-400 hover:text-rose-300'
                      }`}
                      title="Chưa đúng ý — ghi nhận vào tập DPO để cải thiện Model 1"
                    >
                      <ThumbsDown className="w-3 h-3" /> Chưa ổn
                    </button>
                  </div>
                </div>
              )}

              {msg.feedbackNote && (
                <div className="mt-1 text-[10px] text-emerald-300">{msg.feedbackNote}</div>
              )}
            </div>

            {/* Quick Follow-up Replies when Chatbot asks clarifying questions */}
            {msg.suggestedReplies?.length > 0 && idx === messages.length - 1 && !loading && (
              <div className="mt-2 flex flex-wrap gap-1.5 max-w-[95%]">
                {msg.suggestedReplies.map((sr) => (
                  <button
                    key={sr}
                    type="button"
                    onClick={() => sendMessage(sr)}
                    className="text-[11px] px-3 py-1.5 rounded-full bg-violet-500/15 hover:bg-violet-500/30 border border-violet-400/35 text-violet-200 font-medium transition text-left"
                  >
                    {sr}
                  </button>
                ))}
              </div>
            )}

            {/* Grounded Clickable Movie Cards */}
            {msg.movies?.length > 0 && (
              <div className="mt-2.5 w-full space-y-2">
                {msg.movies.map((m) => (
                  <div
                    key={m.id}
                    onClick={() => onOpenMovie(m.id)}
                    className="flex items-center gap-3 p-2 rounded-xl bg-[#141724] hover:bg-[#1c2033] border border-white/10 hover:border-rose-500/40 cursor-pointer transition"
                  >
                    <div className="w-11 h-16 rounded-lg overflow-hidden shrink-0">
                      <PosterImage movie={m} />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="font-bold text-xs text-white truncate">{m.title_vi}</div>
                      <div className="text-[10px] text-slate-400">
                        {m.year} • {m.genres.slice(0, 2).join(', ')}
                      </div>
                      <div className="mt-1 flex items-center gap-2">
                        <span className="text-[10px] font-bold text-emerald-400">
                          ✦ {m.match_percent}% khớp
                        </span>
                        <span className="text-[10px] text-amber-400">★ {m.vote_average}</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="inline-flex items-center gap-2 px-4 py-2.5 rounded-2xl bg-[#171a29] border border-white/10 text-xs text-slate-300">
            <Sparkles className="w-4 h-4 text-rose-400 animate-spin" />
            Đang suy luận bằng Ollama Local ({selectedModel}) & RAG...
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Quick Prompts */}
      <div className="px-4 py-2 flex gap-1.5 overflow-x-auto border-t border-white/5 bg-[#10121d]">
        {QUICK_CHATS.map((q) => (
          <button
            key={q}
            onClick={() => sendMessage(q)}
            className="shrink-0 text-[11px] px-2.5 py-1 rounded-full bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 max-w-[230px] truncate"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          sendMessage();
        }}
        className="p-3.5 border-t border-white/10 bg-[#131624] flex gap-2"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Hỏi CineMind AI bằng tiếng Việt..."
          className="flex-1 px-4 py-2.5 rounded-xl bg-[#090a0f] border border-white/15 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-rose-500"
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="p-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white transition"
        >
          <Send className="w-4 h-4" />
        </button>
      </form>
    </div>
  );
}
