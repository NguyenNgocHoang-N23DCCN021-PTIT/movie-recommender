import React, { useState, useRef, useEffect } from 'react';
import { X, Send, Sparkles, Bot, Settings, Cpu, ShieldAlert, RefreshCw, ThumbsUp, ThumbsDown, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import ChatHistoryBar from './ChatHistoryBar';
import PosterImage from './PosterImage';

const QUICK_CHATS = [
  'Tối nay trời mưa hơi buồn, gợi ý phim chữa lành nhẹ nhàng, không kinh dị nhé',
  'Mình thích phim hack não kiểu Inception, có phim nào tương tự không?',
  'Gợi ý phim Việt Nam hay về gia đình để xem cuối tuần',
];

const WELCOME = {
  role: 'assistant',
  content: 'Xin chào! Mình là trợ lý CineMind. Bạn muốn xem phim gì hôm nay?',
  mode: 'ready',
  movies: [],
};
const MAX_SAVED_TURNS = 100; // máy chủ nhận tối đa chừng này lượt một lần

// Một lượt gồm câu hỏi và câu trả lời, cùng turnKey. Lượt đã lưu trên máy chủ có thêm turnId
const fromSavedTurn = (turn) => {
  const turnKey = `saved-${turn.id}`;
  return [
    { role: 'user', content: turn.prompt, turnKey },
    { role: 'assistant', content: turn.response, turnKey, turnId: turn.id, movies: turn.movies },
  ];
};

const toSavedTurn = (msg) => ({
  prompt: msg.sourcePrompt,
  response: msg.content.slice(0, 4000),
  movies: msg.movies.map((m) => ({ id: m.id, match_percent: m.match_percent })),
});

export default function ChatbotWidget({ isOpen, onClose, userId, canSave, onOpenMovie, onProfileSynced }) {
  const [messages, setMessages] = useState([WELCOME]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [historyId, setHistoryId] = useState(null); // có giá trị nghĩa là đoạn chat đang được lưu
  const [historyState, setHistoryState] = useState('unread'); // 'unread' | 'reading' | 'read'
  const [updatingHistory, setUpdatingHistory] = useState(false);
  const nextTurnKey = useRef(1);
  const busy = loading || updatingHistory || historyState === 'reading';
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
        if (st?.default_model && !st.available_models?.includes(saved)) {
          setSelectedModel(st.default_model);
        }
      })
      .catch(() => setOllamaStatus({ online: false, available_models: [], default_model: 'qwen2.5:3b' }));
  };

  useEffect(() => {
    if (isOpen) refreshOllamaStatus();
  }, [isOpen]);

  // Chủ tài khoản mở khung chat lần đầu: hiện lại đoạn đã lưu. Đọc lỗi thì lần mở sau thử lại
  useEffect(() => {
    if (!isOpen || !canSave || historyState === 'read') return undefined;
    let active = true;
    setHistoryState('reading');
    api
      .getChatHistory(userId)
      .then((res) => {
        if (!active) return;
        setHistoryId(res.history_id);
        setMessages((prev) => [WELCOME, ...res.turns.flatMap(fromSavedTurn), ...prev.slice(1)]);
        setHistoryState('read');
      })
      .catch(() => active && setHistoryState('unread'));
    return () => {
      active = false;
    };
    // historyState không nằm trong danh sách: chính effect này đổi nó
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, canSave, userId]);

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
    if (!text || busy) return;

    const turnKey = nextTurnKey.current++;
    const userMsg = { role: 'user', content: text, turnKey };
    const nextHistory = messages
      .filter((m) => m.mode !== 'ready')
      .map((m) => ({ role: m.role, content: (m.content || '').slice(0, 4000) }))
      .slice(-12); // backend chỉ dùng vài lượt gần nhất

    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setLoading(true);

    try {
      const res = await api.chat(userId, text, nextHistory, selectedModel || null, historyId);
      if (historyId) setHistoryId(res.history_id);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: res.reply,
          turnKey,
          turnId: res.turn_id,
          notSaved: Boolean(historyId) && !res.history_saved,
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
      if ((res.home_updated || res.profile_updated) && onProfileSynced) {
        onProfileSynced(res.synced_signals);
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Xin lỗi, kết nối tới máy chủ gặp sự cố: ${err.message}`,
          turnKey,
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
    // Bấm 👍 là đồng ý lưu cả đoạn đang mở. Lần trước lưu lỗi thì bấm lại để thử tiếp
    const agreesToSave = vote === 1 && canSave && !historyId;
    if (!target || busy || (target.feedbackVote === vote && !agreesToSave)) return;
    const updateTarget = (changes) => setMessages((prev) => prev.map((m, i) => (i === msgIdx ? { ...m, ...changes } : m)));
    setUpdatingHistory(true);
    try {
      if (target.feedbackVote !== vote) {
        const res = await api.sendChatFeedback({
          userId,
          prompt: target.sourcePrompt || 'Hội thoại CineMind AI',
          response: target.content.slice(0, 2000), // máy chủ nhận tối đa 2000 ký tự
          ratingVote: vote,
          targetType: 'chat',
        });
        const thanks = vote === 1 ? 'Cảm ơn bạn, trợ lý sẽ nhớ kiểu trả lời này.' : 'Cảm ơn góp ý của bạn.';
        updateTarget({ feedbackVote: vote, feedbackId: res.feedback?.id, feedbackNote: res.feedback ? thanks : res.message });
      }
      if (agreesToSave) {
        await saveConversation();
        updateTarget({ feedbackNote: 'Đã lưu đoạn chat. Lần sau đăng nhập, bạn sẽ thấy lại ở đây.' });
      }
    } catch {
      updateTarget({ feedbackNote: 'Chưa lưu được, bạn bấm lại giúp mình nhé.' });
    } finally {
      setUpdatingHistory(false);
    }
  };

  const saveConversation = async () => {
    const answers = messages.filter((m) => m.role === 'assistant' && m.sourcePrompt).slice(-MAX_SAVED_TURNS);
    const res = await api.saveChatHistory(userId, answers.map(toSavedTurn));
    const turnIds = new Map(answers.map((m, i) => [m.turnKey, res.turn_ids[i]]));
    setMessages((prev) =>
      prev.map((m) => (m.role === 'assistant' && turnIds.has(m.turnKey) ? { ...m, turnId: turnIds.get(m.turnKey) } : m))
    );
    setHistoryId(res.history_id);
  };

  // Xóa ở máy chủ trước, xong mới bỏ khỏi màn hình. Lỗi đã hiện bằng thông báo đỏ và đoạn chat giữ nguyên
  const deleteTurn = async (msg) => {
    if (busy) return;
    setUpdatingHistory(true);
    try {
      if (msg.turnId) setHistoryId((await api.deleteChatTurn(userId, msg.turnId)).history_id);
      else if (msg.feedbackId) await api.deleteChatFeedback(userId, msg.feedbackId);
      setMessages((prev) => prev.filter((m) => m.turnKey !== msg.turnKey));
    } catch {
      // giữ nguyên đoạn chat
    } finally {
      setUpdatingHistory(false);
    }
  };

  const deleteAll = async () => {
    if (busy) return;
    setUpdatingHistory(true);
    try {
      if (canSave) await api.deleteChatHistory(userId);
      setHistoryId(null);
      setMessages([WELCOME]);
    } catch {
      // giữ nguyên đoạn chat
    } finally {
      setUpdatingHistory(false);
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
              Trợ lý CineMind
              <span
                className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${
                  ollamaStatus?.online
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-amber-500/20 text-amber-300'
                }`}
              >
                {ollamaStatus?.online ? 'Trực tuyến' : 'Cơ bản'}
              </span>
            </div>
            <div className="text-[11px] text-slate-400">
              {ollamaStatus?.online
                ? `Model tự chủ trên máy: ${selectedModel}`
                : 'Đang dùng chế độ trả lời cơ bản'}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setShowSettings((s) => !s)}
            className={`p-2 rounded-lg transition ${
              showSettings ? 'bg-violet-600 text-white' : 'text-slate-400 hover:bg-white/10 hover:text-white'
            }`}
            title="Chọn kiểu trả lời"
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
              Chọn kiểu trả lời
            </div>
            <button
              type="button"
              onClick={refreshOllamaStatus}
              className="text-[11px] text-slate-300 hover:text-white inline-flex items-center gap-1"
              title="Kiểm tra lại"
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
                  Đã bỏ qua: {msg.nlp.excluded_genres.join(', ')} ({msg.filteredOut} phim)
                </div>
              )}

              {msg.profileUpdated && (
                <div className="mt-1.5 text-[11px] text-emerald-300 font-medium">
                  🔄 Đã cập nhật gu phim của bạn. Trang chủ đã được làm mới!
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
                      title="Hữu ích"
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
                      title="Chưa đúng ý"
                    >
                      <ThumbsDown className="w-3 h-3" /> Chưa ổn
                    </button>
                  </div>
                </div>
              )}

              {msg.notSaved && (
                <div className="mt-1 text-[10px] text-amber-300">Câu này chưa được lưu vào đoạn chat.</div>
              )}

              {msg.feedbackNote && (
                <div className="mt-1 text-[10px] text-emerald-300">{msg.feedbackNote}</div>
              )}
            </div>

            {msg.role === 'assistant' && msg.turnKey && (
              <button
                type="button"
                onClick={() => deleteTurn(msg)}
                disabled={busy}
                className="mt-1 inline-flex items-center gap-1 text-[11px] text-slate-500 hover:text-rose-300 disabled:opacity-50 transition"
                title="Xóa câu hỏi và câu trả lời này"
              >
                <Trash2 className="w-3 h-3" /> Xóa câu này
              </button>
            )}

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

        {historyState === 'reading' && <p className="text-xs text-slate-400">Đang mở lại đoạn chat đã lưu...</p>}

        {loading && (
          <div className="inline-flex items-center gap-2 px-4 py-2.5 rounded-2xl bg-[#171a29] border border-white/10 text-xs text-slate-300">
            <Sparkles className="w-4 h-4 text-rose-400 animate-spin" />
            Đang tìm câu trả lời...
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <ChatHistoryBar
        canSave={canSave}
        isSaved={Boolean(historyId)}
        canDelete={canSave || messages.length > 1}
        busy={busy}
        onDeleteAll={deleteAll}
      />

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
          disabled={busy || !input.trim()}
          className="p-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white transition"
        >
          <Send className="w-4 h-4" />
        </button>
      </form>
    </div>
  );
}
