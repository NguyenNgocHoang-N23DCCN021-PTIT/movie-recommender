const BASE = '/api';
const TOKEN_KEY = 'cinemind_auth_token';

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY) || '';
}

export function setStoredToken(token) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

// Trình duyệt quen có bộ đếm gõ sai mật khẩu riêng, nên người lạ gõ sai không làm chủ tài khoản bị chặn
const DEVICE_KEY = 'cinemind_device_token';

async function signIn(path, body) {
  const res = await request(path, {
    method: 'POST',
    body: JSON.stringify({ ...body, device_token: localStorage.getItem(DEVICE_KEY) || '' }),
  });
  if (res.device_token) localStorage.setItem(DEVICE_KEY, res.device_token);
  return res;
}

export async function request(path, options = {}) {
  const token = getStoredToken();
  const res = await fetch(`${BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { 'X-Auth-Token': token } : {}),
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      // Dữ liệu nhập sai thì máy chủ trả một danh sách chi tiết kỹ thuật, không đưa thẳng ra cho người dùng
      msg = typeof data.detail === 'string' ? data.detail : 'Thông tin nhập chưa hợp lệ, bạn kiểm tra lại nhé.';
    } catch {
      msg = (await res.text()) || msg;
    }
    // Báo lỗi ra giao diện (App hiện thông báo đỏ) thay vì im lặng như trước
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('cinemind-api-error', { detail: { path, status: res.status, message: msg } }));
    }
    throw Object.assign(new Error(msg), { status: res.status });
  }
  return res.json();
}

export const api = {
  // Auth
  getMe: () => request('/auth/me'),
  register: (username, password, displayName) => signIn('/auth/register', { username, password, display_name: displayName }),
  login: (username, password) => signIn('/auth/login', { username, password }),
  demoLogin: (userId) => request(`/auth/demo/${userId}`, { method: 'POST' }),
  logout: () => request('/auth/logout', { method: 'POST' }),

  // Recommendations & Constraints
  getUsers: () => request('/recommend/users'),
  getPersonalized: (userId, topK = 12) => request(`/recommend/personalized/${userId}?top_k=${Math.max(10, topK)}`),
  moodSearch: (query, userId, topK = 12) =>
    request('/recommend/mood-search', {
      method: 'POST',
      body: JSON.stringify({ query, user_id: userId, top_k: Math.max(10, topK) }),
    }),
  saveOnboarding: (userId, { preferredGenres = [], preferredMoods = [], excludedGenres = [], likedMovieIds = [], skipped = false }) =>
    request('/recommend/onboarding', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        preferred_genres: preferredGenres,
        preferred_moods: preferredMoods,
        excluded_genres: excludedGenres,
        liked_movie_ids: likedMovieIds,
        skipped,
      }),
    }),
  saveConstraints: (userId, { excludedGenres = [], todayMoods = [], onlyToday = true, ruleText = '' }) =>
    request('/recommend/constraints', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        excluded_genres: excludedGenres,
        today_moods: todayMoods,
        only_today: onlyToday,
        rule_text: ruleText,
      }),
    }),
  applyNaturalConstraint: (userId, ruleText) =>
    request('/recommend/constraints/natural', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, rule_text: ruleText }),
    }),
  clearConstraints: (userId) =>
    request(`/recommend/constraints/clear/${userId}`, { method: 'POST' }),
  dismissMovie: (userId, movieId, reason = 'Không quan tâm') =>
    request('/recommend/dismiss', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, movie_id: movieId, reason }),
    }),
  resetUser: (userId) =>
    request(`/recommend/reset-user/${userId}`, { method: 'POST' }),

  // Movies & Top Charts
  getRankings: (topN = 12) => request(`/movies/rankings?top_n=${topN}`),
  getMovies: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.genre) qs.set('genre', params.genre);
    if (params.country) qs.set('country', params.country);
    if (params.q) qs.set('q', params.q);
    if (params.sort) qs.set('sort', params.sort);
    if (params.limit) qs.set('limit', String(params.limit));
    return request(`/movies?${qs.toString()}`);
  },
  getGenres: () => request('/movies/genres'),
  getMovieDetail: (movieId, userId) => request(`/movies/${movieId}?user_id=${userId}`),
  getMovieAIReview: (movieId, userId, perspective = 'both', ollamaModel = null) =>
    request(`/movies/${movieId}/ai-review`, {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        perspective,
        ollama_model: ollamaModel || undefined,
      }),
    }),

  // Interactions & Continual Learning
  trackEvent: (userId, movieId, eventType, dwellSeconds = 0) =>
    request('/interactions/event', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        movie_id: movieId,
        event_type: eventType,
        dwell_seconds: Number(dwellSeconds.toFixed(1)),
      }),
    }),
  getLearningProfile: (userId) => request(`/interactions/learning-profile/${userId}`),
  rateMovie: (userId, movieId, rating) =>
    request('/interactions/rate', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, movie_id: movieId, rating }),
    }),
  submitReview: (userId, movieId, content, rating = null) =>
    request('/interactions/review', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, movie_id: movieId, content, rating }),
    }),

  // Chatbot (Model 1: Ollama Local LLM + Episodic Memory / DPO Feedback)
  getOllamaStatus: () => request('/chat/ollama-status'),
  chat: (userId, message, history = [], ollamaModel = null, historyId = null) =>
    request('/chat', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        message,
        history,
        ollama_model: ollamaModel || undefined,
        history_id: historyId || undefined,
      }),
    }),
  getChatHistory: (userId) => request(`/chat/history?user_id=${userId}`),
  saveChatHistory: (userId, turns) => request('/chat/history', { method: 'POST', body: JSON.stringify({ user_id: userId, turns }) }),
  deleteChatHistory: (userId) => request(`/chat/history?user_id=${userId}`, { method: 'DELETE' }),
  deleteChatTurn: (userId, turnId) => request(`/chat/history/turns/${turnId}?user_id=${userId}`, { method: 'DELETE' }),
  deleteChatFeedback: (userId, feedbackId) => request(`/chat/feedback/${feedbackId}?user_id=${userId}`, { method: 'DELETE' }),
  sendChatFeedback: ({ userId, prompt, response, ratingVote, targetType = 'chat', movieId = 0, comment = '' }) =>
    request('/chat/feedback', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        prompt,
        response,
        rating_vote: ratingVote,
        target_type: targetType,
        movie_id: movieId,
        comment,
      }),
    }),
};
