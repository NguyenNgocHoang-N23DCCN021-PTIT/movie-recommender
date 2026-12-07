const BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  getUsers: () => request('/recommend/users'),
  getPersonalized: (userId, topK = 12) => request(`/recommend/personalized/${userId}?top_k=${topK}`),
  moodSearch: (query, userId, topK = 12) =>
    request('/recommend/mood-search', {
      method: 'POST',
      body: JSON.stringify({ query, user_id: userId, top_k: topK }),
    }),
  saveOnboarding: (userId, preferredGenres, likedMovieIds) =>
    request('/recommend/onboarding', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        preferred_genres: preferredGenres,
        liked_movie_ids: likedMovieIds,
      }),
    }),
  resetUser: (userId) =>
    request(`/recommend/reset-user/${userId}`, { method: 'POST' }),

  getMovies: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.genre) qs.set('genre', params.genre);
    if (params.country) qs.set('country', params.country);
    if (params.q) qs.set('q', params.q);
    return request(`/movies?${qs.toString()}`);
  },
  getGenres: () => request('/movies/genres'),
  getMovieDetail: (movieId, userId) => request(`/movies/${movieId}?user_id=${userId}`),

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

  chat: (userId, message, history = [], geminiApiKey = null) =>
    request('/chat', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        message,
        history,
        gemini_api_key: geminiApiKey || undefined,
      }),
    }),

  getBenchmark: (refresh = false) => request(`/analytics/benchmark?refresh=${refresh}`),
  testSentiment: (text) =>
    request('/analytics/test-sentiment', {
      method: 'POST',
      body: JSON.stringify({ text }),
    }),
  testNlpParse: (query) =>
    request('/analytics/test-nlp-parse', {
      method: 'POST',
      body: JSON.stringify({ query }),
    }),
};
